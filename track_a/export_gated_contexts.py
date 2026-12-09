"""
Track A — export gated FR/ES/PT contexts from URI-aligned docs.
================================================================

For each IT target hit in modern 4-lang aligned documents:
  1. Extract the ±35-token IT window (same as phase1 v2).
  2. LaBSE-retrieve a parallel passage in FR/ES/PT (monotonic band;
     sliding windows when paragraph counts differ).
  3. Keep only if the mapped target surface form appears in the candidate.
  4. Diversity-sample up to K windows per (lang, word, epoch).

Outputs (phase2-ready):
  <out>/defs_fr/contexts_epochs.csv
  <out>/defs_es/contexts_epochs.csv
  <out>/defs_pt/contexts_epochs.csv
  <out>/gated_retrieval_log.csv

`word` = language-canonical form (for the definition prompt);
`it_word` = IT crosswalk key (for joining back to IT defs).

Usage (cluster GPU recommended):
    python track_a/export_gated_contexts.py \\
        --year-min 1979 --samples-per-epoch 50 \\
        --out /data/sdutoi/vatican_data/track_a
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import unicodedata
from collections import defaultdict

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "8")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import spacy
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans

from config import CONTEXT_WINDOW_RADIUS, EPOCHS, MASTER_SEED, MIN_SAMPLES_PER_EPOCH
from track_a.corpus import LANG_CODES, epoch_of, iter_aligned_docs
from track_a.crosswalk import load_crosswalk, mapped_word
from track_a.forms import compile_target_pattern, load_surface_forms, load_word_specs, word_forms
from track_a.retrieval import PassageRetriever

SPACY_IT = "it_core_news_sm"


def _nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def _forms_for(lang: str, canonical: str) -> set[str]:
    sf = load_surface_forms(lang)
    if canonical in sf:
        return word_forms(sf[canonical])
    return {_nfc(canonical).lower()} if canonical else set()


def _it_window(nlp, text: str, forms: set[str]) -> tuple[str, str] | None:
    doc = nlp(text)
    target_idx = -1
    matched = None
    for i, tok in enumerate(doc):
        if tok.text.lower() in forms:
            if tok.pos_ in ("VERB", "AUX"):
                # POS guard for non-verbs is applied via is_verb flag outside;
                # here we only have forms — verb filtering done by caller forms set.
                pass
            target_idx = i
            matched = tok.text.lower()
            break
    if target_idx == -1:
        # regex fallback for apostrophe / tokenization edge cases
        pat = compile_target_pattern(forms)
        m = pat.search(text)
        if not m:
            return None
        # approximate: use whole paragraph as window
        return text, m.group(0).lower()
    start = max(0, target_idx - CONTEXT_WINDOW_RADIUS)
    end = min(len(doc), target_idx + CONTEXT_WINDOW_RADIUS + 1)
    win = " ".join(t.text for t in doc[start:end])
    win = re.sub(r"\s+([.,;:?!])", r"\1", win)
    if start > 0:
        win = "… " + win
    if end < len(doc):
        win = win + " …"
    return win, matched


def _diversity_sample(rows: list[dict], k: int, encode_fn, max_pool: int = 400) -> list[dict]:
    """K-means medoid sample. Caps pool size to avoid GPU OOM on huge cells."""
    if len(rows) <= k:
        return rows
    if len(rows) > max_pool:
        rng = np.random.RandomState(MASTER_SEED)
        idx = rng.choice(len(rows), max_pool, replace=False)
        rows = [rows[i] for i in sorted(idx)]
    texts = [r["context"] for r in rows]
    embs = encode_fn(texts)
    km = KMeans(n_clusters=k, random_state=MASTER_SEED, n_init=10)
    km.fit(embs)
    dists = cdist(km.cluster_centers_, embs, metric="euclidean")
    keep = list(np.argmin(dists, axis=1))
    seen, out = set(), []
    for i in keep:
        if i not in seen:
            seen.add(i)
            out.append(rows[i])
    return out


def _flatten_kept(kept: dict) -> list[dict]:
    rows = []
    for lang in kept:
        for it_word in kept[lang]:
            for ep, pool in kept[lang][it_word].items():
                for r in pool:
                    rows.append({**r, "lang": lang})
    return rows


def _kept_from_raw(df: pd.DataFrame) -> dict:
    kept: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    meta = ["word", "it_word", "epoch", "context", "matched_form", "uri", "similarity", "method"]
    for row in df.itertuples(index=False):
        r = {c: getattr(row, c) for c in meta if hasattr(row, c)}
        kept[row.lang][row.it_word][row.epoch].append(r)
    return kept


def _write_final(kept, words, args, encode_fn) -> None:
    summary_rows = []
    for lang in ("fr", "es", "pt"):
        out_rows = []
        done = 0
        for it_word in words:
            for ep in EPOCHS:
                pool = kept[lang][it_word].get(ep, [])
                sampled = _diversity_sample(pool, args.samples_per_epoch, encode_fn)
                done += 1
                if done % 50 == 0:
                    print(f"  diversity {lang}: {done} cells…", flush=True)
                if len(sampled) < MIN_SAMPLES_PER_EPOCH:
                    summary_rows.append(
                        {
                            "lang": lang,
                            "it_word": it_word,
                            "epoch": ep,
                            "n_raw": len(pool),
                            "n_kept": len(sampled),
                            "status": "thin",
                        }
                    )
                    continue
                out_rows.extend(sampled)
                summary_rows.append(
                    {
                        "lang": lang,
                        "it_word": it_word,
                        "epoch": ep,
                        "n_raw": len(pool),
                        "n_kept": len(sampled),
                        "status": "ok",
                    }
                )

        dest_dir = os.path.join(args.out, f"defs_{lang}")
        os.makedirs(dest_dir, exist_ok=True)
        dest = os.path.join(dest_dir, "contexts_epochs.csv")
        pd.DataFrame(out_rows).to_csv(dest, index=False)
        n_words = pd.DataFrame(out_rows)["it_word"].nunique() if out_rows else 0
        print(f"[{lang}] {len(out_rows)} contexts, {n_words} it_words → {dest}", flush=True)

    summary_path = os.path.join(args.out, "gated_coverage_summary.csv")
    pd.DataFrame(summary_rows).to_csv(summary_path, index=False)
    print(f"Wrote {summary_path}")
    print("DONE")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--year-min", type=int, default=1979)
    parser.add_argument("--year-max", type=int, default=None)
    parser.add_argument("--min-langs", type=int, default=4)
    parser.add_argument("--samples-per-epoch", type=int, default=50)
    parser.add_argument("--sim-threshold", type=float, default=0.55)
    parser.add_argument("--only", default="", help="comma-separated IT words")
    parser.add_argument("--max-docs", type=int, default=0, help="smoke-test cap")
    parser.add_argument("--out", default="track_a")
    parser.add_argument(
        "--from-raw",
        default="",
        help="skip scan; diversity-sample from gated_contexts_raw.csv",
    )
    parser.add_argument(
        "--shard",
        default="",
        help="scan shard as INDEX/TOTAL (e.g. 0/2 and 1/2 on two GPUs). "
             "Writes raw+log only; run --from-raw after merging shards.",
    )
    parser.add_argument(
        "--scan-only",
        action="store_true",
        help="stop after writing raw kept contexts (no diversity).",
    )
    parser.add_argument(
        "--device",
        default="",
        help="torch device for LaBSE, e.g. cuda:0 or cuda:1",
    )
    args = parser.parse_args()

    shard_idx, shard_total = 0, 1
    if args.shard:
        a, b = args.shard.split("/")
        shard_idx, shard_total = int(a), int(b)
        if not (0 <= shard_idx < shard_total):
            raise SystemExit(f"bad --shard {args.shard}")

    cw = load_crosswalk()
    it_specs = load_word_specs("it", category="target")
    words = sorted(w for w in it_specs if w in cw)
    if args.only.strip():
        keep = {w.strip() for w in args.only.split(",")}
        words = [w for w in words if w in keep]
    print(f"Mapped IT targets to export: {len(words)}", flush=True)
    if shard_total > 1:
        print(f"Shard {shard_idx}/{shard_total}", flush=True)

    os.makedirs(args.out, exist_ok=True)
    raw_path = os.path.join(args.out, "gated_contexts_raw.csv")
    if shard_total > 1:
        raw_path = os.path.join(
            args.out, f"gated_contexts_raw.shard{shard_idx}.csv"
        )

    device = args.device or None

    # Diversity uses LaBSE only (same model as retrieval) — loading Qwen on top
    # of LaBSE OOMs a 24GB GPU after a full scan.
    def _run_diversity(kept, retriever):
        def encode_fn(texts):
            return retriever.encode(texts)

        print(
            f"Diversity-sampling to K={args.samples_per_epoch} with LaBSE "
            f"(pool cap 400/cell)…",
            flush=True,
        )
        _write_final(kept, words, args, encode_fn)

    if args.from_raw:
        src = args.from_raw if args.from_raw != "1" else os.path.join(
            args.out, "gated_contexts_raw.csv"
        )
        print(f"Loading raw kept contexts from {src}…", flush=True)
        raw_df = pd.read_csv(src)
        kept = _kept_from_raw(raw_df)
        print("Loading LaBSE for diversity…", flush=True)
        retriever = PassageRetriever(
            sim_threshold=args.sim_threshold, device=device
        )
        _ = retriever.model
        _run_diversity(kept, retriever)
        return

    # IT mega-index: form -> it_words
    form_to_it: dict[str, list[str]] = defaultdict(list)
    it_pats = {}
    lang_forms: dict[tuple[str, str], set[str]] = {}
    for it_word in words:
        for f in it_specs[it_word]["forms"]:
            form_to_it[f].append(it_word)
        it_pats[it_word] = compile_target_pattern(it_specs[it_word]["forms"])
        for lang in ("fr", "es", "pt"):
            canon = mapped_word(it_word, lang)
            lang_forms[(lang, it_word)] = _forms_for(lang, canon) if canon else set()

    forms_sorted = sorted(form_to_it, key=len, reverse=True)
    it_mega = re.compile(
        r"\b(?:" + "|".join(re.escape(f) for f in forms_sorted) + r")\b",
        re.IGNORECASE,
    )

    print(
        f"Loading spaCy IT + LaBSE on {device or 'auto'} (no Qwen)…",
        flush=True,
    )
    nlp = spacy.load(SPACY_IT, disable=["parser", "ner", "lemmatizer"])
    retriever = PassageRetriever(sim_threshold=args.sim_threshold, device=device)
    _ = retriever.model

    # Accumulate kept contexts: lang -> it_word -> epoch -> [rows]
    kept: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    log_rows: list[dict] = []
    n_docs = 0
    n_seen = 0

    print("Scanning aligned docs…", flush=True)
    for doc in iter_aligned_docs(
        langs=LANG_CODES,
        min_langs=args.min_langs,
        year_min=args.year_min,
        year_max=args.year_max,
    ):
        n_seen += 1
        if shard_total > 1 and (n_seen - 1) % shard_total != shard_idx:
            continue
        n_docs += 1
        if args.max_docs and n_docs > args.max_docs:
            break
        ep = epoch_of(doc.year)
        ep_key = "2013_2024" if ep == "2025_26" else ep
        if ep_key not in EPOCHS:
            continue

        it_paras = doc.paragraphs["it"]
        equal = len({len(doc.paragraphs[l]) for l in doc.paragraphs}) == 1

        # Pre-encode target-language paragraphs once per doc.
        para_embs = {}
        for lang in ("fr", "es", "pt"):
            para_embs[lang] = retriever.encode(doc.paragraphs[lang])

        # Find IT hits in this doc (first match per paragraph per word).
        hits: list[tuple[str, int, str]] = []  # it_word, para_idx, para_text
        seen_word_para: set[tuple[str, int]] = set()
        for para_idx, text in enumerate(it_paras):
            for m in it_mega.finditer(text):
                form = _nfc(m.group(0)).lower()
                for it_word in form_to_it.get(form, ()):
                    key = (it_word, para_idx)
                    if key in seen_word_para:
                        continue
                    if not it_pats[it_word].search(text):
                        continue
                    seen_word_para.add(key)
                    hits.append((it_word, para_idx, text))

        if not hits:
            if n_docs % 2000 == 0:
                print(f"  …{n_docs} docs (shard)", flush=True)
            continue

        # Encode all IT windows for this doc in one batch.
        windows: list[tuple[str, int, str, str, str]] = []
        # it_word, para_idx, window, matched_form, para_text
        for it_word, para_idx, text in hits:
            # POS guard for non-verbs
            is_verb = it_specs[it_word]["is_verb"]
            forms = it_specs[it_word]["forms"]
            doc_sp = nlp(text)
            target_idx = -1
            matched = None
            for i, tok in enumerate(doc_sp):
                if tok.text.lower() in forms:
                    if not is_verb and tok.pos_ in ("VERB", "AUX"):
                        continue
                    target_idx = i
                    matched = tok.text.lower()
                    break
            if target_idx == -1:
                continue
            start = max(0, target_idx - CONTEXT_WINDOW_RADIUS)
            end = min(len(doc_sp), target_idx + CONTEXT_WINDOW_RADIUS + 1)
            win = " ".join(t.text for t in doc_sp[start:end])
            win = re.sub(r"\s+([.,;:?!])", r"\1", win)
            if start > 0:
                win = "… " + win
            if end < len(doc_sp):
                win = win + " …"
            windows.append((it_word, para_idx, win, matched, text))

        if not windows:
            continue

        src_embs = retriever.encode([w[2] for w in windows])

        for (it_word, para_idx, win, matched, _text), src_emb in zip(windows, src_embs):
            for lang in ("fr", "es", "pt"):
                forms = lang_forms[(lang, it_word)]
                if not forms:
                    log_rows.append(
                        {
                            "uri": doc.uri,
                            "year": doc.year,
                            "epoch": ep_key,
                            "it_word": it_word,
                            "lang": lang,
                            "kept": False,
                            "reason": "unmapped",
                            "similarity": None,
                            "method": None,
                        }
                    )
                    continue
                result = retriever.retrieve_from_embeddings(
                    source_emb=src_emb,
                    source_para_idx=para_idx,
                    target_paragraphs=doc.paragraphs[lang],
                    target_forms=forms,
                    equal_counts=equal,
                    para_embs=para_embs[lang],
                )
                log_rows.append(
                    {
                        "uri": doc.uri,
                        "year": doc.year,
                        "epoch": ep_key,
                        "it_word": it_word,
                        "lang": lang,
                        "kept": result.kept,
                        "reason": result.reason,
                        "similarity": round(result.similarity, 4),
                        "method": result.method,
                    }
                )
                if not result.kept or not result.target_text:
                    continue
                canon = mapped_word(it_word, lang)
                kept[lang][it_word][ep_key].append(
                    {
                        "word": canon,
                        "it_word": it_word,
                        "epoch": ep_key,
                        "context": result.target_text,
                        "matched_form": result.matched_form,
                        "uri": doc.uri,
                        "similarity": round(result.similarity, 4),
                        "method": result.method,
                    }
                )

        if n_docs % 500 == 0:
            n_kept = sum(
                len(v)
                for lang in kept
                for w in kept[lang]
                for v in kept[lang][w].values()
            )
            print(f"  …{n_docs} docs, kept contexts so far: {n_kept}", flush=True)
            # checkpoint so a crash mid-scan is not a total loss
            pd.DataFrame(_flatten_kept(kept)).to_csv(raw_path, index=False)

    print(f"Scanned {n_docs} docs (of {n_seen} seen).", flush=True)

    flat = _flatten_kept(kept)
    pd.DataFrame(flat).to_csv(raw_path, index=False)
    print(f"Wrote raw kept contexts → {raw_path} ({len(flat)} rows)", flush=True)

    log_path = os.path.join(args.out, "gated_retrieval_log.csv")
    if shard_total > 1:
        log_path = os.path.join(
            args.out, f"gated_retrieval_log.shard{shard_idx}.csv"
        )
    pd.DataFrame(log_rows).to_csv(log_path, index=False)
    print(f"Wrote {log_path} ({len(log_rows)} retrieval attempts)", flush=True)

    if log_rows:
        log_df = pd.DataFrame(log_rows)
        print("\nKeep rates:")
        print(log_df.groupby("lang")["kept"].mean().round(3).to_string())
        print(log_df.groupby(["lang", "reason"]).size().to_string())

    if args.scan_only or shard_total > 1:
        print("Scan-only / shard done — merge shards then run --from-raw for diversity.")
        return

    _run_diversity(kept, retriever)


if __name__ == "__main__":
    main()
