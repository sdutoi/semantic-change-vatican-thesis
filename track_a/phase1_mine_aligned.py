"""
Track A / Phase 1 — mine contexts from URI-aligned documents only.
==================================================================

Same surface-form mining as epochs/phase1_mine_contexts_v2.py, but the
candidate paragraph pool is restricted to documents aligned across languages
via the language-neutral `uri` key in the 2026 parquets.

Usage:
    python track_a/phase1_mine_aligned.py [--min-langs 4] [--year-min 1979]
        [--controls|--controls-theo] [--only word1,word2]
        [--cells epoch|pope]

Cells (--cells):
    epoch   calendar epochs from config.EPOCHS (default)
    pope    one cell per pontificate from the corpus `author` column, gated
            by epochs/pope_reigns.py (same logic as phase1_mine_contexts_v2);
            cell names are "<reign_start>_<pope>" so they sort chronologically.
            Output files get the suffix "_popes" (contexts_popes*_aligned.csv).

Sampling options (defaults reproduce the runs up to 30 Oct):
    --sampling diverse|random   diverse = k-means on Qwen embeddings, window nearest each centre (default);
                                random  = uniform random sample (keeps sense frequencies)
    --samples-per-epoch N       K per cell; a very large N (e.g. 100000) keeps all contexts
    --max-per-doc N             at most N candidate paragraphs per document and cell (0 = no cap)
    --drop-head N / --drop-tail N   skip the first N / last N paragraphs of every document
                                (headers, date, greeting / closing formulas; corpus row order = paragraph order)
    --doc-classes a,b           keep only these document classes (e.g. speeches,homilies)
    --window-radius N           tokens each side of the target (default config.CONTEXT_WINDOW_RADIUS = 35)
The output CSV also carries doc_id and doc_class for every window.
"""

from __future__ import annotations

import argparse
import datetime
import gc
import json
import os
import re
import sys
import unicodedata

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "8")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import spacy
from scipy.spatial.distance import cdist
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans

from config import (
    CONTEXT_WINDOW_RADIUS,
    EMBEDDER_MODEL,
    EPOCHS,
    EPOCHS_OUTPUT_DIR,
    MASTER_SEED,
    MIN_SAMPLES_PER_EPOCH,
    SAMPLES_PER_EPOCH,
    set_all_seeds,
)

SPACY_MODELS = {
    "it": "it_core_news_sm",
    "fr": "fr_core_news_sm",
    "es": "es_core_news_sm",
    "pt": "pt_core_news_sm",
}
from track_a.corpus import LANG_CODES, corpus_path, iter_aligned_docs

VERB_ENDINGS = {
    "it": ("are", "ere", "ire", "rre", "arsi", "ersi", "irsi"),
    "fr": ("er", "ir", "re", "oir"),
    "es": ("ar", "er", "ir", "arse", "erse", "irse"),
    "pt": ("ar", "er", "ir", "or"),
}


def _nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


parser = argparse.ArgumentParser()
parser.add_argument("--controls", action="store_true")
parser.add_argument("--controls-theo", action="store_true")
parser.add_argument("--lang", default="it", choices=["it", "fr", "es", "pt"])
parser.add_argument("--output-dir", default=os.path.join(EPOCHS_OUTPUT_DIR, "track_a"))
parser.add_argument("--max-paragraphs", type=int, default=0)
parser.add_argument("--only", default="")
parser.add_argument("--forms-file", default="")
parser.add_argument("--no-pos-guard", action="store_true")
parser.add_argument("--samples-per-epoch", type=int, default=0)
parser.add_argument("--min-langs", type=int, default=4)
parser.add_argument("--sampling", choices=["diverse", "random"], default="diverse")
parser.add_argument("--max-per-doc", type=int, default=0)
parser.add_argument("--drop-head", type=int, default=0)
parser.add_argument("--drop-tail", type=int, default=0)
parser.add_argument("--doc-classes", default="")
parser.add_argument("--window-radius", type=int, default=0)
parser.add_argument("--year-min", type=int, default=None)
parser.add_argument("--year-max", type=int, default=None)
parser.add_argument("--cells", choices=["epoch", "pope"], default="epoch",
                    help="epoch = calendar epochs from config.EPOCHS (default); "
                         "pope = one cell per pontificate (reign-gated `author`).")
args = parser.parse_args()

samples_per_epoch = args.samples_per_epoch or SAMPLES_PER_EPOCH

if args.controls_theo:
    category, suffix = "control_theo", "_controls_theo"
elif args.controls:
    category, suffix = "control_concrete", "_controls"
else:
    category, suffix = "target", ""

output_dir = args.output_dir
cell_tag = "popes" if args.cells == "pope" else "epochs"
output_csv = os.path.join(output_dir, f"contexts_{cell_tag}{suffix}_aligned.csv")
run_log = os.path.join(output_dir, (f"phase1_run_log_popes{suffix}_aligned.json" if args.cells == "pope"
                                    else f"phase1_run_log{suffix}_aligned.json"))
os.makedirs(output_dir, exist_ok=True)

sf_path = args.forms_file or os.path.join(
    os.path.dirname(__file__), "..", "word_lists", f"surface_forms_{args.lang}.json"
)
with open(sf_path, encoding="utf-8") as f:
    sf = json.load(f)["words"]

words: dict[str, dict] = {}
for w, v in sf.items():
    if v["category"] != category:
        continue
    forms = ({_nfc(f) for f in v["forms"]} | {_nfc(f) for f in v["manual_add"]}) - {
        _nfc(f) for f in v["manual_block"]
    }
    words[w] = {
        "forms": {f.lower() for f in forms},
        "is_verb": v["lemma"].endswith(VERB_ENDINGS[args.lang]),
    }

if args.only:
    keep = {w.strip() for w in args.only.split(",")}
    words = {w: v for w, v in words.items() if w in keep}

print(
    f"Loaded {len(words)} '{category}' words from {os.path.relpath(sf_path)}",
    flush=True,
)

set_all_seeds()

print("1. Loading aligned URI set…", flush=True)
aligned_uris = {
    doc.uri
    for doc in iter_aligned_docs(
        langs=LANG_CODES,
        min_langs=args.min_langs,
        year_min=args.year_min,
        year_max=args.year_max,
    )
}
print(f"   {len(aligned_uris)} URIs with >={args.min_langs} languages", flush=True)

print("2. Loading corpus and filtering to aligned docs…", flush=True)
master_df = pd.read_parquet(corpus_path(args.lang))
# paragraph position within its document (row order in the parquet = paragraph order)
master_df["_pos"] = master_df.groupby("doc_id").cumcount()
master_df["_from_end"] = master_df.groupby("doc_id")["doc_id"].transform("size") - 1 - master_df["_pos"]
master_df = master_df[master_df["uri"].isin(aligned_uris)]
if args.drop_head or args.drop_tail:
    n0 = len(master_df)
    master_df = master_df[(master_df["_pos"] >= args.drop_head) & (master_df["_from_end"] >= args.drop_tail)]
    print(f"   dropped first {args.drop_head} / last {args.drop_tail} paragraphs per document: {n0} -> {len(master_df)}", flush=True)
if args.doc_classes:
    keep_cls = {c.strip() for c in args.doc_classes.split(",") if c.strip()}
    master_df = master_df[master_df["doc_class"].isin(keep_cls)]
    print(f"   document classes {sorted(keep_cls)}: {len(master_df)} paragraphs", flush=True)
master_df = master_df.sort_values(["year", "doc_id", "text"]).reset_index(drop=True)
print(f"   {len(master_df)} paragraphs in aligned subset", flush=True)

# ── cell assignment: calendar epochs or pontificates ───────────
_BIO_CLASSES = {"biography", "biografia"}
if args.cells == "pope":
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "epochs"))
    from pope_reigns import REIGNS, reign_ok
    if "author" not in master_df.columns:
        raise SystemExit("--cells pope requires an `author` column in the corpus parquet")
    if "doc_class" in master_df.columns:
        master_df = master_df[~master_df["doc_class"].isin(_BIO_CLASSES)]
    ok = pd.Series([reign_ok(a, y) for a, y in zip(master_df["author"], master_df["year"])],
                   index=master_df.index)
    n_bad = int((~ok).sum())
    master_df = master_df[ok].copy()
    master_df["_cell"] = [f"{REIGNS[a][0]}_{a.lower().replace(' ', '_')}" for a in master_df["author"]]
    CELLS = {c: [int(REIGNS[a][0]), int(REIGNS[a][1])]
             for c, a in master_df.drop_duplicates("_cell")[["_cell", "author"]].itertuples(index=False)}
    CELLS = dict(sorted(CELLS.items()))
    counts = master_df["_cell"].value_counts()
    print(f"   pope cells: {len(CELLS)} (reign gate dropped {n_bad} misdated paragraphs)", flush=True)
    for c in CELLS:
        print(f"      {c:<22} {counts[c]:>7,} paragraphs", flush=True)
    master_df = master_df.reset_index(drop=True)
else:
    master_df = master_df.copy()
    master_df["_cell"] = None
    for ep, (y0, y1) in EPOCHS.items():
        master_df.loc[(master_df["year"] >= y0) & (master_df["year"] <= y1), "_cell"] = ep
    CELLS = {k: list(v) for k, v in EPOCHS.items()}

raw_series = master_df["text"]

print("3. Booting embedder & spaCy…", flush=True)
device = "cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") else (
    "cuda:0" if __import__("torch").cuda.is_available() else "cpu"
)
embedder = (SentenceTransformer(EMBEDDER_MODEL, trust_remote_code=True, device=device)
            if args.sampling == "diverse" else None)
RADIUS = args.window_radius or CONTEXT_WINDOW_RADIUS
nlp = spacy.load(SPACY_MODELS[args.lang], disable=["parser", "ner", "lemmatizer"])


def _extract_windows(texts: list[str], forms: set[str], is_verb: bool, num_samples: int, meta: list | None = None):
    meta = meta if meta is not None else [None] * len(texts)
    if args.max_paragraphs and len(texts) > args.max_paragraphs:
        order = sorted(range(len(texts)), key=lambda i: texts[i])
        rng = np.random.RandomState(MASTER_SEED)
        idx = sorted(rng.choice(len(texts), args.max_paragraphs, replace=False))
        texts, meta = [texts[order[i]] for i in idx], [meta[order[i]] for i in idx]

    windows, matched, kept = [], [], []
    for doc, m in zip(nlp.pipe(texts, batch_size=64), meta):
        target_idx = -1
        for i, tok in enumerate(doc):
            if tok.text.lower() in forms:
                if not args.no_pos_guard and not is_verb and tok.pos_ in ("VERB", "AUX"):
                    continue
                target_idx = i
                break
        if target_idx == -1:
            continue
        start = max(0, target_idx - RADIUS)
        end = min(len(doc), target_idx + RADIUS + 1)
        win = " ".join(t.text for t in doc[start:end])
        win = re.sub(r"\s+([.,;:?!])", r"\1", win)
        if start > 0:
            win = "… " + win
        if end < len(doc):
            win = win + " …"
        windows.append(win)
        matched.append(doc[target_idx].text.lower())
        kept.append(m)

    if len(windows) <= num_samples:
        return windows, matched, kept

    if args.sampling == "random":
        rng = np.random.RandomState(MASTER_SEED)
        keep = sorted(rng.choice(len(windows), num_samples, replace=False))
        return [windows[i] for i in keep], [matched[i] for i in keep], [kept[i] for i in keep]

    embs = embedder.encode(windows, show_progress_bar=False, batch_size=32)
    km = KMeans(n_clusters=min(len(embs), num_samples), random_state=MASTER_SEED, n_init=10)
    km.fit(embs)
    dists = cdist(km.cluster_centers_, embs, metric="euclidean")
    keep = list(np.argmin(dists, axis=1))
    return [windows[i] for i in keep], [matched[i] for i in keep], [kept[i] for i in keep]


def _candidate_mask(forms: set[str]) -> pd.Series:
    alt = "|".join(sorted(re.escape(f) for f in forms))
    pat = re.compile(r"\b(?:" + alt + r")\b", re.IGNORECASE)
    return raw_series.map(lambda s: isinstance(s, str) and pat.search(s) is not None)


epoch_names = list(CELLS.keys())
print(f"\n{'='*60}")
print(
    f"TRACK A PHASE 1 — {len(words)} words × {len(CELLS)} {cell_tag} "
    f"(aligned URIs, min_langs={args.min_langs})"
)
print(f"{'='*60}\n", flush=True)

results = []
run_meta = {
    "timestamp": datetime.datetime.now().isoformat(),
    "seed": MASTER_SEED,
    "miner": "track_a/phase1_mine_aligned.py",
    "surface_forms_file": os.path.relpath(sf_path),
    "corpus": corpus_path(args.lang),
    "aligned_uris": len(aligned_uris),
    "min_langs": args.min_langs,
    "year_min": args.year_min,
    "year_max": args.year_max,
    "category": category,
    "cells": args.cells,
    "epochs": CELLS,
    "window_radius": RADIUS,
    "samples_per_epoch": samples_per_epoch,
    "min_samples_per_epoch": MIN_SAMPLES_PER_EPOCH,
    "max_paragraphs": args.max_paragraphs,
    "sampling": args.sampling,
    "max_per_doc": args.max_per_doc,
    "drop_head": args.drop_head,
    "drop_tail": args.drop_tail,
    "doc_classes": args.doc_classes,
    "words_processed": [],
    "words_skipped": [],
}

for idx, (surface, spec) in enumerate(sorted(words.items()), 1):
    print(f"[{idx:>3}/{len(words)}]  {surface.upper():<22} ({len(spec['forms'])} forms)", flush=True)
    word_df = master_df[_candidate_mask(spec["forms"])]
    epoch_windows = {}
    word_info = {"word": surface, "epochs": {}, "candidates": {}}
    usable_epochs = 0

    for ep_name in epoch_names:
        ep_df = word_df[word_df["_cell"] == ep_name]
        word_info["candidates"][ep_name] = len(ep_df)
        if len(ep_df) < MIN_SAMPLES_PER_EPOCH:
            print(f"   ⚠  {ep_name}: {len(ep_df)} paragraphs — below minimum")
            word_info["epochs"][ep_name] = 0
            continue

        if args.max_per_doc:
            ep_df = ep_df.sample(frac=1.0, random_state=MASTER_SEED).groupby("doc_id", sort=False).head(args.max_per_doc)
        wins, matched, meta = _extract_windows(
            ep_df["text"].tolist(),
            spec["forms"],
            spec["is_verb"],
            samples_per_epoch,
            meta=list(zip(ep_df["doc_id"].astype(str), ep_df.get("doc_class", pd.Series([""] * len(ep_df))).astype(str))),
        )
        if len(wins) < MIN_SAMPLES_PER_EPOCH:
            print(f"   ⚠  {ep_name}: {len(wins)} windows after extraction — below minimum")
            word_info["epochs"][ep_name] = 0
            continue

        epoch_windows[ep_name] = (wins, matched, meta)
        word_info["epochs"][ep_name] = len(wins)
        usable_epochs += 1
        print(
            f"   ✓  {ep_name}: {len(wins)} windows (from {len(ep_df)} candidate paragraphs)",
            flush=True,
        )

    if usable_epochs < 2:
        print(f"   ⚠  Only {usable_epochs} usable epochs — skipping word.")
        run_meta["words_skipped"].append(
            {"word": surface, "reason": f"only {usable_epochs} usable epochs"}
        )
        continue

    for ep_name, (wins, matched, meta) in epoch_windows.items():
        for ctx, mf, (did, dcl) in zip(wins, matched, meta):
            results.append(
                {"word": surface, "epoch": ep_name, "context": ctx, "matched_form": mf, "doc_id": did, "doc_class": dcl}
            )
    run_meta["words_processed"].append(word_info)
    del word_df, epoch_windows
    gc.collect()

pd.DataFrame(results).to_csv(output_csv, index=False)
with open(run_log, "w") as f:
    json.dump(run_meta, f, indent=2)

print(f"\n{'='*60}")
print(
    f"TRACK A PHASE 1 COMPLETE — {len(run_meta['words_processed'])} words extracted, "
    f"{len(run_meta['words_skipped'])} skipped"
)
print(f"Contexts → {output_csv}")
print(f"Run log  → {run_log}")
print(f"{'='*60}")
