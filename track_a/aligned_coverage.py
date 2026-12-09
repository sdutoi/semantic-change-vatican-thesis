"""
Track A coverage (no GPU / no embeddings).
==========================================

For each IT target in the curated crosswalk, count surface-form hits inside
URI-aligned modern documents, by epoch and language.

Also reports an upper-bound co-presence count: URIs where IT has >=1 hit AND
the mapped FR/ES/PT form appears somewhere in the same document (retrieval
gating will only keep a subset of these).

Uses a single mega-regex pass per language (fast; no embeddings).

Usage:
    python track_a/aligned_coverage.py [--year-min 1979] [--min-langs 4]
        [--out track_a/aligned_coverage.csv]
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import unicodedata
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd

from config import EPOCHS, MIN_SAMPLES_PER_EPOCH
from track_a.corpus import LANG_CODES, epoch_of, iter_aligned_docs
from track_a.crosswalk import load_crosswalk, mapped_word
from track_a.forms import load_surface_forms, load_word_specs, word_forms


def _nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def _forms_for(lang: str, canonical: str) -> set[str]:
    sf = load_surface_forms(lang)
    if canonical in sf:
        return word_forms(sf[canonical])
    return {_nfc(canonical).lower()} if canonical else set()


def _build_index(mapped_words: list[str], cw: dict) -> dict[str, tuple[re.Pattern, dict[str, list[str]]]]:
    """Per language: mega-regex + form -> [it_words] lookup."""
    it_specs = load_word_specs("it", category="target")
    out = {}
    for lang in LANG_CODES:
        form_to_words: dict[str, list[str]] = defaultdict(list)
        for it_word in mapped_words:
            if lang == "it":
                forms = it_specs[it_word]["forms"]
            else:
                canon = mapped_word(it_word, lang)
                forms = _forms_for(lang, canon) if canon else set()
            for f in forms:
                form_to_words[f].append(it_word)
        if not form_to_words:
            out[lang] = (re.compile(r"(?!)"), {})
            continue
        # longest forms first so longer matches win if overlapping in alternation
        forms_sorted = sorted(form_to_words, key=len, reverse=True)
        alt = "|".join(re.escape(f) for f in forms_sorted)
        pat = re.compile(r"\b(?:" + alt + r")\b", re.IGNORECASE)
        out[lang] = (pat, dict(form_to_words))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--year-min", type=int, default=1979)
    parser.add_argument("--year-max", type=int, default=None)
    parser.add_argument("--min-langs", type=int, default=4)
    parser.add_argument("--out", default="track_a/aligned_coverage.csv")
    parser.add_argument("--min-cell", type=int, default=MIN_SAMPLES_PER_EPOCH)
    args = parser.parse_args()

    cw = load_crosswalk()
    it_specs = load_word_specs("it", category="target")
    mapped_words = sorted(w for w in it_specs if w in cw)
    print(f"Crosswalk-mapped IT targets: {len(mapped_words)}", flush=True)

    print("Building form indices…", flush=True)
    index = _build_index(mapped_words, cw)

    para_hits: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
    uri_hits: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(set)))

    n_docs = 0
    print("Scanning aligned documents (one pass)…", flush=True)
    for doc in iter_aligned_docs(
        langs=LANG_CODES,
        min_langs=args.min_langs,
        year_min=args.year_min,
        year_max=args.year_max,
    ):
        n_docs += 1
        ep = epoch_of(doc.year)
        ep_key = "2013_2024" if ep == "2025_26" else ep
        if ep_key not in EPOCHS:
            continue

        for lang in LANG_CODES:
            if lang not in doc.paragraphs:
                continue
            pat, form_to_words = index[lang]
            # per-word paragraph counts in this doc
            word_paras: dict[str, int] = defaultdict(int)
            for text in doc.paragraphs[lang]:
                found_in_para: set[str] = set()
                for m in pat.finditer(text):
                    form = _nfc(m.group(0)).lower()
                    for it_word in form_to_words.get(form, ()):
                        found_in_para.add(it_word)
                for it_word in found_in_para:
                    word_paras[it_word] += 1
            for it_word, n in word_paras.items():
                para_hits[it_word][lang][ep_key] += n
                uri_hits[it_word][lang][ep_key].add(doc.uri)

        if n_docs % 2000 == 0:
            print(f"  …{n_docs} docs", flush=True)

    print(f"Scanned {n_docs} aligned docs", flush=True)

    epoch_names = list(EPOCHS.keys())
    rows = []
    for it_word in mapped_words:
        entry = cw[it_word]
        row = {
            "it_word": it_word,
            "en": entry["en"],
            "fr": entry["fr"],
            "es": entry["es"],
            "pt": entry["pt"],
        }
        for lang in LANG_CODES:
            total = 0
            for ep in epoch_names:
                n = para_hits[it_word][lang][ep]
                row[f"paras_{lang}_{ep}"] = n
                total += n
            row[f"paras_{lang}_total"] = total

        for lang in ("fr", "es", "pt"):
            for ep in epoch_names:
                co = uri_hits[it_word]["it"][ep] & uri_hits[it_word][lang][ep]
                row[f"co_uris_{lang}_{ep}"] = len(co)
            row[f"co_uris_{lang}_total"] = sum(
                row[f"co_uris_{lang}_{ep}"] for ep in epoch_names
            )

        usable = []
        for ep in epoch_names:
            it_ok = para_hits[it_word]["it"][ep] >= args.min_cell
            others_ok = all(
                len(uri_hits[it_word]["it"][ep] & uri_hits[it_word][lang][ep])
                >= args.min_cell
                for lang in ("fr", "es", "pt")
            )
            if it_ok and others_ok:
                usable.append(ep)
        row["usable_epochs_4lang"] = len(usable)
        row["usable_epoch_list"] = ";".join(usable)
        row["track_a_candidate"] = len(usable) >= 2
        rows.append(row)

    df = pd.DataFrame(rows).sort_values(
        ["track_a_candidate", "usable_epochs_4lang", "paras_it_total"],
        ascending=[False, False, False],
    )
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df.to_csv(args.out, index=False)

    n_cand = int(df["track_a_candidate"].sum())
    print("\n== SUMMARY ==")
    print(f"  aligned docs scanned: {n_docs}")
    print(f"  mapped IT words: {len(df)}")
    print(
        f"  Track A candidates (>=2 epochs with 4-lang co-presence "
        f">= {args.min_cell}): {n_cand}"
    )
    print(f"  with 0 usable epochs: {int((df.usable_epochs_4lang == 0).sum())}")
    print(f"  with 1 usable epoch:  {int((df.usable_epochs_4lang == 1).sum())}")
    print("\n  Top candidates:")
    cols = [
        "it_word",
        "usable_epochs_4lang",
        "usable_epoch_list",
        "paras_it_total",
        "co_uris_fr_total",
        "co_uris_es_total",
        "co_uris_pt_total",
    ]
    print(df.loc[df.track_a_candidate, cols].head(25).to_string(index=False))

    # Doctrine / socioeconomic spotlight
    spotlight = [
        "omosessualità",
        "omosessuale",
        "democrazia",
        "mercato",
        "usura",
        "denaro",
        "stipendio",
        "autorità",
        "socialismo",
        "pace",
        "guerra",
        "povertà",
        "lavoro",
    ]
    print("\n  Spotlight:")
    sub = df[df.it_word.isin(spotlight)][
        ["it_word", "track_a_candidate", "usable_epochs_4lang", "usable_epoch_list",
         "paras_it_total", "co_uris_fr_total"]
    ]
    print(sub.to_string(index=False))
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
