"""
Track A alignment inventory.
============================

Report URI overlap and paragraph-count symmetry for the 2026 scrape.

Usage:
    python track_a/alignment_inventory.py [--year-min 1979] [--out track_a/alignment_inventory.csv]
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd

from config import EPOCHS
from track_a.corpus import LANG_CODES, epoch_of, iter_aligned_docs, load_paragraphs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--year-min", type=int, default=None)
    parser.add_argument("--year-max", type=int, default=None)
    parser.add_argument("--min-langs", type=int, default=4)
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    print("== URI counts ==")
    uri_sets = {}
    for lang in LANG_CODES:
        df = load_paragraphs(lang)
        if args.year_min:
            df = df[df["year"] >= args.year_min]
        if args.year_max:
            df = df[df["year"] <= args.year_max]
        uri_sets[lang] = set(df["uri"].unique())
        print(f"  {lang}: {len(uri_sets[lang])} documents")

    for n in range(2, len(LANG_CODES) + 1):
        from itertools import combinations

        for combo in combinations(LANG_CODES, n):
            n_uri = len(set.intersection(*[uri_sets[c] for c in combo]))
            print(f"  {' & '.join(combo)}: {n_uri}")

    rows = []
    equal = unequal = 0
    for doc in iter_aligned_docs(min_langs=args.min_langs, year_min=args.year_min, year_max=args.year_max):
        counts = {lang: len(doc.paragraphs[lang]) for lang in doc.paragraphs}
        if len(set(counts.values())) == 1:
            equal += 1
            eq_flag = True
        else:
            unequal += 1
            eq_flag = False
        rows.append(
            {
                "uri": doc.uri,
                "year": doc.year,
                "epoch": epoch_of(doc.year),
                "doc_class": doc.doc_class,
                "equal_para_counts": eq_flag,
                **{f"n_{lang}": counts.get(lang, 0) for lang in LANG_CODES},
            }
        )

    df = pd.DataFrame(rows)
    print(f"\n== Aligned docs (min_langs={args.min_langs}) ==")
    print(f"  total: {len(df)}")
    if len(df):
        print(f"  equal paragraph counts: {equal} ({equal/len(df):.1%})")
        print(f"  unequal paragraph counts: {unequal} ({unequal/len(df):.1%})")
        print("\n  by epoch:")
        print(df.groupby("epoch").size().to_string())
        print("\n  by doc_class (top 10):")
        print(df["doc_class"].value_counts().head(10).to_string())

    if args.out:
        out = args.out
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        df.to_csv(out, index=False)
        print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
