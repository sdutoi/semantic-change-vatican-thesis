"""
Map mined context windows back to source paragraphs → pope attribution.

Per-pope split, check 4: contexts CSVs only store (word, epoch, context,
matched_form) — no doc_id. But phase1 windows are spaCy tokens of the
original paragraph re-joined with spaces (plus boundary "…" markers), so
stripping ALL whitespace from both the window and the paragraph makes the
window an exact substring of its source paragraph. That lets us recover
author + year for every existing context (and hence every definition we
already paid for) without re-mining.

Pipeline per (word, epoch) group:
  1. candidate paragraphs = epoch year-range slice whose raw text contains
     one of the group's matched surface forms
  2. needle = context minus boundary "…" markers, all whitespace removed
  3. match needle against whitespace-stripped candidate texts
  4. unique author → assigned; >1 distinct author → ambiguous; 0 → unmatched
  5. reign gate (epochs/pope_reigns.py) → gate_ok

Usage:
    python epochs/map_contexts_to_popes.py                      # targets
    python epochs/map_contexts_to_popes.py --controls           # concrete controls
    python epochs/map_contexts_to_popes.py --csv path/to/contexts.csv

Output: <contexts_stem>_pope_map.csv next to the input CSV, plus a
per-pope cell-size report on stdout.
"""

import argparse
import os
import re
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import CORPUS_PARQUET, EPOCHS  # noqa: E402
from pope_reigns import reign_ok  # noqa: E402

_DEF_DIR = os.path.join(os.path.dirname(__file__), "..",
                        "epochs_v2", "newcorpus")

parser = argparse.ArgumentParser()
parser.add_argument("--controls", action="store_true",
                    help="map contexts_epochs_controls.csv instead of targets")
parser.add_argument("--csv", default=None,
                    help="explicit contexts CSV path (overrides --controls)")
args = parser.parse_args()

if args.csv:
    CONTEXTS_CSV = args.csv
else:
    name = ("contexts_epochs_controls.csv" if args.controls
            else "contexts_epochs.csv")
    CONTEXTS_CSV = os.path.join(_DEF_DIR, name)
OUT_CSV = re.sub(r"\.csv$", "_pope_map.csv", CONTEXTS_CSV)


def _nospace(s: str) -> str:
    return "".join(s.split())


def _needle(ctx: str) -> str:
    if ctx.startswith("… "):
        ctx = ctx[2:]
    if ctx.endswith(" …"):
        ctx = ctx[:-2]
    return _nospace(ctx)


print(f"contexts: {CONTEXTS_CSV}")
ctx_df = pd.read_csv(CONTEXTS_CSV)
print(f"  {len(ctx_df):,} contexts, {ctx_df['word'].nunique()} words")

corpus_path = CORPUS_PARQUET
if not os.path.exists(corpus_path):
    alt = corpus_path.replace(".parquet", "_2026.parquet")
    if os.path.exists(alt):
        corpus_path = alt
print(f"corpus:   {corpus_path}")
corpus = pd.read_parquet(corpus_path,
                         columns=["text", "author", "year", "doc_class"])

rows = []
for ep_name, (y0, y1) in EPOCHS.items():
    ep_ctx = ctx_df[ctx_df["epoch"] == ep_name]
    if ep_ctx.empty:
        continue
    ep_slice = corpus[(corpus["year"] >= y0) & (corpus["year"] <= y1)]
    ep_texts = ep_slice["text"]
    print(f"\n{ep_name}: {len(ep_ctx):,} contexts vs "
          f"{len(ep_slice):,} paragraphs")

    for word, grp in ep_ctx.groupby("word"):
        forms = sorted(grp["matched_form"].dropna().unique())
        if not forms:
            continue
        pat = "|".join(re.escape(f) for f in forms)
        cand = ep_slice[ep_texts.str.contains(pat, regex=True, na=False)]
        cand_ns = cand["text"].map(_nospace)

        for _, r in grp.iterrows():
            needle = _needle(str(r["context"]))
            hits = cand[cand_ns.str.contains(needle, regex=False)]
            authors = hits["author"].unique()
            if len(authors) == 1:
                h = hits.iloc[0]
                rows.append({
                    "word": word, "epoch": ep_name,
                    "context": r["context"],
                    "matched_form": r["matched_form"],
                    "author": authors[0], "year": int(h["year"]),
                    "doc_class": h["doc_class"],
                    "n_matches": len(hits), "status": "ok",
                    "gate_ok": reign_ok(authors[0], int(h["year"])),
                })
            else:
                rows.append({
                    "word": word, "epoch": ep_name,
                    "context": r["context"],
                    "matched_form": r["matched_form"],
                    "author": None, "year": None, "doc_class": None,
                    "n_matches": len(hits),
                    "status": ("ambiguous" if len(authors) > 1
                               else "unmatched"),
                    "gate_ok": False,
                })

out = pd.DataFrame(rows)
out.to_csv(OUT_CSV, index=False)

print(f"\n{'=' * 60}")
print(f"map → {OUT_CSV}")
st = out["status"].value_counts()
print(f"matched uniquely: {st.get('ok', 0):,}/{len(out):,} "
      f"({st.get('ok', 0) / len(out):.1%})   "
      f"ambiguous: {st.get('ambiguous', 0):,}   "
      f"unmatched: {st.get('unmatched', 0):,}")
ok = out[(out["status"] == "ok")]
print(f"reign gate pass:  {ok['gate_ok'].sum():,}/{len(ok):,}")

good = ok[ok["gate_ok"]]
print("\ncontexts per pope (gate-passed):")
print(good["author"].value_counts().to_string())

cell = good.groupby(["author", "word"]).size()
print("\nper-pope word coverage (of "
      f"{ctx_df['word'].nunique()} words in input):")
hdr = f"{'pope':<14} {'words≥5':>8} {'words≥10':>9} {'words≥15':>9} " \
      f"{'median K':>9}"
print(hdr)
for pope in good["author"].value_counts().index:
    k = cell.loc[pope]
    print(f"{pope:<14} {(k >= 5).sum():>8} {(k >= 10).sum():>9} "
          f"{(k >= 15).sum():>9} {int(k.median()):>9}")
