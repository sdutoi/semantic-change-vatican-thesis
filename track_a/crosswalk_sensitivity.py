"""
track_a / Sensitivity of the calendar-slice agreement to the crosswalk corrections.
===================================================================================

The aligned calendar slice (track_a/defs_<lang>/) was mined on 1-3 September and
was not rebuilt after the crosswalk corrections of 22 October. This script finds
the words among those scored in all four languages whose French, Spanish or
Portuguese counterpart in the slice is not the one the corrected crosswalk names
(docs/shared_drive/05_data/concept_crosswalk.json), and recomputes the mean
pairwise Spearman agreement of the M_iso residual without them. It also reports
whether any of those words is on the consensus lists (flagged in all four
languages, or in at least three).

Usage:
    python track_a/crosswalk_sensitivity.py
"""

import itertools
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
LANGS = ["it", "fr", "es", "pt"]

key = pd.read_csv(os.path.join(ROOT, "track_a", "track_a_apd_defs_by_lang.csv"))
frames = []
for lang in LANGS:
    t = pd.read_csv(os.path.join(ROOT, "track_a", f"defs_{lang}", "timeline_residual_epochs.csv"))
    k = key[key["lang"] == lang][["it_word", "word"]]
    frames.append(k.merge(t[["word", "resid_M_iso", "sig_M_iso"]], on="word").assign(lang=lang))
df = pd.concat(frames)
resid = df.pivot_table(index="it_word", columns="lang", values="resid_M_iso").dropna()
flags = df.pivot_table(index="it_word", columns="lang", values="sig_M_iso", aggfunc="max").loc[resid.index]
used = df.groupby(["it_word", "lang"])["word"].agg(set).unstack()

with open(os.path.join(ROOT, "docs", "shared_drive", "05_data", "concept_crosswalk.json")) as f:
    cw = json.load(f)

mismatch = {}
for w in resid.index:
    for lang in LANGS[1:]:
        now = cw.get(w, {}).get(lang)
        if now not in used.loc[w, lang]:
            mismatch.setdefault(w, []).append(f"{lang}: {'/'.join(sorted(used.loc[w, lang]))} -> {now}")


def agreement(x):
    return float(np.mean([spearmanr(x[a], x[b]).correlation for a, b in itertools.combinations(LANGS, 2)]))


print(f"words scored in all four languages: {len(resid)}")
print(f"paired differently from the corrected crosswalk: {len(mismatch)}")
for w, m in mismatch.items():
    print(f"  {w}: " + "; ".join(m))
kept = resid.drop(index=list(mismatch))
print(f"mean pairwise Spearman, all {len(resid)} words: {agreement(resid):.3f}")
print(f"mean pairwise Spearman, {len(kept)} words without them: {agreement(kept):.3f}")
n = flags.sum(axis=1)
print(f"flagged in all four: {sorted(n[n == 4].index)}")
print(f"of the mismatched words, flagged in >= 3 languages: {sorted(w for w in mismatch if n[w] >= 3)}")
print(f"of the mismatched words, flagged in any language: {sorted((w, int(n[w])) for w in mismatch if n[w] >= 1)}")
