"""
track_a / Cross-language rank agreement of M_iso on the aligned slice.
=====================================================================

Joins each language's affine_drift output (track_a/defs_<lang>/
timeline_residual_epochs<suffix>.csv, column resid_M_iso) to the Italian
lemma through track_a/track_a_apd_defs_by_lang.csv (lang, word -> it_word),
keeps the words scored in all four languages, and reports the pairwise
Spearman matrix, its mean, and the same number for definition APD on the
same words — so the M_iso number sits beside the APD number on identical items.

Usage:
    python track_a/miso_lang_agreement.py --suffix=_concrete   # concrete controls
    python track_a/miso_lang_agreement.py --suffix=            # pooled controls
"""

import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
LANGS = ["it", "fr", "es", "pt"]
SUFFIX = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--suffix=")), "")

key = pd.read_csv(os.path.join(ROOT, "track_a", "track_a_apd_defs_by_lang.csv"))

frames = []
for lang in LANGS:
    path = os.path.join(ROOT, "track_a", f"defs_{lang}", f"timeline_residual_epochs{SUFFIX}.csv")
    if not os.path.exists(path):
        sys.exit(f"missing {path}")
    t = pd.read_csv(path)[["word", "resid_M_iso", "sig_M_iso", "n_controls"]]
    k = key[key["lang"] == lang][["it_word", "word", "apd"]]
    m = k.merge(t, on="word", how="inner").assign(lang=lang)
    print(f"{lang}: {len(t)} scored, {len(m)} joined, n_controls={t['n_controls'].iloc[0]}, "
          f"flagged={int(t['sig_M_iso'].sum())}")
    frames.append(m)

df = pd.concat(frames)
miso = df.pivot_table(index="it_word", columns="lang", values="resid_M_iso").dropna()
apd = df.pivot_table(index="it_word", columns="lang", values="apd").loc[miso.index]
flags = df.pivot_table(index="it_word", columns="lang", values="sig_M_iso", aggfunc="max").loc[miso.index]
print(f"\nwords scored in all four languages: {len(miso)}")


def pairwise(wide):
    M = pd.DataFrame(np.eye(4), index=LANGS, columns=LANGS)
    vals = []
    for i, a in enumerate(LANGS):
        for b in LANGS[i + 1:]:
            r = spearmanr(wide[a], wide[b]).statistic
            M.loc[a, b] = M.loc[b, a] = r
            vals.append(r)
    return M, float(np.mean(vals))


for name, wide in [(f"M_iso residual (controls{SUFFIX or '=pooled'})", miso), ("definition APD", apd)]:
    M, mean = pairwise(wide)
    print(f"\n{name}: mean pairwise Spearman = {mean:.2f}")
    print(M.round(2).to_string())

n_flag = flags.sum(axis=1)
print(f"\nflagged in all four languages: {sorted(n_flag[n_flag == 4].index)}")
print(f"flagged in >= 3: {sorted(n_flag[n_flag >= 3].index)}")
