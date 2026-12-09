"""
Baseline grid — final summary table.

Combines the two long CSVs (defs row + XL-LEXEME row, each carrying APD,
PRT, AMD and SAMD — the latter two paper-exact per Goworek & Dubossarsky,
LChange'26) into:
  1. per-cell cross-language agreement: mean pairwise Spearman over the
     6 language pairs, for each {representation} × {metric} cell
  2. representation concordance: defs-vs-XL rank agreement per metric
     (mean-rank over 4 languages, on shared aligned words)
  3. metric concordance within each representation (4×4 Spearman matrix)

Outputs: track_a/track_a_grid_summary.csv + stdout tables +
         docs/images/fig_track_a_grid_summary.png

Run:  python track_a/summarize_grid.py
"""

import itertools
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

_DIR = os.path.dirname(__file__)
LANGS = ["it", "fr", "es", "pt"]
METRICS = ["apd", "prt", "amd", "samd"]
ROWS = {
    "definitions": "track_a_apd_defs_by_lang.csv",
    "XL-LEXEME": "track_a_apd_xl_by_lang.csv",
}


def _wide(long: pd.DataFrame, metric: str) -> pd.DataFrame:
    w = long.pivot_table(index="it_word", columns="lang", values=metric)
    return w.dropna()


def _xlang(w: pd.DataFrame) -> float:
    rhos = [spearmanr(w[a], w[b]).statistic
            for a, b in itertools.combinations(LANGS, 2)]
    return float(np.mean(rhos))


def _mean_rank(w: pd.DataFrame) -> pd.Series:
    return w.rank(ascending=False).mean(axis=1)


data = {rep: pd.read_csv(os.path.join(_DIR, f)) for rep, f in ROWS.items()}
wides = {(rep, m): _wide(df, m) for rep, df in data.items() for m in METRICS}

print("1. Cross-language agreement (mean pairwise Spearman, 6 pairs):\n")
cell_rows = []
for (rep, m), w in wides.items():
    cell_rows.append({"representation": rep, "metric": m.upper(),
                      "n_words": len(w), "xlang_spearman": _xlang(w)})
cells = pd.DataFrame(cell_rows)
print(cells.round(3).to_string(index=False))

print("\n2. Representation concordance (defs vs XL, mean-rank Spearman):\n")
conc_rows = []
for m in METRICS:
    wd, wx = wides[("definitions", m)], wides[("XL-LEXEME", m)]
    shared = wd.index.intersection(wx.index)
    rho = spearmanr(_mean_rank(wd)[shared], _mean_rank(wx)[shared]).statistic
    per_lang = {lang: spearmanr(wd.loc[shared, lang],
                                wx.loc[shared, lang]).statistic
                for lang in LANGS}
    conc_rows.append({"metric": m.upper(), "n_words": len(shared),
                      "mean_rank_rho": rho, **per_lang})
conc = pd.DataFrame(conc_rows)
print(conc.round(3).to_string(index=False))

print("\n3. Metric concordance within representation "
      "(mean-rank Spearman matrix):\n")
met_mats = {}
for rep in ROWS:
    ranks = {}
    shared = None
    for m in METRICS:
        w = wides[(rep, m)]
        shared = w.index if shared is None else shared.intersection(w.index)
    for m in METRICS:
        ranks[m] = _mean_rank(wides[(rep, m)])[shared]
    mat = pd.DataFrame(
        [[spearmanr(ranks[a], ranks[b]).statistic for b in METRICS]
         for a in METRICS],
        index=[m.upper() for m in METRICS],
        columns=[m.upper() for m in METRICS])
    met_mats[rep] = mat
    print(f"{rep} (n={len(shared)}):")
    print(mat.round(3).to_string(), "\n")

out = os.path.join(_DIR, "track_a_grid_summary.csv")
cells.to_csv(out, index=False)
print(f"→ {out}")

# ── figure for the deck ────────────────────────────────────
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.6))

piv = cells.pivot(index="representation", columns="metric",
                  values="xlang_spearman")[[m.upper() for m in METRICS]]
ax = axes[0, 0]
im = ax.imshow(piv.values, vmin=0.4, vmax=1.0, cmap="viridis")
ax.set_xticks(range(len(piv.columns)), piv.columns)
ax.set_yticks(range(len(piv.index)), piv.index)
for i in range(piv.shape[0]):
    for j in range(piv.shape[1]):
        ax.text(j, i, f"{piv.values[i, j]:.2f}", ha="center", va="center",
                color="black" if piv.values[i, j] > 0.72 else "white",
                fontsize=12)
ax.set_title("Cross-language agreement\n(mean pairwise Spearman)",
             fontsize=11)

ax = axes[0, 1]
x = np.arange(len(METRICS))
ax.bar(x, conc["mean_rank_rho"], width=0.55, color="#4c78a8")
for xi, v in zip(x, conc["mean_rank_rho"]):
    ax.text(xi, v + 0.02, f"{v:.2f}", ha="center", fontsize=10)
ax.set_xticks(x, [m.upper() for m in METRICS])
ax.set_ylim(0, 1)
ax.set_title("Representation concordance\n(defs vs XL-LEXEME, per metric)",
             fontsize=11)

for ax, (rep, mat) in zip(axes[1], met_mats.items()):
    im = ax.imshow(mat.values, vmin=0, vmax=1, cmap="viridis")
    ax.set_xticks(range(4), mat.columns, fontsize=9)
    ax.set_yticks(range(4), mat.index, fontsize=9)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{mat.values[i, j]:.2f}", ha="center",
                    va="center", fontsize=10,
                    color="black" if mat.values[i, j] > 0.6 else "white")
    ax.set_title(f"Metric concordance — {rep}", fontsize=11)

fig.suptitle("Track A aligned evaluation — baseline grid "
             "(modern transition, 4 languages, APD/PRT/AMD/SAMD)",
             fontsize=12)
fig.tight_layout()
p = os.path.join(_DIR, "..", "docs", "images",
                 "fig_track_a_grid_summary.png")
fig.savefig(p, dpi=200)
print(f"→ {p}")
