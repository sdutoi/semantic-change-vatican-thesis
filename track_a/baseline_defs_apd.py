"""
Track A baseline grid, definitions row — APD / PRT / AMD / SAMD per language.

Computes, per language and aligned concept word, on the modern transition
(1979_2012 → 2013_2024):
  APD  = mean pairwise cosine distance between the two epochs' def embeddings
  PRT  = cosine distance between the two epochs' def centroids
         (recomputed to verify convention against track_a_prt_by_lang.csv)
  AMD  = symmetric average nearest-neighbour distance
  SAMD = greedy one-to-one matching after equal-size downsample (seed 42)
         (both paper-exact per Goworek & Dubossarsky, LChange'26 —
          see samd_metrics.py at the repo root)

Inputs : track_a/defs_<lang>/def_embeddings_epochs.parquet  (lang word keyed)
         track_a/concept_crosswalk.json                     (it_word → lang words)
Outputs: track_a/track_a_apd_defs_by_lang.csv     (long: lang, it_word, apd, prt)
         track_a/track_a_defs_grid_modern_transition.csv
                (wide: 4-lang APD + ranks + mean, PRT mean rank for comparison)
         docs/images/fig_track_a_apd_defs_corr.png  (cross-lang APD Spearman)
         docs/images/fig_track_a_apd_vs_prt.png     (per-lang APD-vs-PRT rank scatter)

Run:  python track_a/baseline_defs_apd.py
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

_DIR = os.path.dirname(__file__)
_REPO = os.path.join(_DIR, "..")
sys.path.insert(0, _REPO)
from samd_metrics import amd as _amd, samd as _samd  # noqa: E402

SAMD_SEED = 42  # downsample seed, only used when |src| != |dst|
SRC, DST = "1979_2012", "2013_2024"
LANGS = ["it", "fr", "es", "pt"]

# Same computation works for any embeddings sharing the def-embeddings
# schema (word/epoch/uid/embedding) — e.g. the XL-LEXEME token row:
#   python track_a/baseline_defs_apd.py \
#       --emb-template "xl_{lang}/def_embeddings_epochs__xl-lexeme.parquet" \
#       --prefix track_a_apd_xl --row-name "XL-LEXEME tokens"
ap = argparse.ArgumentParser()
ap.add_argument("--emb-template",
                default="defs_{lang}/def_embeddings_epochs.parquet",
                help="per-language embeddings path, relative to track_a/")
ap.add_argument("--prefix", default="track_a_apd_defs",
                help="output filename prefix")
ap.add_argument("--row-name", default="definitions",
                help="grid-row name used in figure titles")
args = ap.parse_args()

cw = json.load(open(os.path.join(_DIR, "concept_crosswalk.json")))
# language word → [it_words]; one-to-many because near-duplicate concepts
# legitimately share a translation (povero/poveri → pobre, terra/terreni →
# tierra). Each it_word gets its own row (matches track_a_prt_by_lang.csv).
back = {"it": {w: [w] for w in cw}}
for lang in ("fr", "es", "pt"):
    back[lang] = {}
    for k, v in cw.items():
        if v.get(lang):
            back[lang].setdefault(v[lang], []).append(k)


def _norm(x: np.ndarray) -> np.ndarray:
    """L2-normalize rows, dropping zero vectors (rare failed embeddings)."""
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    x = x[n[:, 0] > 1e-8]
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


rows = []
for lang in LANGS:
    pq = os.path.join(_DIR, args.emb_template.format(lang=lang))
    df = pd.read_parquet(pq)
    for word, g in df.groupby("word"):
        a = g[g["epoch"] == SRC]
        b = g[g["epoch"] == DST]
        if a.empty or b.empty:
            continue
        X = _norm(np.asarray(a["embedding"].tolist(), dtype=np.float32))
        Y = _norm(np.asarray(b["embedding"].tolist(), dtype=np.float32))
        apd = float(1.0 - (X @ Y.T).mean())
        cs, cd = X.mean(0), Y.mean(0)
        prt = float(1.0 - (cs @ cd) /
                    (np.linalg.norm(cs) * np.linalg.norm(cd)))
        amd = _amd(X, Y)
        samd = _samd(X, Y, seed=SAMD_SEED)
        for it_word in back[lang].get(word, []):
            rows.append({"lang": lang, "it_word": it_word, "word": word,
                         "apd": apd, "prt": prt, "amd": amd, "samd": samd,
                         "n_defs_src": len(X), "n_defs_dst": len(Y)})

long = pd.DataFrame(rows)
out_long = os.path.join(_DIR, f"{args.prefix}_by_lang.csv")
long.to_csv(out_long, index=False)
print(f"→ {out_long}  ({len(long)} rows)")

if args.prefix == "track_a_apd_defs":
    # convention check against the existing PRT file (defs row only)
    old = pd.read_csv(os.path.join(_DIR, "track_a_prt_by_lang.csv"))
    chk = long.merge(old, on=["lang", "it_word"], suffixes=("", "_old"))
    dmax = (chk["prt"] - chk["prt_old"]).abs().max()
    print(f"PRT convention check vs track_a_prt_by_lang.csv: "
          f"max |Δ| = {dmax:.2e} on {len(chk)} rows "
          f"({'MATCH' if dmax < 1e-4 else 'MISMATCH — check convention'})")

# wide grid on words covered in all four languages
wide = long.pivot_table(index="it_word", columns="lang", values="apd")
wide = wide.dropna()
for lang in LANGS:
    wide[f"rank_{lang}"] = wide[lang].rank(ascending=False)
wide["apd_mean"] = wide[LANGS].mean(axis=1)
wide["rank_mean"] = wide[[f"rank_{lang}" for lang in LANGS]].mean(axis=1)
wide = wide.sort_values("rank_mean")

for metric in ("prt", "amd", "samd"):
    mw = (long.pivot_table(index="it_word", columns="lang", values=metric)
          .dropna())
    wide = wide.join(mw.rank(ascending=False).mean(axis=1)
                     .rename(f"{metric}_rank_mean"))

out_wide = os.path.join(_DIR, f"{args.prefix}_grid_modern_transition.csv")
wide.reset_index().to_csv(out_wide, index=False)
print(f"→ {out_wide}  ({len(wide)} words with 4-language coverage)")

rank_cols = {"apd": "rank_mean", "prt": "prt_rank_mean",
             "amd": "amd_rank_mean", "samd": "samd_rank_mean"}
print(f"\nMetric mean-rank Spearman matrix ({args.row_name}, 4-lang):")
mat = pd.DataFrame(
    [[spearmanr(wide[ca], wide[cb]).statistic for cb in rank_cols.values()]
     for ca in rank_cols.values()],
    index=[m.upper() for m in rank_cols], columns=[m.upper() for m in rank_cols])
print(mat.round(3).to_string())

print("\nTop 15 by APD mean rank:")
cols = LANGS + ["apd_mean", "rank_mean", "prt_rank_mean",
                "amd_rank_mean", "samd_rank_mean"]
print(wide[cols].head(15).round(4).to_string())

print("\nCross-language Spearman (APD on defs):")
corr = wide[LANGS].corr(method="spearman")
print(corr.round(3).to_string())

# ── figures ────────────────────────────────────────────────
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

img_dir = os.path.join(_REPO, "docs", "images")
os.makedirs(img_dir, exist_ok=True)

fig, ax = plt.subplots(figsize=(4.6, 4.0))
im = ax.imshow(corr.values, vmin=0, vmax=1, cmap="viridis")
ax.set_xticks(range(4), [l.upper() for l in LANGS])
ax.set_yticks(range(4), [l.upper() for l in LANGS])
for i in range(4):
    for j in range(4):
        ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center",
                color="white" if corr.values[i, j] < 0.6 else "black",
                fontsize=11)
ax.set_title(f"Cross-language rank agreement\nAPD on {args.row_name} "
             f"(n={len(wide)} aligned words)", fontsize=11)
fig.colorbar(im, shrink=0.8)
fig.tight_layout()
p1 = os.path.join(img_dir, f"fig_{args.prefix}_corr.png")
fig.savefig(p1, dpi=200)
print(f"\n→ {p1}")

fig, axes = plt.subplots(1, 4, figsize=(13, 3.4), sharey=True)
for ax, lang in zip(axes, LANGS):
    sub = long[long["lang"] == lang]
    ra = sub["apd"].rank(ascending=False)
    rp = sub["prt"].rank(ascending=False)
    rho = spearmanr(ra, rp).statistic
    ax.scatter(rp, ra, s=10, alpha=0.55)
    ax.plot([1, len(sub)], [1, len(sub)], lw=0.8, color="grey", ls="--")
    ax.set_title(f"{lang.upper()}  ρ={rho:.2f}", fontsize=11)
    ax.set_xlabel("PRT rank")
axes[0].set_ylabel("APD rank")
fig.suptitle(f"APD vs PRT rank agreement per language ({args.row_name}, "
             "modern transition)", fontsize=12)
fig.tight_layout()
p2 = os.path.join(img_dir, f"fig_{args.prefix}_vs_prt.png")
fig.savefig(p2, dpi=200)
print(f"→ {p2}")
