"""
epochs / Ranking-stability ablation: how large must K be for stable drift scores?
=================================================================================

Companion to alpha_ablation.py, using the K-ablation mining run (100
windows/cell, 23 stratified targets + all controls).

For each per-cell cap K and each rep:
  1. subsample K defs per (word, epoch) cell (cells with < K skipped),
  2. centroids = L2-renormalised means,
  3. per transition, fit M_iso (alpha + bias) on the pooled controls,
  4. target score = max over transitions of excess residual
     (resid - control mean resid),
  5. rank the targets.

Reported per K:
  - internal stability: mean Spearman rho between independent reps,
  - anchor agreement:   mean Spearman rho of each rep vs the K=all ranking.

Inputs (epochs/output/, tag --tag=def-k100):
    def_embeddings_epochs__<tag>.parquet            (targets)
    def_embeddings_epochs_controls__<tag>.parquet
    def_embeddings_epochs_controls_theo__<tag>.parquet

Output:
    epochs/output/ranking_stability__<tag>.csv + stdout summary

Usage:
    python epochs/ranking_stability_ablation.py --tag=def-k100 \
        --kgrid=5,10,15,30,50,75,100 --reps=50
"""

import os
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
os.environ.setdefault("OMP_NUM_THREADS", "8")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from config import EPOCHS, EPOCHS_OUTPUT_DIR, MASTER_SEED, MIN_SAMPLES_PER_EPOCH

TAG = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--tag=")), "def-k100")
K_GRID = [5, 10, 15, 30, 50, 75, 100]
N_REPS = 50
for a in sys.argv[1:]:
    if a.startswith("--kgrid="):
        K_GRID = [int(v) for v in a.split("=", 1)[1].split(",")]
    elif a.startswith("--reps="):
        N_REPS = int(a.split("=", 1)[1])

SFX = f"__{TAG}"
EPOCH_NAMES = list(EPOCHS.keys())
TRANSITIONS = list(zip(EPOCH_NAMES[:-1], EPOCH_NAMES[1:]))


def _load(name: str) -> pd.DataFrame:
    df = pd.read_parquet(os.path.join(EPOCHS_OUTPUT_DIR, name))
    df["embedding"] = df["embedding"].apply(lambda v: np.asarray(v, dtype=np.float32))
    return df


def _centroids(df: pd.DataFrame, K, rng) -> dict:
    out = {}
    for (w, ep), sub in df.groupby(["word", "epoch"], sort=False):
        n = len(sub)
        if K is None:
            if n < MIN_SAMPLES_PER_EPOCH:
                continue
            idx = np.arange(n)
        else:
            if n < K:
                continue
            idx = rng.choice(n, size=K, replace=False)
        c = np.stack(sub["embedding"].iloc[idx].tolist()).mean(axis=0)
        nrm = np.linalg.norm(c)
        out[(w, ep)] = c / nrm if nrm > 1e-12 else c
    return out


def _score_targets(t_cent: dict, c_cent: dict) -> pd.Series:
    """max-over-transitions excess M_iso residual per target word."""
    scores: dict[str, float] = {}
    for src, dst in TRANSITIONS:
        cw = sorted({w for (w, e) in c_cent if e == src}
                    & {w for (w, e) in c_cent if e == dst})
        if len(cw) < 5:
            continue
        X = np.stack([c_cent[(w, src)] for w in cw])
        Y = np.stack([c_cent[(w, dst)] for w in cw])
        mX, mY = X.mean(0), Y.mean(0)
        Xc, Yc = X - mX, Y - mY
        den = float(np.sum(Xc * Xc))
        alpha = float(np.sum(Xc * Yc)) / den if den > 0 else 1.0
        ctrl_resid = np.linalg.norm(Y - (mY + alpha * Xc), axis=1)
        ctrl_mean = float(ctrl_resid.mean())
        tw = sorted({w for (w, e) in t_cent if e == src}
                    & {w for (w, e) in t_cent if e == dst})
        for w in tw:
            resid = float(np.linalg.norm(
                t_cent[(w, dst)] - (mY + alpha * (t_cent[(w, src)] - mX))))
            ex = resid - ctrl_mean
            scores[w] = max(scores.get(w, -np.inf), ex)
    return pd.Series(scores)


def main():
    print(f"Loading def embeddings (tag={TAG})…", flush=True)
    targets = _load(f"def_embeddings_epochs{SFX}.parquet")
    controls = pd.concat([
        _load(f"def_embeddings_epochs_controls{SFX}.parquet"),
        _load(f"def_embeddings_epochs_controls_theo{SFX}.parquet"),
    ], ignore_index=True).drop_duplicates(subset=["word", "epoch", "uid"])
    print(f"  targets: {targets['word'].nunique()} words / "
          f"{targets.groupby(['word','epoch']).ngroups} cells; "
          f"controls: {controls['word'].nunique()} words", flush=True)

    rng_master = np.random.default_rng(MASTER_SEED)
    anchor = _score_targets(_centroids(targets, None, rng_master),
                            _centroids(controls, None, rng_master))
    print(f"  anchor ranking (K=all): {len(anchor)} scored targets", flush=True)

    rows = []
    for K in K_GRID:
        rankings = []
        for rep in range(N_REPS):
            rng = np.random.default_rng(rng_master.integers(0, 2**31 - 1))
            s = _score_targets(_centroids(targets, K, rng),
                               _centroids(controls, K, rng))
            rankings.append(s)
        # internal stability: consecutive-rep pairs (unbiased, cheap)
        internal = [spearmanr(a[a.index.intersection(b.index)],
                              b[a.index.intersection(b.index)])[0]
                    for a, b in zip(rankings[:-1], rankings[1:])]
        vs_anchor = [spearmanr(s[s.index.intersection(anchor.index)],
                               anchor[s.index.intersection(anchor.index)])[0]
                     for s in rankings]
        n_words = int(np.mean([len(s) for s in rankings]))
        rows.append({
            "K": K, "n_scored_words": n_words,
            "rho_internal_mean": float(np.mean(internal)),
            "rho_internal_lo": float(np.quantile(internal, 0.05)),
            "rho_vs_all_mean": float(np.mean(vs_anchor)),
            "rho_vs_all_lo": float(np.quantile(vs_anchor, 0.05)),
        })
        print(f"K={K:>3}: words={n_words:2d}  "
              f"rep-vs-rep rho={rows[-1]['rho_internal_mean']:.3f} "
              f"(p5={rows[-1]['rho_internal_lo']:.3f})   "
              f"vs-K=all rho={rows[-1]['rho_vs_all_mean']:.3f} "
              f"(p5={rows[-1]['rho_vs_all_lo']:.3f})", flush=True)

    out = pd.DataFrame(rows)
    out_path = os.path.join(EPOCHS_OUTPUT_DIR, f"ranking_stability{SFX}.csv")
    out.to_csv(out_path, index=False)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
