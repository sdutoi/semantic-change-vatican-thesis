"""
epochs / α-ablation: is M_iso contraction sample-size driven? (Task C)
======================================================================

For each transition t = (src → dst) and each per-cell sample-size cap K,
subsample K definitions per (word, epoch) cell, recompute the L2-renormalised
mean centroid, then refit the M_iso isotropic contraction coefficient α_t
on the pooled controls (concrete + theological).

Hypotheses
----------
* If α_t is sample-size driven (cell means are noisy at small K, and that
  noise inflates ‖Δc‖, which makes contraction look stronger): α should
  decrease (toward 0) as K grows, because OLS ‖x − x̂‖² ≈ noise variance
  and α = <x,y>/‖x‖² is biased downward by attenuation.

* If α_t reflects genuine geometric contraction (a real shared register /
  generator effect): α should be ~flat across K, with widening CIs at
  small K but the same point estimate.

Reading α(K) is therefore a direct test of the "noise interpretation".

Inputs:
    epochs/output/def_embeddings_epochs.parquet
    epochs/output/def_embeddings_epochs_controls.parquet
    epochs/output/def_embeddings_epochs_controls_theo.parquet

Output:
    epochs/output/alpha_ablation.csv
        transition, src, dst, K, rep, alpha, n_controls
    epochs/output/alpha_ablation_summary.csv
        transition, K, alpha_median, alpha_lo, alpha_hi, n_controls_med
    images/alpha_ablation.html

Usage:
    python epochs/alpha_ablation.py             # default K-grid, 200 reps
    python epochs/alpha_ablation.py --reps=400  # override
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd

from config import (
    EPOCHS,
    EPOCHS_OUTPUT_DIR,
    MASTER_SEED,
    MIN_SAMPLES_PER_EPOCH,
)

# --tag=<slug> switches to the per-def parquets of another embedder
# (e.g. --tag=xl-lexeme for the token-embedding baseline) and suffixes
# all outputs so the ablations coexist.
_TAG = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--tag=")), "")
_SFX = f"__{_TAG}" if _TAG else ""

DEF_PQ_TARGETS = os.path.join(EPOCHS_OUTPUT_DIR, f"def_embeddings_epochs{_SFX}.parquet")
DEF_PQ_CONCRETE = os.path.join(EPOCHS_OUTPUT_DIR, f"def_embeddings_epochs_controls{_SFX}.parquet")
DEF_PQ_THEO = os.path.join(EPOCHS_OUTPUT_DIR, f"def_embeddings_epochs_controls_theo{_SFX}.parquet")
OUT_LONG = os.path.join(EPOCHS_OUTPUT_DIR, f"alpha_ablation{_SFX}.csv")
OUT_SUMMARY = os.path.join(EPOCHS_OUTPUT_DIR, f"alpha_ablation_summary{_SFX}.csv")
OUT_HTML = os.path.join(os.path.dirname(__file__), "..", "images",
                        f"alpha_ablation{_SFX}.html")

EPOCH_NAMES = list(EPOCHS.keys())
TRANSITIONS = list(zip(EPOCH_NAMES[:-1], EPOCH_NAMES[1:]))

# K-grid: per-cell sample-size cap. None = use all defs.
# Default grid matches the K=15 mining runs; the K-ablation mining
# (100 windows/cell) uses --kgrid=3,5,10,15,30,50,75,100,all.
K_GRID = [3, 5, 7, 10, 12, 15, None]
N_REPS = 200
for a in sys.argv[1:]:
    if a.startswith("--reps="):
        N_REPS = int(a.split("=", 1)[1])
    elif a.startswith("--kgrid="):
        K_GRID = [None if v.strip() == "all" else int(v)
                  for v in a.split("=", 1)[1].split(",")]


def _load(path: str) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df = df.copy()
    df["embedding"] = df["embedding"].apply(lambda v: np.asarray(v, dtype=np.float32))
    return df


def _l2(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    n = np.where(n < 1e-12, 1.0, n)
    return x / n


def _sample_centroids(df: pd.DataFrame, K, rng: np.random.Generator) -> dict[tuple, np.ndarray]:
    """For each (word, epoch) cell with n_defs ≥ max(K, MIN_SAMPLES_PER_EPOCH),
    sample K defs without replacement (or all if K is None or n < K when K=None),
    average and L2-renormalise. Returns {(word, epoch): centroid}.

    Cells smaller than K are SKIPPED so K is a true cap (not bootstrap).
    """
    out = {}
    grouped = df.groupby(["word", "epoch"], sort=False)
    for (w, ep), sub in grouped:
        n = len(sub)
        if K is None:
            if n < MIN_SAMPLES_PER_EPOCH:
                continue
            idx = np.arange(n)
        else:
            if n < K:
                continue
            idx = rng.choice(n, size=K, replace=False)
        vecs = np.stack(sub["embedding"].iloc[idx].tolist())  # already L2-normed
        centroid = vecs.mean(axis=0)
        # re-normalise (matches export_centroids.py)
        nrm = np.linalg.norm(centroid)
        if nrm > 1e-12:
            centroid = centroid / nrm
        out[(w, ep)] = centroid
    return out


def _fit_iso(X: np.ndarray, Y: np.ndarray) -> float:
    """y = α x + b — closed-form scalar α (centred)."""
    Xc = X - X.mean(axis=0)
    Yc = Y - Y.mean(axis=0)
    num = float(np.sum(Xc * Yc))
    den = float(np.sum(Xc * Xc))
    return num / den if den > 0 else float("nan")


def _alpha_for_transition(centroids: dict, src: str, dst: str) -> tuple[float, int]:
    """Fit α on control words spanning (src → dst). Returns (alpha, n)."""
    common = sorted({w for (w, e) in centroids if e == src}
                    & {w for (w, e) in centroids if e == dst})
    if len(common) < 5:
        return float("nan"), len(common)
    X = np.stack([centroids[(w, src)] for w in common])
    Y = np.stack([centroids[(w, dst)] for w in common])
    return _fit_iso(X, Y), len(common)


def main():
    print("1. Loading per-def embeddings…")
    concrete = _load(DEF_PQ_CONCRETE)
    theo = _load(DEF_PQ_THEO)
    controls = pd.concat([concrete, theo], ignore_index=True)
    controls = controls.drop_duplicates(subset=["word", "epoch", "uid"])
    print(f"   pooled controls: {controls['word'].nunique()} words, "
          f"{controls.groupby(['word','epoch']).ngroups} cells, "
          f"{len(controls)} defs")

    cell_sizes = controls.groupby(["word", "epoch"]).size()
    print(f"   per-cell n_defs: median={int(cell_sizes.median())}, "
          f"min={int(cell_sizes.min())}, max={int(cell_sizes.max())}")

    print(f"\n2. α ablation: K ∈ {K_GRID}, reps={N_REPS}")
    rng_master = np.random.default_rng(MASTER_SEED)
    rows = []
    for K in K_GRID:
        n_cells_eligible = int((cell_sizes >= (K or MIN_SAMPLES_PER_EPOCH)).sum())
        words_eligible = controls.groupby("word").size().index.tolist() if K is None else \
            sorted({w for (w, e), n in cell_sizes.items() if n >= K})
        print(f"\n   K={K}  eligible cells={n_cells_eligible}  "
              f"eligible words={len(words_eligible)}")

        # K=None is deterministic — single rep
        reps_here = 1 if K is None else N_REPS
        for rep in range(reps_here):
            seed = rng_master.integers(0, 2**31 - 1)
            rng = np.random.default_rng(seed)
            centroids = _sample_centroids(controls, K, rng)
            for src, dst in TRANSITIONS:
                alpha, n = _alpha_for_transition(centroids, src, dst)
                rows.append({
                    "transition": f"{src}→{dst}",
                    "src": src, "dst": dst,
                    "K": -1 if K is None else K,
                    "K_label": "all" if K is None else str(K),
                    "rep": rep,
                    "alpha": alpha,
                    "n_controls": n,
                })
        # progress: median α across reps for each transition
        for src, dst in TRANSITIONS:
            sel = [r["alpha"] for r in rows if r["K_label"] ==
                   ("all" if K is None else str(K)) and r["src"] == src and r["dst"] == dst
                   and not np.isnan(r["alpha"])]
            if sel:
                med = float(np.median(sel))
                lo = float(np.quantile(sel, 0.025))
                hi = float(np.quantile(sel, 0.975))
                print(f"      {src}→{dst}:  α median={med:.4f}  "
                      f"95% CI=[{lo:.4f}, {hi:.4f}]  (n={len(sel)})")

    long = pd.DataFrame(rows)
    long.to_csv(OUT_LONG, index=False)
    print(f"\n3. Wrote {OUT_LONG}  ({len(long)} rows)")

    # summary: median + 95% CI per (K, transition)
    summary = (
        long.dropna(subset=["alpha"])
        .groupby(["transition", "src", "dst", "K_label", "K"])
        .agg(
            alpha_median=("alpha", "median"),
            alpha_lo=("alpha", lambda s: float(np.quantile(s, 0.025))),
            alpha_hi=("alpha", lambda s: float(np.quantile(s, 0.975))),
            n_controls_med=("n_controls", "median"),
            n_reps=("alpha", "size"),
        )
        .reset_index()
        .sort_values(["src", "K"])
    )
    summary.to_csv(OUT_SUMMARY, index=False)
    print(f"   wrote {OUT_SUMMARY}")
    print("\n── α(K) summary ──")
    print(summary.to_string(index=False))

    # plot
    print("\n4. Building plot…")
    try:
        import plotly.graph_objects as go
        fig = go.Figure()
        x_order = ["all" if k is None else str(k)
                   for k in sorted([k for k in K_GRID if k is not None])] + \
                  (["all"] if None in K_GRID else [])
        for src, dst in TRANSITIONS:
            sub = summary[summary["transition"] == f"{src}→{dst}"].copy()
            sub["x_order"] = sub["K_label"].apply(
                lambda v: x_order.index(v) if v in x_order else 99)
            sub = sub.sort_values("x_order")
            fig.add_trace(go.Scatter(
                x=sub["K_label"], y=sub["alpha_median"],
                mode="lines+markers",
                name=f"{src}→{dst}",
                error_y=dict(
                    type="data",
                    symmetric=False,
                    array=(sub["alpha_hi"] - sub["alpha_median"]).values,
                    arrayminus=(sub["alpha_median"] - sub["alpha_lo"]).values,
                ),
            ))
        fig.update_layout(
            title="α-ablation: M_iso contraction vs per-cell sample-size cap K "
                  "(pooled controls, 95% bootstrap CI)",
            xaxis_title="K = defs per cell",
            yaxis_title="α (M_iso isotropic scale)",
            template="plotly_white",
            height=520,
        )
        os.makedirs(os.path.dirname(OUT_HTML), exist_ok=True)
        fig.write_html(OUT_HTML, include_plotlyjs="cdn")
        print(f"   wrote {OUT_HTML}")
    except ImportError:
        print("   plotly not available — skipping plot")


if __name__ == "__main__":
    main()
