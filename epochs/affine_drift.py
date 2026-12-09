"""
epochs / Per-transition affine drift residuals.
================================================

Mathematical centrepiece replacing the threshold-on-controls heuristic.

For each consecutive era pair (t-1 → t), fit on controls only:

    c_w^(t)  =  A_t  c_w^(t-1)  +  b_t  +  ε_t

where (A_t, b_t) is a ridge-regularised affine map estimated by least
squares with the dual (kernel) form (since D=1024 ≫ N_controls≈70).

The residual ε_w^(t) = c_w^(t) - (A_t c_w^(t-1) + b_t) is the part of a
word's centroid motion that the corpus-wide *shared current* (style /
register / generator drift) cannot explain. The null distribution of
‖ε‖ is built by **5-fold cross-validation on the controls**: for each
fold, the model is fit on the other four and the held-out fold is
scored, giving a genuine held-out residual distribution. This is
required in our regime (D=1024 ≫ N_controls≈70): in-sample LOO/PRESS
residuals dramatically underestimate held-out test error because the
training set spans only a 70-dim subspace of the 1024-d embedding
space. K-fold matches the test distribution targets actually face.

Four nested models are fitted side by side:

    M0    null:    ĉ^t = c^(t-1)             (raw delta — no drift correction)
    M1    bias:    ĉ^t = c^(t-1) + b_t       (mean-shift only)
    M_iso scaled:  ĉ^t = α_t c^(t-1) + b_t   (isotropic scale + bias, 2 params)
    M2    affine:  ĉ^t = A_t c^(t-1) + b_t   (full ridge map)

Comparing residual norms across M0/M1/M2 quantifies how much of the
"shift" is shared current vs word-specific motion.

Inputs (epochs/output/):
    centroids_epochs.parquet               (targets)
    centroids_epochs_controls.parquet      (concrete-noun controls)
    centroids_epochs_controls_theo.parquet (theological-invariant controls)

Output:
    epochs/output/timeline_residual_epochs.csv
    epochs/output/affine_drift_run_log.json

Usage:
    python epochs/affine_drift.py
    python epochs/affine_drift.py --controls=concrete   # ridge on 45 only
    python epochs/affine_drift.py --controls=theo       # ridge on 27 only
    # default: pooled (72 anchors)
"""

import os
import sys
import json
import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd

from config import EPOCHS, EPOCHS_OUTPUT_DIR

# ── controls source selector ──────────────────────────────
_CONTROLS_FLAG = next(
    (a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--controls=")),
    "pooled",
).lower()
if _CONTROLS_FLAG not in {"concrete", "theo", "pooled"}:
    raise SystemExit(
        f"Unknown --controls value '{_CONTROLS_FLAG}'. "
        "Use 'concrete', 'theo', or 'pooled'."
    )

_OUT_SUFFIX_MAP = {"concrete": "_concrete", "theo": "_theo", "pooled": ""}
_OUT_SUFFIX = _OUT_SUFFIX_MAP[_CONTROLS_FLAG]

# ── embedder-ablation tag (centroids parquet suffix) ───────────
# --centroids-tag=<slug> selects centroids_epochs*__<slug>.parquet inputs
# and appends __<slug> to ALL output filenames so multiple embedders coexist.
_CENTROIDS_TAG = next(
    (a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--centroids-tag=")),
    "",
).strip()
_CTAG_IN = f"__{_CENTROIDS_TAG}" if _CENTROIDS_TAG else ""
_CTAG_OUT = f"__{_CENTROIDS_TAG}" if _CENTROIDS_TAG else ""

# --dir=<path> overrides where centroids are read / timelines written
# (default: config.EPOCHS_OUTPUT_DIR). Useful for epochs_v2/newcorpus tags.
_DATA_DIR = next(
    (a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--dir=")),
    EPOCHS_OUTPUT_DIR,
).strip() or EPOCHS_OUTPUT_DIR

# --exclude=w1,w2,... drops these words from the CONTROL set before fitting
# (placebo-vetting repeat offenders). Targets are unaffected.
_EXCLUDE_CONTROLS = {
    w.strip() for a in sys.argv[1:] if a.startswith("--exclude=")
    for w in a.split("=", 1)[1].split(",") if w.strip()
}

TARGETS_PQ = os.path.join(_DATA_DIR, f"centroids_epochs{_CTAG_IN}.parquet")
CTRL_CONCRETE_PQ = os.path.join(
    _DATA_DIR, f"centroids_epochs_controls{_CTAG_IN}.parquet"
)
CTRL_THEO_PQ = os.path.join(
    _DATA_DIR, f"centroids_epochs_controls_theo{_CTAG_IN}.parquet"
)
OUT_CSV = os.path.join(
    _DATA_DIR, f"timeline_residual_epochs{_OUT_SUFFIX}{_CTAG_OUT}.csv"
)
RUN_LOG = os.path.join(
    _DATA_DIR, f"affine_drift_run_log{_OUT_SUFFIX}{_CTAG_OUT}.json"
)

# --epochs-from-data: derive cell names (and hence transitions) from the
# centroids parquet instead of config.EPOCHS. Needed for per-pope runs, whose
# cell names (e.g. 1939_pius_xii) sort chronologically by construction.
_EPOCHS_FROM_DATA = "--epochs-from-data" in sys.argv

EPOCH_NAMES = list(EPOCHS.keys())
TRANSITIONS = list(zip(EPOCH_NAMES[:-1], EPOCH_NAMES[1:]))
PERCENTILE = 95.0
RIDGE_LAMBDAS = np.logspace(-4, 4, 33)  # CV grid for λ
KFOLDS = 5
KFOLD_SEED = 0


# ── data loading ──────────────────────────────────────────
def _load_centroids(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. Run epochs/export_centroids.py first "
            "(on the cluster, then download)."
        )
    df = pd.read_parquet(path)
    # centroid stored as list → stack into (N, D) matrix
    df = df.copy()
    df["centroid"] = df["centroid"].apply(lambda v: np.asarray(v, dtype=np.float32))
    return df


def _pivot(df: pd.DataFrame, src: str, dst: str) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Return (words, X[N,D], Y[N,D]) for words with centroids in BOTH src and dst."""
    a = df[df["epoch"] == src].set_index("word")["centroid"]
    b = df[df["epoch"] == dst].set_index("word")["centroid"]
    common = sorted(set(a.index) & set(b.index))
    if not common:
        return [], np.zeros((0, 0)), np.zeros((0, 0))
    X = np.stack([a[w] for w in common])
    Y = np.stack([b[w] for w in common])
    return common, X, Y


def _load_pooled_controls() -> pd.DataFrame:
    if _CONTROLS_FLAG == "concrete":
        pooled = _load_centroids(CTRL_CONCRETE_PQ)
    elif _CONTROLS_FLAG == "theo":
        pooled = _load_centroids(CTRL_THEO_PQ)
    else:
        a = _load_centroids(CTRL_CONCRETE_PQ)
        b = _load_centroids(CTRL_THEO_PQ)
        pooled = pd.concat([a, b], ignore_index=True)
        pooled = pooled.drop_duplicates(subset=["word", "epoch"])
    if _EXCLUDE_CONTROLS:
        n_before = pooled["word"].nunique()
        pooled = pooled[~pooled["word"].isin(_EXCLUDE_CONTROLS)]
        print(f"   --exclude: dropped "
              f"{n_before - pooled['word'].nunique()} control words "
              f"({', '.join(sorted(_EXCLUDE_CONTROLS))})")
    return pooled


# ── ridge with dual form + k-fold CV null ──────────────────
def _fit_predict_dual(Xtr: np.ndarray, Ytr: np.ndarray,
                     Xte: np.ndarray, lam: float):
    """Fit ridge on (Xtr, Ytr), predict Xte. Centred internally.

    Dual form: M = (K_tr + λI)^{-1} Yc_tr, ŷ = mu_Y + (Xc_tr Xc_te) M.
    Returns predictions on Xte.
    """
    mu_X = Xtr.mean(axis=0)
    mu_Y = Ytr.mean(axis=0)
    Xc_tr = Xtr - mu_X
    Yc_tr = Ytr - mu_Y
    K = Xc_tr @ Xc_tr.T
    M = np.linalg.solve(K + lam * np.eye(len(Xc_tr)), Yc_tr)
    sims = Xc_tr @ (Xte - mu_X).T          # (N_tr, N_te)
    return mu_Y + sims.T @ M                # (N_te, D)


def _kfold_residuals(X: np.ndarray, Y: np.ndarray, lam: float,
                     k: int = KFOLDS, seed: int = KFOLD_SEED) -> np.ndarray:
    """k-fold CV residual norms on controls — honest held-out null."""
    from sklearn.model_selection import KFold
    kf = KFold(n_splits=k, shuffle=True, random_state=seed)
    out = []
    for tr, te in kf.split(X):
        yhat = _fit_predict_dual(X[tr], Y[tr], X[te], lam)
        out.append(np.linalg.norm(Y[te] - yhat, axis=1))
    return np.concatenate(out)


def _fit_iso(Xtr: np.ndarray, Ytr: np.ndarray):
    """Fit y = α x + b by LSE (2 params: scalar α + bias). Returns (α, mu_X, mu_Y)."""
    mu_X = Xtr.mean(axis=0)
    mu_Y = Ytr.mean(axis=0)
    Xc = Xtr - mu_X
    Yc = Ytr - mu_Y
    num = float(np.sum(Xc * Yc))
    den = float(np.sum(Xc * Xc))
    alpha = num / den if den > 0 else 1.0
    return alpha, mu_X, mu_Y


def _kfold_residuals_iso(X: np.ndarray, Y: np.ndarray,
                         k: int = KFOLDS, seed: int = KFOLD_SEED) -> np.ndarray:
    """k-fold CV residual norms for the isotropic-scale model."""
    from sklearn.model_selection import KFold
    kf = KFold(n_splits=k, shuffle=True, random_state=seed)
    out = []
    for tr, te in kf.split(X):
        alpha, mu_X, mu_Y = _fit_iso(X[tr], Y[tr])
        yhat = mu_Y + alpha * (X[te] - mu_X)
        out.append(np.linalg.norm(Y[te] - yhat, axis=1))
    return np.concatenate(out)


def _select_lambda(X: np.ndarray, Y: np.ndarray) -> float:
    """Pick λ minimising mean k-fold residual norm."""
    best = (np.inf, float(RIDGE_LAMBDAS[0]))
    for lam in RIDGE_LAMBDAS:
        score = float(_kfold_residuals(X, Y, lam).mean())
        if score < best[0]:
            best = (score, float(lam))
    return best[1]


# ── per-transition fit + apply to targets ─────────────────
def _fit_transition(ctrl_X: np.ndarray, ctrl_Y: np.ndarray):
    """Fit M0/M1/M2 on controls; build held-out residual nulls.

    M0/M1 nulls are LOO (closed-form, unbiased: M0 has no parameters,
    M1 has only a single mean-shift vector).
    M2 null is k-fold CV (genuine held-out, honest in D≫N regime).
    """
    N = len(ctrl_X)

    # M2: ridge with k-fold-CV-selected λ
    lam = _select_lambda(ctrl_X, ctrl_Y)
    cv_resid_M2 = _kfold_residuals(ctrl_X, ctrl_Y, lam)  # (N,)

    # M_iso: scalar scale + bias — k-fold CV null
    cv_resid_iso = _kfold_residuals_iso(ctrl_X, ctrl_Y)
    alpha_full, mu_X_full, mu_Y_full = _fit_iso(ctrl_X, ctrl_Y)

    # M1: bias only — held-out shared shift = mean of the other N-1 deltas
    delta_ctrl = ctrl_Y - ctrl_X                       # N×D
    mean_all = delta_ctrl.mean(axis=0)
    loo_shift = (N * mean_all - delta_ctrl) / (N - 1)  # N×D, leave-one-out
    cv_resid_M1 = np.linalg.norm(delta_ctrl - loo_shift, axis=1)

    # M0: raw delta — no parameters → trivial
    cv_resid_M0 = np.linalg.norm(delta_ctrl, axis=1)

    return {
        "lambda": lam,
        "alpha": alpha_full,
        "X": ctrl_X, "Y": ctrl_Y,
        "mean_shift": mean_all,
        "mu_X": mu_X_full,
        "mu_Y": mu_Y_full,
        "ctrl_null": {
            "M0": cv_resid_M0,
            "M1": cv_resid_M1,
            "M_iso": cv_resid_iso,
            "M2": cv_resid_M2,
        },
    }


def _predict_target(fit: dict, x: np.ndarray) -> dict[str, np.ndarray]:
    """Apply M0/M1/M_iso/M2 to a single target centroid x at era t-1."""
    yhat_M2 = _fit_predict_dual(fit["X"], fit["Y"], x[None], fit["lambda"])[0]
    yhat_iso = fit["mu_Y"] + fit["alpha"] * (x - fit["mu_X"])
    return {
        "M0": x.copy(),
        "M1": x + fit["mean_shift"],
        "M_iso": yhat_iso,
        "M2": yhat_M2,
    }


# ── main ──────────────────────────────────────────────────
def main():
    print(f"1. Loading centroids (controls={_CONTROLS_FLAG})…")
    targets = _load_centroids(TARGETS_PQ)
    controls = _load_pooled_controls()

    n_ctrl_words = controls["word"].nunique()
    print(f"   targets: {targets['word'].nunique()} words, {len(targets)} (word,epoch) rows")
    print(f"   controls: {n_ctrl_words} words, {len(controls)} (word,epoch) rows")

    global EPOCH_NAMES, TRANSITIONS
    if _EPOCHS_FROM_DATA:
        EPOCH_NAMES = sorted(set(targets["epoch"]) | set(controls["epoch"]))
        TRANSITIONS = list(zip(EPOCH_NAMES[:-1], EPOCH_NAMES[1:]))
        print(f"   --epochs-from-data: {len(EPOCH_NAMES)} cells → "
              f"{len(TRANSITIONS)} transitions: {EPOCH_NAMES}")

    rows = []
    per_transition_meta = []

    for src, dst in TRANSITIONS:
        print(f"\n2. Transition  {src} → {dst}")

        c_words, cX, cY = _pivot(controls, src, dst)
        if len(c_words) < 5:
            print(f"   ⚠  only {len(c_words)} controls span this transition — skipping")
            continue
        print(f"   controls spanning transition: {len(c_words)}")

        fit = _fit_transition(cX, cY)
        print(f"   ridge λ (5-fold CV): {fit['lambda']:.4g}   "
              f"α (M_iso): {fit['alpha']:.4f}")
        models = ("M0", "M1", "M_iso", "M2")
        for m in models:
            v = fit["ctrl_null"][m]
            print(f"   control held-out ‖resid‖   {m:>5}:  mean={v.mean():.4f}  "
                  f"q95={np.percentile(v, PERCENTILE):.4f}")

        thr = {m: float(np.percentile(fit["ctrl_null"][m], PERCENTILE)) for m in models}
        ctrl_mean = {m: float(fit["ctrl_null"][m].mean()) for m in models}

        # ── targets: residual norms under each model ──
        t_words, tX, tY = _pivot(targets, src, dst)
        if not t_words:
            continue

        for i, w in enumerate(t_words):
            yhat = _predict_target(fit, tX[i])
            resid_norms = {m: float(np.linalg.norm(tY[i] - yhat[m])) for m in models}
            row = {"word": w, "src": src, "dst": dst, "n_controls": len(c_words)}
            for m in models:
                row[f"resid_{m}"] = resid_norms[m]
                row[f"ctrl_q95_{m}"] = thr[m]
                row[f"ctrl_mean_{m}"] = ctrl_mean[m]
                row[f"excess_{m}"] = resid_norms[m] - ctrl_mean[m]
                row[f"sig_{m}"] = resid_norms[m] > thr[m]
            rows.append(row)

        per_transition_meta.append({
            "src": src, "dst": dst,
            "n_controls": len(c_words),
            "n_targets": len(t_words),
            "lambda": fit["lambda"],
            "alpha_iso": fit["alpha"],
            "ctrl_q95": thr, "ctrl_mean": ctrl_mean,
        })

    out = pd.DataFrame(rows)
    out.to_csv(OUT_CSV, index=False)
    print(f"\nWrote {OUT_CSV}  ({len(out)} (word, transition) rows)")

    # ── per-target rollup ──
    if len(out):
        agg_kwargs = {"n_transitions": ("dst", "count")}
        models_all = ("M0", "M1", "M_iso", "M2")
        for m in models_all:
            agg_kwargs[f"max_resid_{m}"] = (f"resid_{m}", "max")
            agg_kwargs[f"max_excess_{m}"] = (f"excess_{m}", "max")
            agg_kwargs[f"any_sig_{m}"] = (f"sig_{m}", "any")
        roll = out.groupby("word").agg(**agg_kwargs).sort_values("max_excess_M0", ascending=False)

        print("\nStrict survivors per model (any transition):")
        for m in models_all:
            n = int(roll[f"any_sig_{m}"].sum())
            print(f"   {m:>5}: {n} / {len(roll)}")

        print("\nTop 20 by max excess M0 (raw-delta) residual norm:")
        cols = ["max_resid_M0", "max_excess_M0", "any_sig_M0",
                "max_excess_M_iso", "any_sig_M_iso",
                "max_excess_M2", "any_sig_M2", "n_transitions"]
        print(roll[cols].head(20).to_string())

        for m in ("M0", "M_iso", "M2"):
            survivors = roll[roll[f"any_sig_{m}"]].index.tolist()
            print(f"\n{m} survivors ({len(survivors)}):")
            print("  " + ", ".join(survivors))

    meta = {
        "timestamp": datetime.datetime.now().isoformat(),
        "controls_flag": _CONTROLS_FLAG,
        "excluded_controls": sorted(_EXCLUDE_CONTROLS),
        "epochs_from_data": _EPOCHS_FROM_DATA,
        "epoch_names": EPOCH_NAMES,
        "transitions": per_transition_meta,
        "ridge_lambda_grid": RIDGE_LAMBDAS.tolist(),
        "percentile": PERCENTILE,
        "output_csv": OUT_CSV,
        "n_rows": len(out),
    }
    with open(RUN_LOG, "w") as f:
        json.dump(meta, f, indent=2, default=float)
    print(f"\nRun log → {RUN_LOG}")


if __name__ == "__main__":
    main()
