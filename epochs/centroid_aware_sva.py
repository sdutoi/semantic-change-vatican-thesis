"""
epochs / Centroid-aware SVA + orbital displacement.
================================================================

Operates in the M_iso frame where the corpus-wide contraction
    c^(t) = α_t c^(t-1) + b_t + ε,    α_t ≈ 0.74 (pooled)
is the calibrated noise floor (see epochs/affine_drift.py and
maths_and_metrics/overview.tex §14.4).

For every (word, transition) we compute:

  s_w        = c_w^(t) - c_w^(t-1)              raw shift vector
  s_ctrl     = mean_{c∈C}( c^(t) - c^(t-1) )    controls' mean shift
  ε_w        = c_w^(t) - (α_t c_w^(t-1) + b_t)  M_iso residual
  ρ_w^(t)    = c_w^(t) - mean_{c∈C} c^(t)       offset from controls' mean
  c*_t       = b_t / (1 - α_t)                   M_iso fixed point
  predicted  = (1 - α_t) · ‖c_w^(t-1) - c*_t‖   M_iso-predicted shift mag

Metrics:

  (1)    SVA      = cos(s_w, s_ctrl)
                    +1: mover follows corpus drift
                     0: orthogonal motion
                    -1: mover anti-aligned

  (2)    ORB      = ‖ρ_w^(T_last) - ρ_w^(T_first)‖   (per-word, era 1 → era 5)

  weighted norm  = ‖ε_w‖ / predicted     (per-transition; > 1 ⇒ more
                                          motion than M_iso predicts at
                                          the word's radial position)

Inputs:
    epochs/output/centroids_epochs.parquet
    epochs/output/centroids_epochs_controls.parquet
    epochs/output/centroids_epochs_controls_theo.parquet

Outputs:
    epochs/output/centroid_aware_sva.csv          (per word × transition)
    epochs/output/orbital_displacement.csv        (per word, era 1→T)

Usage:
    python epochs/centroid_aware_sva.py
    python epochs/centroid_aware_sva.py --controls=concrete
    python epochs/centroid_aware_sva.py --controls=theo
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd

from config import EPOCHS, EPOCHS_OUTPUT_DIR

_CONTROLS_FLAG = next(
    (a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--controls=")),
    "pooled",
).lower()
if _CONTROLS_FLAG not in {"concrete", "theo", "pooled"}:
    raise SystemExit(f"Unknown --controls value '{_CONTROLS_FLAG}'.")

_OUT_SUFFIX_MAP = {"concrete": "_concrete", "theo": "_theo", "pooled": ""}
_OUT_SUFFIX = _OUT_SUFFIX_MAP[_CONTROLS_FLAG]

# ── embedder-ablation tag (centroids parquet suffix) ───────────
_CENTROIDS_TAG = next(
    (a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--centroids-tag=")),
    "",
).strip()
_CTAG_IN = f"__{_CENTROIDS_TAG}" if _CENTROIDS_TAG else ""
_CTAG_OUT = f"__{_CENTROIDS_TAG}" if _CENTROIDS_TAG else ""

TARGETS_PQ = os.path.join(EPOCHS_OUTPUT_DIR, f"centroids_epochs{_CTAG_IN}.parquet")
CTRL_CONCRETE_PQ = os.path.join(
    EPOCHS_OUTPUT_DIR, f"centroids_epochs_controls{_CTAG_IN}.parquet"
)
CTRL_THEO_PQ = os.path.join(
    EPOCHS_OUTPUT_DIR, f"centroids_epochs_controls_theo{_CTAG_IN}.parquet"
)
SVA_CSV = os.path.join(
    EPOCHS_OUTPUT_DIR, f"centroid_aware_sva{_OUT_SUFFIX}{_CTAG_OUT}.csv"
)
ORB_CSV = os.path.join(
    EPOCHS_OUTPUT_DIR, f"orbital_displacement{_OUT_SUFFIX}{_CTAG_OUT}.csv"
)

EPOCH_NAMES = list(EPOCHS.keys())
TRANSITIONS = list(zip(EPOCH_NAMES[:-1], EPOCH_NAMES[1:]))


def _load(path: str) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df = df.copy()
    df["centroid"] = df["centroid"].apply(lambda v: np.asarray(v, dtype=np.float32))
    return df


def _load_pooled_controls() -> pd.DataFrame:
    if _CONTROLS_FLAG == "concrete":
        return _load(CTRL_CONCRETE_PQ)
    if _CONTROLS_FLAG == "theo":
        return _load(CTRL_THEO_PQ)
    return pd.concat([_load(CTRL_CONCRETE_PQ), _load(CTRL_THEO_PQ)],
                     ignore_index=True).drop_duplicates(subset=["word", "epoch"])


def _pivot(df: pd.DataFrame, src: str, dst: str):
    a = df[df["epoch"] == src].set_index("word")["centroid"]
    b = df[df["epoch"] == dst].set_index("word")["centroid"]
    common = sorted(set(a.index) & set(b.index))
    if not common:
        return [], np.zeros((0, 0)), np.zeros((0, 0))
    return common, np.stack([a[w] for w in common]), np.stack([b[w] for w in common])


def _fit_iso(X, Y):
    mu_X = X.mean(axis=0); mu_Y = Y.mean(axis=0)
    Xc = X - mu_X; Yc = Y - mu_Y
    num = float(np.sum(Xc * Yc)); den = float(np.sum(Xc * Xc))
    alpha = num / den if den > 0 else 1.0
    return alpha, mu_X, mu_Y


def _cos(u, v, eps=1e-12):
    nu = np.linalg.norm(u); nv = np.linalg.norm(v)
    return float(u @ v) / max(nu * nv, eps)


def main():
    targets  = _load(TARGETS_PQ)
    controls = _load_pooled_controls()
    print(f"controls={_CONTROLS_FLAG}  "
          f"targets={targets['word'].nunique()}w  "
          f"controls={controls['word'].nunique()}w")

    sva_rows = []
    # cache per-era controls' mean centroid (used for orbital displacement)
    ctrl_mean_per_epoch = {}

    for src, dst in TRANSITIONS:
        c_words, cX, cY = _pivot(controls, src, dst)
        if len(c_words) < 5:
            continue
        alpha, mu_X, mu_Y = _fit_iso(cX, cY)
        b = mu_Y - alpha * mu_X
        c_star = b / (1.0 - alpha) if abs(1.0 - alpha) > 1e-6 else None
        s_ctrl = (cY - cX).mean(axis=0)        # corpus-wide mean shift
        ctrl_mean_per_epoch[src] = mu_X
        ctrl_mean_per_epoch[dst] = mu_Y        # last write wins; fine

        t_words, tX, tY = _pivot(targets, src, dst)
        for i, w in enumerate(t_words):
            x = tX[i]; y = tY[i]
            s_w = y - x
            yhat_iso = mu_Y + alpha * (x - mu_X)
            eps = y - yhat_iso
            sva = _cos(s_w, s_ctrl)
            d_to_fixed = float(np.linalg.norm(x - c_star)) if c_star is not None else np.nan
            predicted_mag = (1.0 - alpha) * d_to_fixed if c_star is not None else np.nan
            eps_norm = float(np.linalg.norm(eps))
            sva_rows.append({
                "word": w, "src": src, "dst": dst,
                "alpha": alpha,
                "shift_norm": float(np.linalg.norm(s_w)),
                "ctrl_shift_norm": float(np.linalg.norm(s_ctrl)),
                "sva": sva,
                "resid_M_iso": eps_norm,
                "dist_to_fixed_pt": d_to_fixed,
                "predicted_mag": predicted_mag,
                "weighted_excess": eps_norm / predicted_mag if predicted_mag and predicted_mag > 0 else np.nan,
                "rho_src_norm": float(np.linalg.norm(x - mu_X)),
                "rho_dst_norm": float(np.linalg.norm(y - mu_Y)),
            })

    sva = pd.DataFrame(sva_rows)
    sva.to_csv(SVA_CSV, index=False)
    print(f"\nWrote {SVA_CSV}  ({len(sva)} rows)")

    # ── orbital displacement: era 1 → era T per word ──────
    first, last = EPOCH_NAMES[0], EPOCH_NAMES[-1]
    if first in ctrl_mean_per_epoch and last in ctrl_mean_per_epoch:
        mu0 = ctrl_mean_per_epoch[first]; muT = ctrl_mean_per_epoch[last]
        a0 = targets[targets["epoch"] == first].set_index("word")["centroid"]
        aT = targets[targets["epoch"] == last].set_index("word")["centroid"]
        common = sorted(set(a0.index) & set(aT.index))
        orb = []
        for w in common:
            rho0 = a0[w] - mu0
            rhoT = aT[w] - muT
            orb.append({
                "word": w,
                "rho0_norm": float(np.linalg.norm(rho0)),
                "rhoT_norm": float(np.linalg.norm(rhoT)),
                "orbital_disp": float(np.linalg.norm(rhoT - rho0)),
                "raw_disp":     float(np.linalg.norm(aT[w] - a0[w])),
                "cos_rho0_rhoT": _cos(rho0, rhoT),
            })
        orb_df = pd.DataFrame(orb).sort_values("orbital_disp", ascending=False)
        orb_df.to_csv(ORB_CSV, index=False)
        print(f"Wrote {ORB_CSV}  ({len(orb_df)} words)")
    else:
        orb_df = pd.DataFrame()

    # ── summary printouts ─────────────────────────────────
    print("\n── SVA distribution (per (word, transition)) ──")
    print(sva["sva"].describe().to_string())
    qs = sva["sva"].quantile([0.05, 0.25, 0.5, 0.75, 0.95])
    print("\nquantiles:")
    print(qs.to_string())

    # bring in M_iso strict flag from existing residual CSV
    mi_csv = os.path.join(EPOCHS_OUTPUT_DIR, f"timeline_residual_epochs{_OUT_SUFFIX}.csv")
    if os.path.exists(mi_csv):
        mi = pd.read_csv(mi_csv)[["word", "src", "dst", "sig_M_iso", "excess_M_iso"]]
        sva_m = sva.merge(mi, on=["word", "src", "dst"], how="left")
        print("\n── SVA conditioned on M_iso strict flag ──")
        print(sva_m.groupby("sig_M_iso")["sva"].describe()[["count","mean","std","min","max"]].to_string())

        print("\n── weighted_excess (‖ε‖ / predicted_mag) by M_iso flag ──")
        print(sva_m.groupby("sig_M_iso")["weighted_excess"].describe()[["count","mean","50%","max"]].to_string())

        print("\nTop 15 weighted_excess (centrally located but high residual):")
        cols = ["word","src","dst","weighted_excess","resid_M_iso","dist_to_fixed_pt","sva","sig_M_iso"]
        print(sva_m.sort_values("weighted_excess", ascending=False).head(15)[cols].to_string(index=False))

    if len(orb_df):
        print("\n── Top 20 by orbital displacement (era 1 → era T) ──")
        print(orb_df.head(20).to_string(index=False))

        # Cross-check: do sAMD-strict and M_iso-strict words sit higher in orbital ranking?
        samd_csv = os.path.join(EPOCHS_OUTPUT_DIR, "timeline_samd_epochs_excess_pooled.csv")
        if os.path.exists(samd_csv):
            samd = pd.read_csv(samd_csv)
            samd_strict = set(samd.loc[samd["sig_strict"] == True, "word"])
            mi_strict = set(mi.loc[mi["sig_M_iso"] == True, "word"]) if os.path.exists(mi_csv) else set()
            orb_df["sAMD_strict"] = orb_df["word"].isin(samd_strict)
            orb_df["M_iso_strict"] = orb_df["word"].isin(mi_strict)
            print("\nMean orbital displacement by strict-flag class:")
            print(orb_df.groupby(["sAMD_strict","M_iso_strict"])["orbital_disp"].agg(["count","mean","median"]).to_string())


if __name__ == "__main__":
    main()
