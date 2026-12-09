"""
epochs / Stress test 6: geometry diagnostics for the M_iso model class.
=======================================================================

Four diagnostics that probe whether the isotropic-scale-plus-bias map is
the right model class, bundled because they share the fitted objects:

  (a) bias magnitude ||b_t||: how large is the corpus-wide translation
      relative to typical control displacement? (the component of "drift"
      untouched by the attenuation story)
  (b) time symmetry: alpha_fwd * alpha_bwd equals the squared centred
      correlation r^2 between epoch centroids; under the errors-in-
      variables reading, r^2 ~ lambda_src * lambda_dst (reliability
      product). Large asymmetry between alpha_fwd and alpha_bwd flags
      unequal noise, not model failure; a LOW r^2 flags a weak shared
      signal.
  (c) residual isotropy: PCA of control residuals vs a Gaussian null with
      matched (N, D). If residual variance concentrates in a few
      directions beyond the Gaussian baseline, the scalar map is missing
      shared structure (an argument for a richer map).
  (d) M_rot — orthogonal Procrustes rotation (+ bias, and a scaled
      variant) as a middle model between M_iso (2 params) and M2 (~10^6):
      fitted per fold on controls, honest 5-fold-CV null, survivors
      compared with M_iso's. If M_rot behaves like M2 (over-flagging),
      rotation is already too many parameters at N~70; if it agrees with
      M_iso, the isotropy choice is vindicated.

CLI (affine_drift conventions):
    --dir=<path>  --centroids-tag=<slug>  --controls=<pooled|concrete|theo>

Outputs (in --dir):
    stress_geometry{suffix}{tag}.csv        (per-target M_rot retest)
    stress_geometry_log{suffix}{tag}.json   (diagnostics a-c + summaries)
"""

import os
import sys
import json
import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np

import affine_drift as ad

MIN_CONTROLS = 10
GAUSS_SIMS = 20

OUT_CSV = os.path.join(
    ad._DATA_DIR, f"stress_geometry{ad._OUT_SUFFIX}{ad._CTAG_OUT}.csv"
)
RUN_LOG = os.path.join(
    ad._DATA_DIR, f"stress_geometry_log{ad._OUT_SUFFIX}{ad._CTAG_OUT}.json"
)


def _fit_procrustes(X: np.ndarray, Y: np.ndarray, scaled: bool):
    """Orthogonal Procrustes: min ||Yc - Xc R|| over rotations R
    (optionally with a global scale). Returns (R, s, mu_X, mu_Y)."""
    mu_X, mu_Y = X.mean(axis=0), Y.mean(axis=0)
    Xc, Yc = X - mu_X, Y - mu_Y
    U, S, Vt = np.linalg.svd(Xc.T @ Yc)
    R = U @ Vt
    s = float(S.sum() / (Xc * Xc).sum()) if scaled else 1.0
    return R, s, mu_X, mu_Y


def _kfold_residuals_rot(X, Y, scaled, k=ad.KFOLDS, seed=ad.KFOLD_SEED):
    from sklearn.model_selection import KFold
    kf = KFold(n_splits=k, shuffle=True, random_state=seed)
    out = []
    for tr, te in kf.split(X):
        R, s, mu_X, mu_Y = _fit_procrustes(X[tr], Y[tr], scaled)
        yhat = mu_Y + s * ((X[te] - mu_X) @ R)
        out.append(np.linalg.norm(Y[te] - yhat, axis=1))
    return np.concatenate(out)


def _participation_ratio(eigs: np.ndarray) -> float:
    return float(eigs.sum() ** 2 / (eigs ** 2).sum())


def main():
    import pandas as pd

    targets = ad._load_centroids(ad.TARGETS_PQ)
    controls = ad._load_pooled_controls()
    rng = np.random.default_rng(0)
    print(f"dir={ad._DATA_DIR} tag='{ad._CENTROIDS_TAG}' "
          f"controls={controls['word'].nunique()}")

    rows, meta = [], []
    for src, dst in ad.TRANSITIONS:
        c_words, cX, cY = ad._pivot(controls, src, dst)
        if len(c_words) < MIN_CONTROLS:
            continue
        N, D = cX.shape
        print(f"\n=== {src} -> {dst}  ({N} controls) ===")

        # (a) bias magnitude
        alpha, mu_X, mu_Y = ad._fit_iso(cX, cY)
        b = mu_Y - alpha * mu_X
        disp = np.linalg.norm(cY - cX, axis=1)
        print(f"(a) ||b_t|| = {np.linalg.norm(b):.4f}   "
              f"mean control ||delta|| = {disp.mean():.4f}   "
              f"mean ||centroid|| = {np.linalg.norm(cY, axis=1).mean():.4f}")

        # (b) time symmetry
        Xc, Yc = cX - mu_X, cY - cY.mean(axis=0)
        a_fwd = float((Xc * Yc).sum() / (Xc * Xc).sum())
        a_bwd = float((Xc * Yc).sum() / (Yc * Yc).sum())
        r2 = float((Xc * Yc).sum() ** 2 / ((Xc * Xc).sum() * (Yc * Yc).sum()))
        print(f"(b) alpha_fwd={a_fwd:.4f}  alpha_bwd={a_bwd:.4f}  "
              f"product={a_fwd * a_bwd:.4f}  r^2={r2:.4f}")

        # (c) residual isotropy vs Gaussian null
        resid = cY - (mu_Y + alpha * (cX - mu_X))
        resid_c = resid - resid.mean(axis=0)
        eigs = np.linalg.svd(resid_c, compute_uv=False) ** 2
        pc1 = float(eigs[0] / eigs.sum())
        pr = _participation_ratio(eigs)
        g_pc1, g_pr = [], []
        for _ in range(GAUSS_SIMS):
            g = rng.standard_normal((N, D)).astype(np.float32)
            g *= (np.linalg.norm(resid, axis=1) /
                  np.linalg.norm(g, axis=1))[:, None]  # match row norms
            gc = g - g.mean(axis=0)
            ge = np.linalg.svd(gc, compute_uv=False) ** 2
            g_pc1.append(ge[0] / ge.sum())
            g_pr.append(_participation_ratio(ge))
        print(f"(c) residual PC1 share = {pc1:.3f} "
              f"(gaussian {np.mean(g_pc1):.3f} +- {np.std(g_pc1):.3f})   "
              f"participation ratio = {pr:.1f} "
              f"(gaussian {np.mean(g_pr):.1f} +- {np.std(g_pr):.1f})")

        # (d) M_rot / M_rot_scaled with honest CV nulls
        iso_null = ad._kfold_residuals_iso(cX, cY)
        q95 = {"M_iso": float(np.percentile(iso_null, ad.PERCENTILE))}
        fits = {}
        for name, scaled in (("M_rot", False), ("M_rot_s", True)):
            null = _kfold_residuals_rot(cX, cY, scaled)
            q95[name] = float(np.percentile(null, ad.PERCENTILE))
            fits[name] = _fit_procrustes(cX, cY, scaled)
            print(f"(d) {name}: ctrl held-out mean={null.mean():.4f} "
                  f"q95={q95[name]:.4f}"
                  + (f"  (s={fits[name][1]:.4f})" if scaled else ""))
        print(f"    M_iso: q95={q95['M_iso']:.4f} (reference)")

        t_words, tX, tY = ad._pivot(targets, src, dst)
        n_sig = dict.fromkeys(("M_iso", "M_rot", "M_rot_s"), 0)
        for i, w in enumerate(t_words):
            r_iso = float(np.linalg.norm(
                tY[i] - (mu_Y + alpha * (tX[i] - mu_X))))
            row = {"word": w, "src": src, "dst": dst,
                   "resid_M_iso": r_iso,
                   "sig_M_iso": r_iso > q95["M_iso"]}
            n_sig["M_iso"] += row["sig_M_iso"]
            for name in ("M_rot", "M_rot_s"):
                R, s, mX, mY = fits[name]
                r = float(np.linalg.norm(
                    tY[i] - (mY + s * ((tX[i] - mX) @ R))))
                row[f"resid_{name}"] = r
                row[f"sig_{name}"] = r > q95[name]
                n_sig[name] += row[f"sig_{name}"]
            rows.append(row)
        print(f"    survivors: M_iso {n_sig['M_iso']} | "
              f"M_rot {n_sig['M_rot']} | M_rot_s {n_sig['M_rot_s']} "
              f"(of {len(t_words)})")

        meta.append({
            "src": src, "dst": dst, "n_controls": N,
            "bias_norm": float(np.linalg.norm(b)),
            "mean_ctrl_displacement": float(disp.mean()),
            "alpha_fwd": a_fwd, "alpha_bwd": a_bwd, "r2": r2,
            "resid_pc1_share": pc1, "resid_pc1_gauss": float(np.mean(g_pc1)),
            "resid_participation_ratio": pr,
            "resid_pr_gauss": float(np.mean(g_pr)),
            "q95": q95, "n_sig": n_sig, "n_targets": len(t_words),
        })

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)

    if len(df):
        per = df.groupby("word").agg(
            iso=("sig_M_iso", "any"), rot=("sig_M_rot", "any"),
            rots=("sig_M_rot_s", "any"))
        print(f"\nPer-word (any transition): M_iso {int(per.iso.sum())} | "
              f"M_rot {int(per.rot.sum())} | M_rot_s {int(per.rots.sum())}")
        print(f"  iso&rot_s overlap: {int((per.iso & per.rots).sum())} | "
              f"iso-only: {sorted(per[per.iso & ~per.rots].index)} | "
              f"rot_s-only: {sorted(per[~per.iso & per.rots].index)}")

    with open(RUN_LOG, "w") as f:
        json.dump({
            "timestamp": datetime.datetime.now().isoformat(),
            "controls_flag": ad._CONTROLS_FLAG,
            "data_dir": ad._DATA_DIR, "centroids_tag": ad._CENTROIDS_TAG,
            "gauss_sims": GAUSS_SIMS,
            "transitions": meta, "output_csv": OUT_CSV,
        }, f, indent=2, default=float)
    print(f"\nWrote {OUT_CSV}\nRun log -> {RUN_LOG}")


if __name__ == "__main__":
    main()
