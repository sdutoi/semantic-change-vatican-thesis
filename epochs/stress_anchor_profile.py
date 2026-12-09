"""
epochs / Stress test 7: anchor-profile (second-order) drift — no fitted map.
============================================================================

The "static anchors" alternative: instead of fitting any map between epoch
spaces, represent each word-epoch cell by its vector of cosine similarities
to the control centroids of the SAME epoch ("semantic profile"), and score
drift as the change of that profile across epochs. Corpus-wide motion that
affects the word and the anchors equally cancels by construction; no alpha,
no b, no isotropy assumption, no cross-epoch geometry at all.

  profile_w^(t)[j] = cos( c_w^(t), c_anchor_j^(t) )
  drift_w          = 1 - corr( profile_w^(t-1), profile_w^(t) )
                     (Pearson on the centred profiles; L2 also reported)

Null floor: each control is scored the same way against the OTHER anchors
(leave-one-out, so a control never appears in its own profile), q95 as
always. Survivors + ranking are compared against M_iso.

Interpretation:
  * high rank correlation with M_iso -> findings are robust to model class
    (the map isn't doing the work);
  * anchor-profile-only or M_iso-only survivors -> genuinely model-
    dependent calls, report as such.

CLI (affine_drift conventions):
    --dir=<path>  --centroids-tag=<slug>  --controls=<pooled|concrete|theo>

Outputs (in --dir):
    stress_anchor_profile{suffix}{tag}.csv
    stress_anchor_profile_log{suffix}{tag}.json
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

OUT_CSV = os.path.join(
    ad._DATA_DIR, f"stress_anchor_profile{ad._OUT_SUFFIX}{ad._CTAG_OUT}.csv"
)
RUN_LOG = os.path.join(
    ad._DATA_DIR, f"stress_anchor_profile_log{ad._OUT_SUFFIX}{ad._CTAG_OUT}.json"
)


def _unit(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def _profile_drift(pa: np.ndarray, pb: np.ndarray) -> tuple[float, float]:
    """(1 - Pearson corr, L2 distance) between two anchor profiles."""
    pa_c, pb_c = pa - pa.mean(), pb - pb.mean()
    denom = np.linalg.norm(pa_c) * np.linalg.norm(pb_c)
    corr = float(pa_c @ pb_c / denom) if denom > 0 else 0.0
    return 1.0 - corr, float(np.linalg.norm(pa - pb))


def main():
    import pandas as pd
    from scipy.stats import spearmanr

    targets = ad._load_centroids(ad.TARGETS_PQ)
    controls = ad._load_pooled_controls()
    print(f"dir={ad._DATA_DIR} tag='{ad._CENTROIDS_TAG}' "
          f"anchors={controls['word'].nunique()}")

    rows, meta = [], []
    for src, dst in ad.TRANSITIONS:
        c_words, cX, cY = ad._pivot(controls, src, dst)
        if len(c_words) < MIN_CONTROLS:
            continue
        uX, uY = _unit(cX), _unit(cY)
        N = len(c_words)

        # control null: LOO profiles (drop own row from the anchor set)
        ctrl_drift = np.empty(N)
        for i in range(N):
            m = np.arange(N) != i
            pa = uX[i] @ uX[m].T
            pb = uY[i] @ uY[m].T
            ctrl_drift[i], _ = _profile_drift(pa, pb)
        q95 = float(np.percentile(ctrl_drift, ad.PERCENTILE))

        # M_iso reference on the same transition
        alpha, mu_X, mu_Y = ad._fit_iso(cX, cY)
        iso_null = ad._kfold_residuals_iso(cX, cY)
        iso_q95 = float(np.percentile(iso_null, ad.PERCENTILE))

        t_words, tX, tY = ad._pivot(targets, src, dst)
        utX, utY = _unit(tX), _unit(tY)
        n_sig = 0
        for i, w in enumerate(t_words):
            pa = utX[i] @ uX.T
            pb = utY[i] @ uY.T
            d_corr, d_l2 = _profile_drift(pa, pb)
            r_iso = float(np.linalg.norm(
                tY[i] - (mu_Y + alpha * (tX[i] - mu_X))))
            sig = d_corr > q95
            n_sig += sig
            rows.append({
                "word": w, "src": src, "dst": dst,
                "anchor_drift": d_corr, "anchor_drift_l2": d_l2,
                "ctrl_q95": q95, "sig_anchor": sig,
                "resid_M_iso": r_iso, "sig_M_iso": r_iso > iso_q95,
            })
        sub = [r for r in rows if r["src"] == src]
        rho = spearmanr([r["anchor_drift"] for r in sub],
                        [r["resid_M_iso"] for r in sub]).statistic
        top_a = {r["word"] for r in sorted(
            sub, key=lambda r: -r["anchor_drift"])[:20]}
        top_i = {r["word"] for r in sorted(
            sub, key=lambda r: -r["resid_M_iso"])[:20]}
        print(f"{src} -> {dst}: q95={q95:.4f} | anchor survivors {n_sig} "
              f"(M_iso {sum(r['sig_M_iso'] for r in sub)}) | "
              f"rank rho vs M_iso = {rho:.2f} | top-20 overlap "
              f"{len(top_a & top_i)}/20")
        meta.append({"src": src, "dst": dst, "n_anchors": N,
                     "q95_anchor": q95, "n_sig_anchor": n_sig,
                     "spearman_vs_miso": float(rho),
                     "top20_overlap_vs_miso": len(top_a & top_i)})

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)

    per = df.groupby("word").agg(anc=("sig_anchor", "any"),
                                 iso=("sig_M_iso", "any"),
                                 max_anchor=("anchor_drift", "max"),
                                 max_iso=("resid_M_iso", "max"))
    from scipy.stats import spearmanr as sp
    rho_all = sp(per.max_anchor, per.max_iso).statistic
    ta = set(per.nlargest(20, "max_anchor").index)
    ti = set(per.nlargest(20, "max_iso").index)
    both = sorted(per[per.anc & per.iso].index)
    print(f"\nPer-word rollup: rho={rho_all:.2f}, top-20 overlap "
          f"{len(ta & ti)}/20")
    print(f"  survivors anchor {int(per.anc.sum())} | M_iso "
          f"{int(per.iso.sum())} | both {len(both)}")
    print(f"  both: {', '.join(both)}")
    print(f"  anchor-only: {', '.join(sorted(per[per.anc & ~per.iso].index))}")
    print(f"  M_iso-only: {', '.join(sorted(per[~per.anc & per.iso].index))}")

    with open(RUN_LOG, "w") as f:
        json.dump({
            "timestamp": datetime.datetime.now().isoformat(),
            "controls_flag": ad._CONTROLS_FLAG,
            "data_dir": ad._DATA_DIR, "centroids_tag": ad._CENTROIDS_TAG,
            "transitions": meta,
            "rollup": {"spearman": float(rho_all),
                       "top20_overlap": len(ta & ti),
                       "n_sig_anchor": int(per.anc.sum()),
                       "n_sig_miso": int(per.iso.sum()),
                       "n_both": len(both)},
            "output_csv": OUT_CSV,
        }, f, indent=2, default=float)
    print(f"\nWrote {OUT_CSV}\nRun log -> {RUN_LOG}")


if __name__ == "__main__":
    main()
