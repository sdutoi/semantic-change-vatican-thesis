"""
epochs / Stress test 1: placebo (leave-one-out) test on the controls.
=====================================================================

Question answered: "the controls were chosen by assumption — are they
actually stable?"

Procedure, per transition:
  1. Hold out control word i; fit M_iso (alpha, b) on the remaining N-1.
  2. Score word i's residual under that map (exactly how targets are scored).
  3. Its floor is the q95 of the OTHER controls' held-out residuals
     (double-LOO), so word i never influences its own test.
  4. A control is *flagged* if it clears its own floor — by construction
     ~5% of controls should be flagged per transition if the control set
     is exchangeable and stable.

Interpretation:
  * flag rate ~= 5% and no repeat offenders  -> control set behaves as a
    valid null; the "arbitrary anchors" critique loses force.
  * specific words flagged across multiple transitions -> those controls
    are suspect; rerun affine_drift without them and check survivor set.

Reuses affine_drift's loaders/fitters and CLI conventions:
    --dir=<path>            data dir (default epochs/output)
    --centroids-tag=<slug>  e.g. def-nc, xl-lexeme-sent
    --controls=<pooled|concrete|theo>

Outputs (in --dir):
    stress_placebo_controls{suffix}{tag}.csv
    stress_placebo_controls_log{suffix}{tag}.json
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
    ad._DATA_DIR, f"stress_placebo_controls{ad._OUT_SUFFIX}{ad._CTAG_OUT}.csv"
)
RUN_LOG = os.path.join(
    ad._DATA_DIR, f"stress_placebo_controls_log{ad._OUT_SUFFIX}{ad._CTAG_OUT}.json"
)


def _loo_residuals_iso(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Residual norm of each control under the M_iso map fitted on the others."""
    N = len(X)
    out = np.empty(N)
    idx = np.arange(N)
    for i in range(N):
        m = idx != i
        alpha, mu_X, mu_Y = ad._fit_iso(X[m], Y[m])
        yhat = mu_Y + alpha * (X[i] - mu_X)
        out[i] = np.linalg.norm(Y[i] - yhat)
    return out


def main():
    import pandas as pd

    controls = ad._load_pooled_controls()
    print(f"controls: {controls['word'].nunique()} words "
          f"(flag={ad._CONTROLS_FLAG}, dir={ad._DATA_DIR}, tag='{ad._CENTROIDS_TAG}')")

    if ad._EPOCHS_FROM_DATA:
        ad.EPOCH_NAMES = sorted(controls["epoch"].dropna().unique())
        ad.TRANSITIONS = list(zip(ad.EPOCH_NAMES[:-1], ad.EPOCH_NAMES[1:]))
        print(f"--epochs-from-data: {len(ad.EPOCH_NAMES)} cells → "
              f"{len(ad.TRANSITIONS)} transitions: {ad.EPOCH_NAMES}")

    rows = []
    meta = []
    for src, dst in ad.TRANSITIONS:
        words, X, Y = ad._pivot(controls, src, dst)
        if len(words) < MIN_CONTROLS:
            print(f"{src} -> {dst}: only {len(words)} controls — skipped")
            continue

        resid = _loo_residuals_iso(X, Y)
        # raw-delta placebo for reference (M0 has no parameters)
        resid_m0 = np.linalg.norm(Y - X, axis=1)

        flags, floors = [], []
        flags_m0, floors_m0 = [], []
        for i in range(len(words)):
            others = np.delete(resid, i)
            floor = float(np.percentile(others, ad.PERCENTILE))
            floors.append(floor)
            flags.append(bool(resid[i] > floor))
            others0 = np.delete(resid_m0, i)
            floor0 = float(np.percentile(others0, ad.PERCENTILE))
            floors_m0.append(floor0)
            flags_m0.append(bool(resid_m0[i] > floor0))

        n_flag = int(np.sum(flags))
        rate = n_flag / len(words)
        print(f"{src} -> {dst}: {len(words)} controls | "
              f"M_iso flagged {n_flag} ({rate:.1%}, expect ~5%) | "
              f"M0 flagged {int(np.sum(flags_m0))}")
        if n_flag:
            flagged = [w for w, f in zip(words, flags) if f]
            print(f"    flagged: {', '.join(flagged)}")

        for i, w in enumerate(words):
            rows.append({
                "word": w, "src": src, "dst": dst,
                "resid_M_iso_loo": float(resid[i]),
                "floor_M_iso_loo": floors[i],
                "flagged_M_iso": flags[i],
                "resid_M0": float(resid_m0[i]),
                "floor_M0_loo": floors_m0[i],
                "flagged_M0": flags_m0[i],
            })
        meta.append({"src": src, "dst": dst, "n_controls": len(words),
                     "n_flagged_M_iso": n_flag, "flag_rate_M_iso": rate,
                     "n_flagged_M0": int(np.sum(flags_m0))})

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)

    if len(df):
        rep = (df.groupby("word")["flagged_M_iso"].sum()
                 .sort_values(ascending=False))
        offenders = rep[rep >= 2]
        print("\nRepeat offenders (flagged in >=2 transitions):")
        if len(offenders):
            for w, k in offenders.items():
                print(f"    {w}: {int(k)} transitions")
            print("  -> consider rerunning affine_drift with these excluded "
                  "and diffing the survivor set.")
        else:
            print("    none — no control is repeatedly unstable.")

        total_tests = len(df)
        total_flags = int(df["flagged_M_iso"].sum())
        print(f"\nOverall M_iso flag rate: {total_flags}/{total_tests} "
              f"= {total_flags/total_tests:.1%} (expected ~5%)")

    with open(RUN_LOG, "w") as f:
        json.dump({
            "timestamp": datetime.datetime.now().isoformat(),
            "controls_flag": ad._CONTROLS_FLAG,
            "data_dir": ad._DATA_DIR,
            "centroids_tag": ad._CENTROIDS_TAG,
            "percentile": ad.PERCENTILE,
            "transitions": meta,
            "output_csv": OUT_CSV,
        }, f, indent=2, default=float)
    print(f"\nWrote {OUT_CSV}\nRun log -> {RUN_LOG}")


if __name__ == "__main__":
    main()
