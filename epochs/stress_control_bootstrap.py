"""
epochs / Stress test 2: survivor stability under control resampling.
====================================================================

Question answered: "does the survivor set depend on the *specific* control
list, or is it robust to which anchors we happened to pick?"

Procedure, per rep r (default 200):
  * per transition, subsample a fraction (default 80%) of the controls
    WITHOUT replacement (with-replacement bootstrap would duplicate rows
    across CV folds and leak, deflating the null);
  * refit M_iso (alpha, b) and rebuild the 5-fold-CV q95 floor on the
    subsample only;
  * rescore every target; a target "survives rep r" if it clears the
    floor in >=1 transition (same any-transition rule as the main run).

Outputs, per target: survival frequency across reps. Per transition:
the alpha distribution (mean, sd, 2.5/97.5 percentiles).

Interpretation:
  * baseline survivors with freq ~1.0            -> robust to control choice
  * baseline survivors with freq ~0.5 or lower   -> fragile, control-dependent
  * non-survivors with high freq                 -> borderline words the q95
                                                    cut hides; worth knowing
  * tight alpha CI                               -> the fitted map itself does
                                                    not hinge on a few anchors

CLI (affine_drift conventions plus):
    --dir=<path>  --centroids-tag=<slug>  --controls=<pooled|concrete|theo>
    --reps=<int>   (default 200)
    --frac=<float> (default 0.8 subsample fraction)
    --seed=<int>   (default 0)

Outputs (in --dir):
    stress_control_bootstrap{suffix}{tag}.csv        (per-word survival freq)
    stress_control_bootstrap_log{suffix}{tag}.json
"""

import os
import sys
import json
import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np

import affine_drift as ad


def _argval(prefix: str, default):
    for a in sys.argv[1:]:
        if a.startswith(prefix):
            return a.split("=", 1)[1]
    return default


REPS = int(_argval("--reps=", 200))
FRAC = float(_argval("--frac=", 0.8))
SEED = int(_argval("--seed=", 0))
MIN_CONTROLS = 10

OUT_CSV = os.path.join(
    ad._DATA_DIR, f"stress_control_bootstrap{ad._OUT_SUFFIX}{ad._CTAG_OUT}.csv"
)
RUN_LOG = os.path.join(
    ad._DATA_DIR, f"stress_control_bootstrap_log{ad._OUT_SUFFIX}{ad._CTAG_OUT}.json"
)


def main():
    import pandas as pd

    targets = ad._load_centroids(ad.TARGETS_PQ)
    controls = ad._load_pooled_controls()
    print(f"targets: {targets['word'].nunique()} words | "
          f"controls: {controls['word'].nunique()} words | "
          f"reps={REPS} frac={FRAC} seed={SEED}")

    # pre-pivot everything once
    trans_data = []
    for src, dst in ad.TRANSITIONS:
        c_words, cX, cY = ad._pivot(controls, src, dst)
        t_words, tX, tY = ad._pivot(targets, src, dst)
        if len(c_words) < MIN_CONTROLS or not t_words:
            continue
        trans_data.append({"src": src, "dst": dst,
                           "c_words": c_words, "cX": cX, "cY": cY,
                           "t_words": t_words, "tX": tX, "tY": tY})
    if not trans_data:
        raise SystemExit("no usable transitions")

    all_words = sorted({w for td in trans_data for w in td["t_words"]})
    widx = {w: i for i, w in enumerate(all_words)}

    # baseline (full control set) for reference
    baseline_sig = np.zeros(len(all_words), dtype=bool)
    for td in trans_data:
        alpha, mu_X, mu_Y = ad._fit_iso(td["cX"], td["cY"])
        null = ad._kfold_residuals_iso(td["cX"], td["cY"])
        q95 = np.percentile(null, ad.PERCENTILE)
        resid = np.linalg.norm(
            td["tY"] - (mu_Y + alpha * (td["tX"] - mu_X)), axis=1)
        for w, r in zip(td["t_words"], resid):
            if r > q95:
                baseline_sig[widx[w]] = True

    survive = np.zeros((REPS, len(all_words)), dtype=bool)
    alphas = {f"{td['src']}->{td['dst']}": [] for td in trans_data}
    rng = np.random.default_rng(SEED)

    for r in range(REPS):
        for td in trans_data:
            n = len(td["c_words"])
            k = max(MIN_CONTROLS, int(round(FRAC * n)))
            sub = rng.choice(n, size=min(k, n), replace=False)
            cX, cY = td["cX"][sub], td["cY"][sub]

            alpha, mu_X, mu_Y = ad._fit_iso(cX, cY)
            null = ad._kfold_residuals_iso(cX, cY, seed=SEED + r)
            q95 = np.percentile(null, ad.PERCENTILE)
            alphas[f"{td['src']}->{td['dst']}"].append(float(alpha))

            resid = np.linalg.norm(
                td["tY"] - (mu_Y + alpha * (td["tX"] - mu_X)), axis=1)
            hit = resid > q95
            for w, h in zip(td["t_words"], hit):
                if h:
                    survive[r, widx[w]] = True
        if (r + 1) % 50 == 0:
            print(f"  rep {r + 1}/{REPS}")

    freq = survive.mean(axis=0)
    df = pd.DataFrame({
        "word": all_words,
        "baseline_sig_M_iso": baseline_sig,
        "survival_freq": freq,
    }).sort_values("survival_freq", ascending=False)
    df.to_csv(OUT_CSV, index=False)

    print("\nalpha stability per transition (subsampled controls):")
    alpha_stats = {}
    for key, vals in alphas.items():
        v = np.asarray(vals)
        alpha_stats[key] = {
            "mean": float(v.mean()), "sd": float(v.std()),
            "p2.5": float(np.percentile(v, 2.5)),
            "p97.5": float(np.percentile(v, 97.5)),
        }
        print(f"  {key}: alpha = {v.mean():.4f} +- {v.std():.4f} "
              f"[{np.percentile(v, 2.5):.4f}, {np.percentile(v, 97.5):.4f}]")

    print("\nBaseline survivors — survival frequency under control resampling:")
    base = df[df.baseline_sig_M_iso]
    for _, row in base.iterrows():
        tag = "robust" if row.survival_freq >= 0.9 else (
              "moderate" if row.survival_freq >= 0.5 else "FRAGILE")
        print(f"  {row.word}: {row.survival_freq:.2f}  ({tag})")

    borderline = df[(~df.baseline_sig_M_iso) & (df.survival_freq >= 0.5)]
    print(f"\nNon-survivors that clear the floor in >=50% of reps "
          f"({len(borderline)}):")
    for _, row in borderline.head(15).iterrows():
        print(f"  {row.word}: {row.survival_freq:.2f}")

    with open(RUN_LOG, "w") as f:
        json.dump({
            "timestamp": datetime.datetime.now().isoformat(),
            "controls_flag": ad._CONTROLS_FLAG,
            "data_dir": ad._DATA_DIR,
            "centroids_tag": ad._CENTROIDS_TAG,
            "reps": REPS, "frac": FRAC, "seed": SEED,
            "alpha_stats": alpha_stats,
            "n_baseline_survivors": int(baseline_sig.sum()),
            "output_csv": OUT_CSV,
        }, f, indent=2, default=float)
    print(f"\nWrote {OUT_CSV}\nRun log -> {RUN_LOG}")


if __name__ == "__main__":
    main()
