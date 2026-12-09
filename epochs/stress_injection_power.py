"""
epochs / Stress test 5: synthetic drift injection (power curve).
================================================================

Question answered: "the pipeline flags few words — could it even detect
real change?" (the natural follow-up to Track A's 2 survivors).

Positive controls by construction. Per transition and injection level p:

  1. Take a control word i (ground-truth stable), leave it out of fitting.
  2. Replace a fraction p of its DST-epoch definitions with definitions of
     a randomly chosen donor target word from the same epoch (simulating
     that fraction of usages acquiring another word's meaning).
  3. Recompute the dst centroid, score its residual under the M_iso map
     fitted on the other controls, compare against the q95 floor built
     from the other controls' LOO residuals (same construction as the
     placebo test — at p=0 this reduces to the placebo, so the curve's
     intercept should sit at ~5%).
  4. Detection rate over all controls x reps = power at effect size p.

Interpretation: the p at which detection reaches ~80% is the pipeline's
minimum detectable "sense infiltration" — the honest sensitivity claim to
put next to every null result.

CLI (affine_drift conventions plus, including --exclude=w1,w2,...):
    --dir=<path>  --centroids-tag=<slug>  --controls=<pooled|concrete|theo>
    --p-grid=<csv floats>  (default 0,0.1,0.2,0.3,0.4,0.5,0.75,1.0)
    --reps=<int>           (default 10 donor draws per control x level)
    --seed=<int>           (default 0)

Outputs (in --dir):
    stress_injection_power{suffix}{tag}.csv
    stress_injection_power_log{suffix}{tag}.json
"""

import os
import sys
import json
import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np

import affine_drift as ad
from stress_kfloor import _l2, _centroid, _load_cells, _control_cells, \
    DEF_TARGETS_PQ


def _argval(prefix: str, default):
    for a in sys.argv[1:]:
        if a.startswith(prefix):
            return a.split("=", 1)[1]
    return default


P_GRID = [float(x) for x in
          _argval("--p-grid=", "0,0.1,0.2,0.3,0.4,0.5,0.75,1.0").split(",")]
REPS = int(_argval("--reps=", 10))
SEED = int(_argval("--seed=", 0))
MIN_CONTROLS = 10
POWER_TARGET = 0.8

OUT_CSV = os.path.join(
    ad._DATA_DIR, f"stress_injection_power{ad._OUT_SUFFIX}{ad._CTAG_OUT}.csv"
)
RUN_LOG = os.path.join(
    ad._DATA_DIR, f"stress_injection_power_log{ad._OUT_SUFFIX}{ad._CTAG_OUT}.json"
)


def main():
    import pandas as pd

    print(f"dir={ad._DATA_DIR} tag='{ad._CENTROIDS_TAG}' "
          f"p_grid={P_GRID} reps={REPS}")
    ctrl_cells = _control_cells()
    if ad._EXCLUDE_CONTROLS:
        before = len({w for (w, _) in ctrl_cells})
        ctrl_cells = {k: v for k, v in ctrl_cells.items()
                      if k[0] not in ad._EXCLUDE_CONTROLS}
        print(f"--exclude: dropped {before - len({w for (w, _) in ctrl_cells})} "
              f"control words")
    tgt_cells = _load_cells(DEF_TARGETS_PQ)
    rng = np.random.default_rng(SEED)

    rows, meta = [], []
    for src, dst in ad.TRANSITIONS:
        c_words = sorted({w for (w, e) in ctrl_cells if e == src}
                         & {w for (w, e) in ctrl_cells if e == dst})
        if len(c_words) < MIN_CONTROLS:
            continue
        cX = np.stack([_centroid(ctrl_cells[(w, src)]) for w in c_words])
        cY = np.stack([_centroid(ctrl_cells[(w, dst)]) for w in c_words])
        donors = [w for (w, e) in tgt_cells if e == dst
                  and len(tgt_cells[(w, e)]) >= 3]
        if not donors:
            continue

        # LOO maps + LOO floor per held-out control (placebo construction)
        idx = np.arange(len(c_words))
        loo = []
        loo_resid = np.empty(len(c_words))
        for i in range(len(c_words)):
            m = idx != i
            alpha, mu_X, mu_Y = ad._fit_iso(cX[m], cY[m])
            loo.append((alpha, mu_X, mu_Y))
            loo_resid[i] = np.linalg.norm(
                cY[i] - (mu_Y + alpha * (cX[i] - mu_X)))
        floors = np.array([
            np.percentile(np.delete(loo_resid, i), ad.PERCENTILE)
            for i in range(len(c_words))
        ])

        print(f"\n{src} -> {dst}: {len(c_words)} controls, "
              f"{len(donors)} donor words")
        p80 = None
        for p in P_GRID:
            hits = trials = 0
            for i, w in enumerate(c_words):
                B = ctrl_cells[(w, dst)]
                n_inject = int(round(p * len(B)))
                alpha, mu_X, mu_Y = loo[i]
                for _ in range(REPS if p > 0 else 1):
                    if n_inject == 0:
                        Bmix = B
                    else:
                        donor = tgt_cells[(donors[rng.integers(len(donors))], dst)]
                        dsel = donor[rng.choice(
                            len(donor), n_inject, replace=len(donor) < n_inject)]
                        keep = B[rng.choice(len(B), len(B) - n_inject,
                                            replace=False)]
                        Bmix = np.concatenate([keep, dsel])
                    y = _centroid(Bmix)
                    resid = np.linalg.norm(
                        y - (mu_Y + alpha * (cX[i] - mu_X)))
                    trials += 1
                    hits += bool(resid > floors[i])
            rate = hits / trials
            if p80 is None and rate >= POWER_TARGET and p > 0:
                p80 = p
            print(f"   p={p:>4.2f}: detection {hits}/{trials} = {rate:.2f}")
            rows.append({"src": src, "dst": dst, "p_inject": p,
                         "n_trials": trials, "detect_rate": rate})
        print(f"   -> first grid level with power >= {POWER_TARGET}: {p80}")
        meta.append({"src": src, "dst": dst, "n_controls": len(c_words),
                     "p80": p80})

    pd.DataFrame(rows).to_csv(OUT_CSV, index=False)
    with open(RUN_LOG, "w") as f:
        json.dump({
            "timestamp": datetime.datetime.now().isoformat(),
            "controls_flag": ad._CONTROLS_FLAG,
            "excluded_controls": sorted(ad._EXCLUDE_CONTROLS),
            "data_dir": ad._DATA_DIR, "centroids_tag": ad._CENTROIDS_TAG,
            "p_grid": P_GRID, "reps": REPS, "seed": SEED,
            "power_target": POWER_TARGET,
            "transitions": meta,
            "output_csv": OUT_CSV,
        }, f, indent=2, default=float)
    print(f"\nWrote {OUT_CSV}\nRun log -> {RUN_LOG}")


if __name__ == "__main__":
    main()
