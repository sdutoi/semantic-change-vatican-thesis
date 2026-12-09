"""
epochs / Stress test 4: permutation null (per-word, control-free).
==================================================================

Question answered: "what if we don't assume the control-based null at all —
is each word's cross-epoch movement larger than chance splits of its own
definitions?"

Null hypothesis, per word and transition: the word's definitions are
exchangeable across the two epochs (epoch labels don't matter). Procedure:

  1. Observed statistic: centroid displacement between the two epoch cells,
     both raw (M0) and after the M_iso map fitted on the real controls
     (the map is a fixed point-estimate; test 2 showed alpha is anchor-
     independent to +-0.01, so treating it as fixed is safe).
  2. Pool the word's src+dst definitions, randomly re-split into pseudo-
     cells of the SAME sizes (n_src, n_dst), recompute centroids (mean of
     L2-normed defs, re-L2-normed — the pipeline aggregation), recompute
     the statistic. Repeat P times.
  3. p-value = (1 + #{perm >= observed}) / (P + 1).

Because each word is tested against its own definitions, this null
automatically carries the word's own cell sizes AND its own definition
variance — it is immune to both the "controls out of thin air" critique
and the thin-cell (K-fairness) critique. The trade-off: a corpus-wide
register shift also makes epoch labels matter, so the M0 permutation test
is anti-conservative for corpus-drift reasons; the M_iso-corrected variant
is the primary readout.

Benjamini-Hochberg FDR across all (word, transition) tests is reported
alongside raw p-values.

CLI (affine_drift conventions plus):
    --dir=<path>  --centroids-tag=<slug>  --controls=<pooled|concrete|theo>
    --perms=<int>  (default 1000)
    --seed=<int>   (default 0)

Outputs (in --dir):
    stress_permutation_null{suffix}{tag}.csv
    stress_permutation_null_log{suffix}{tag}.json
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


PERMS = int(_argval("--perms=", 1000))
SEED = int(_argval("--seed=", 0))
# --words=a,b,c restricts to those words (high-perm refinement of top
# candidates); output files get a _sub suffix so the full run is kept.
WORDS = _argval("--words=", "")
WORD_FILTER = {w.strip() for w in WORDS.split(",") if w.strip()} or None
MIN_CONTROLS = 10
ALPHA_LEVEL = 0.05

_SUB = "_sub" if WORD_FILTER else ""
OUT_CSV = os.path.join(
    ad._DATA_DIR,
    f"stress_permutation_null{_SUB}{ad._OUT_SUFFIX}{ad._CTAG_OUT}.csv"
)
RUN_LOG = os.path.join(
    ad._DATA_DIR,
    f"stress_permutation_null{_SUB}_log{ad._OUT_SUFFIX}{ad._CTAG_OUT}.json"
)


def _perm_stats(A: np.ndarray, B: np.ndarray, rng, map_params) -> np.ndarray:
    """(PERMS, 2) permuted statistics: [:,0]=M0 norm, [:,1]=M_iso norm."""
    alpha, mu_X, mu_Y = map_params
    pool = np.concatenate([A, B])
    n, n_src = len(pool), len(A)
    # (PERMS, n) random permutations via argsort of uniform noise
    order = np.argsort(rng.random((PERMS, n)), axis=1)
    idx_a, idx_b = order[:, :n_src], order[:, n_src:]
    ca = _l2(pool[idx_a].mean(axis=1))          # (PERMS, D), renormed
    cb = _l2(pool[idx_b].mean(axis=1))
    m0 = np.linalg.norm(cb - ca, axis=1)
    miso = np.linalg.norm(cb - (mu_Y + alpha * (ca - mu_X)), axis=1)
    return np.stack([m0, miso], axis=1)


def _bh_fdr(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted q-values."""
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / (np.arange(n) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    q = np.empty(n)
    q[order] = np.clip(ranked, 0, 1)
    return q


def main():
    import pandas as pd

    print(f"dir={ad._DATA_DIR} tag='{ad._CENTROIDS_TAG}' perms={PERMS}")
    ctrl_cells = _control_cells()
    if ad._EXCLUDE_CONTROLS:
        before = len({w for (w, _) in ctrl_cells})
        ctrl_cells = {k: v for k, v in ctrl_cells.items()
                      if k[0] not in ad._EXCLUDE_CONTROLS}
        print(f"--exclude: dropped {before - len({w for (w, _) in ctrl_cells})} "
              f"control words")
    tgt_cells = _load_cells(DEF_TARGETS_PQ)
    rng = np.random.default_rng(SEED)

    rows = []
    meta = []
    for src, dst in ad.TRANSITIONS:
        c_words = sorted({w for (w, e) in ctrl_cells if e == src}
                         & {w for (w, e) in ctrl_cells if e == dst})
        if len(c_words) < MIN_CONTROLS:
            continue
        cX = np.stack([_centroid(ctrl_cells[(w, src)]) for w in c_words])
        cY = np.stack([_centroid(ctrl_cells[(w, dst)]) for w in c_words])
        map_params = ad._fit_iso(cX, cY)

        # q95 floor for side-by-side comparison with the main run's test
        floor = float(np.percentile(ad._kfold_residuals_iso(cX, cY),
                                    ad.PERCENTILE))

        t_words = sorted({w for (w, e) in tgt_cells if e == src}
                         & {w for (w, e) in tgt_cells if e == dst})
        if WORD_FILTER:
            t_words = [w for w in t_words if w in WORD_FILTER]
        n_sig = 0
        for w in t_words:
            A, B = tgt_cells[(w, src)], tgt_cells[(w, dst)]
            ca, cb = _centroid(A), _centroid(B)
            alpha, mu_X, mu_Y = map_params
            obs_m0 = float(np.linalg.norm(cb - ca))
            obs_miso = float(np.linalg.norm(
                cb - (mu_Y + alpha * (ca - mu_X))))
            perm = _perm_stats(A, B, rng, map_params)
            p_m0 = float((1 + np.sum(perm[:, 0] >= obs_m0)) / (PERMS + 1))
            p_miso = float((1 + np.sum(perm[:, 1] >= obs_miso)) / (PERMS + 1))
            if p_miso < ALPHA_LEVEL:
                n_sig += 1
            rows.append({
                "word": w, "src": src, "dst": dst,
                "n_src": len(A), "n_dst": len(B),
                "obs_M0": obs_m0, "obs_M_iso": obs_miso,
                "p_perm_M0": p_m0, "p_perm_M_iso": p_miso,
                "sig_q95_floor": obs_miso > floor,
            })
        print(f"{src} -> {dst}: {len(t_words)} targets | "
              f"perm p<{ALPHA_LEVEL} (M_iso): {n_sig} | "
              f"q95-floor sig: {sum(r['sig_q95_floor'] for r in rows if r['src']==src)}")
        meta.append({"src": src, "dst": dst, "n_targets": len(t_words),
                     "n_perm_sig_miso": n_sig, "q95_floor": floor})

    df = pd.DataFrame(rows)
    df["q_bh_M_iso"] = _bh_fdr(df["p_perm_M_iso"].to_numpy())
    df["q_bh_M0"] = _bh_fdr(df["p_perm_M0"].to_numpy())
    df = df.sort_values("p_perm_M_iso")
    df.to_csv(OUT_CSV, index=False)

    per_word = df.groupby("word").agg(
        min_p=("p_perm_M_iso", "min"),
        min_q=("q_bh_M_iso", "min"),
        any_floor=("sig_q95_floor", "any"),
    )
    perm_surv = set(per_word[per_word.min_q < ALPHA_LEVEL].index)
    floor_surv = set(per_word[per_word.any_floor].index)
    print(f"\nPer-word rollup (any transition):")
    print(f"  permutation survivors (BH q<{ALPHA_LEVEL}): {len(perm_surv)}")
    print(f"  q95-floor survivors:                  {len(floor_surv)}")
    both = sorted(perm_surv & floor_surv)
    only_perm = sorted(perm_surv - floor_surv)
    only_floor = sorted(floor_surv - perm_surv)
    print(f"  BOTH ({len(both)}): {', '.join(both)}")
    print(f"  perm-only ({len(only_perm)}): {', '.join(only_perm)}")
    print(f"  floor-only ({len(only_floor)}): {', '.join(only_floor)}")

    with open(RUN_LOG, "w") as f:
        json.dump({
            "timestamp": datetime.datetime.now().isoformat(),
            "controls_flag": ad._CONTROLS_FLAG,
            "excluded_controls": sorted(ad._EXCLUDE_CONTROLS),
            "data_dir": ad._DATA_DIR, "centroids_tag": ad._CENTROIDS_TAG,
            "perms": PERMS, "seed": SEED, "alpha_level": ALPHA_LEVEL,
            "transitions": meta,
            "n_both": len(both), "both": both,
            "n_perm_only": len(only_perm), "perm_only": only_perm,
            "n_floor_only": len(only_floor), "floor_only": only_floor,
            "output_csv": OUT_CSV,
        }, f, indent=2, default=float)
    print(f"\nWrote {OUT_CSV}\nRun log -> {RUN_LOG}")


if __name__ == "__main__":
    main()
