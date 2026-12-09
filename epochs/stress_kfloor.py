"""
epochs / Stress test 3: K-stratified noise floors (cell-size fairness).
=======================================================================

Question answered: "the q95 floor is built from controls with full cells;
is it fair to a target whose cells hold only 9-10 definitions?"

A centroid is a sample mean over K definitions, so its noise scales as
1/K. A thin-cell target is noisier than every control that set the floor
and can clear q95 on sampling noise alone. This test rebuilds the floor
at matched K:

  floor(K), per transition, via leave-one-out over controls:
    * fit M_iso on the other N-1 controls at FULL cell size
      (that is the map targets actually face);
    * recompute the held-out control's src+dst centroids from K
      definitions subsampled without replacement (reps x);
    * its residual under the LOO map joins the null pool for that K.
  q95 of the pool = the floor a target with K-definition cells faces.

  Each target is then retested against floor(K_bin), where
  K_eff = min(n_defs_src, n_defs_dst) and K_bin is the largest grid
  value <= K_eff (conservative: smaller K -> higher floor).

Interpretation:
  * floor(K) rising as K drops = the effect is real; quantifies it.
  * survivor keeps sig at matched floor -> result hardens (e.g. Track A
    'proporzionale' at K_eff=9).
  * survivor loses sig -> it was plausibly a thin-cell artefact; better
    we find it than a reviewer.

CLI (affine_drift conventions plus):
    --dir=<path>  --centroids-tag=<slug>  --controls=<pooled|concrete|theo>
    --k-grid=<csv ints>  (default 5,10,15,25,35,50)
    --reps=<int>         (default 25 subsample reps per control cell)
    --seed=<int>         (default 0)

Outputs (in --dir):
    stress_kfloor{suffix}{tag}.csv          (per word x transition retest)
    stress_kfloor_floors{suffix}{tag}.csv   (floor(K) per transition)
    stress_kfloor_log{suffix}{tag}.json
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


K_GRID = sorted(int(x) for x in _argval("--k-grid=", "5,10,15,25,35,50").split(","))
REPS = int(_argval("--reps=", 25))
SEED = int(_argval("--seed=", 0))
MIN_CONTROLS = 10

_D = ad._DATA_DIR
_T = ad._CTAG_IN
DEF_TARGETS_PQ = os.path.join(_D, f"def_embeddings_epochs{_T}.parquet")
DEF_CTRL_PQ = os.path.join(_D, f"def_embeddings_epochs_controls{_T}.parquet")
DEF_CTRL_THEO_PQ = os.path.join(_D, f"def_embeddings_epochs_controls_theo{_T}.parquet")

OUT_CSV = os.path.join(_D, f"stress_kfloor{ad._OUT_SUFFIX}{ad._CTAG_OUT}.csv")
FLOORS_CSV = os.path.join(_D, f"stress_kfloor_floors{ad._OUT_SUFFIX}{ad._CTAG_OUT}.csv")
RUN_LOG = os.path.join(_D, f"stress_kfloor_log{ad._OUT_SUFFIX}{ad._CTAG_OUT}.json")


def _l2(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.where(n < 1e-12, 1.0, n)


def _centroid(mat: np.ndarray) -> np.ndarray:
    """Mean of L2-normed defs, re-L2-normalised — matches
    aggregate_def_embeddings_to_centroids.py exactly."""
    return _l2(mat.mean(axis=0)[None, :])[0]


def _load_cells(path: str) -> dict[tuple[str, str], np.ndarray]:
    """(word, epoch) -> (n_defs, D) matrix of L2-normed definition embeddings."""
    import pandas as pd
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    df = pd.read_parquet(path)
    cells = {}
    for (w, e), grp in df.groupby(["word", "epoch"]):
        cells[(w, e)] = _l2(np.stack(
            [np.asarray(v, dtype=np.float32) for v in grp["embedding"]]))
    return cells


def _control_cells() -> dict[tuple[str, str], np.ndarray]:
    if ad._CONTROLS_FLAG == "concrete":
        return _load_cells(DEF_CTRL_PQ)
    if ad._CONTROLS_FLAG == "theo":
        return _load_cells(DEF_CTRL_THEO_PQ)
    cells = _load_cells(DEF_CTRL_PQ)
    for k, v in _load_cells(DEF_CTRL_THEO_PQ).items():
        cells.setdefault(k, v)
    return cells


def main():
    import pandas as pd

    print(f"dir={_D} tag='{ad._CENTROIDS_TAG}' controls={ad._CONTROLS_FLAG} "
          f"K grid={K_GRID} reps={REPS}")
    ctrl_cells = _control_cells()
    if ad._EXCLUDE_CONTROLS:
        before = len({w for (w, _) in ctrl_cells})
        ctrl_cells = {k: v for k, v in ctrl_cells.items()
                      if k[0] not in ad._EXCLUDE_CONTROLS}
        print(f"--exclude: dropped {before - len({w for (w, _) in ctrl_cells})} "
              f"control words")
    tgt_cells = _load_cells(DEF_TARGETS_PQ)
    if ad._EPOCHS_FROM_DATA:
        names = sorted({e for (_, e) in ctrl_cells} | {e for (_, e) in tgt_cells})
        ad.EPOCH_NAMES = names
        ad.TRANSITIONS = list(zip(names[:-1], names[1:]))
        print(f"--epochs-from-data: {len(names)} cells → {len(ad.TRANSITIONS)} "
              f"transitions: {names}")
    rng = np.random.default_rng(SEED)

    floor_rows, rows, meta = [], [], []

    for src, dst in ad.TRANSITIONS:
        c_words = sorted({w for (w, e) in ctrl_cells if e == src}
                         & {w for (w, e) in ctrl_cells if e == dst})
        if len(c_words) < MIN_CONTROLS:
            continue
        cX = np.stack([_centroid(ctrl_cells[(w, src)]) for w in c_words])
        cY = np.stack([_centroid(ctrl_cells[(w, dst)]) for w in c_words])

        # full-cell LOO floor (K = "full") — same machinery, for apples-to-apples
        idx = np.arange(len(c_words))
        loo_maps = []
        full_resid = np.empty(len(c_words))
        for i in range(len(c_words)):
            m = idx != i
            alpha, mu_X, mu_Y = ad._fit_iso(cX[m], cY[m])
            loo_maps.append((alpha, mu_X, mu_Y))
            yhat = mu_Y + alpha * (cX[i] - mu_X)
            full_resid[i] = np.linalg.norm(cY[i] - yhat)
        floor_full = float(np.percentile(full_resid, ad.PERCENTILE))
        floors = {"full": floor_full}
        print(f"\n{src} -> {dst}: {len(c_words)} controls | "
              f"LOO floor(full)={floor_full:.4f}")

        for K in K_GRID:
            pool = []
            for i, w in enumerate(c_words):
                A, B = ctrl_cells[(w, src)], ctrl_cells[(w, dst)]
                if len(A) < K or len(B) < K:
                    continue  # cell too thin to subsample honestly
                alpha, mu_X, mu_Y = loo_maps[i]
                for _ in range(REPS):
                    x = _centroid(A[rng.choice(len(A), K, replace=False)])
                    y = _centroid(B[rng.choice(len(B), K, replace=False)])
                    pool.append(np.linalg.norm(y - (mu_Y + alpha * (x - mu_X))))
            if len(pool) < 50:
                print(f"   K={K}: only {len(pool)} null draws — skipped")
                continue
            floors[K] = float(np.percentile(pool, ad.PERCENTILE))
            print(f"   K={K:>3}: floor={floors[K]:.4f}  "
                  f"({len(pool)} draws, {len(pool)//REPS} controls usable)")
            floor_rows.append({"src": src, "dst": dst, "K": K,
                               "floor_q95": floors[K], "n_draws": len(pool)})
        floor_rows.append({"src": src, "dst": dst, "K": "full",
                           "floor_q95": floor_full, "n_draws": len(c_words)})

        # ── retest targets at matched K ──
        alpha_f, mu_Xf, mu_Yf = ad._fit_iso(cX, cY)  # the main-run map
        t_words = sorted({w for (w, e) in tgt_cells if e == src}
                         & {w for (w, e) in tgt_cells if e == dst})
        usable_ks = sorted(k for k in floors if k != "full")

        def floor_at(k_eff: int) -> float:
            """Interpolate floor(K) linearly in 1/K (noise var ~ 1/K).
            Clipped to the grid ends (below-min clip is anti-conservative;
            flagged in the output via k_eff < min grid K)."""
            if k_eff <= usable_ks[0]:
                return floors[usable_ks[0]]
            if k_eff >= usable_ks[-1]:
                return floors[usable_ks[-1]]
            return float(np.interp(
                1.0 / k_eff,
                [1.0 / k for k in reversed(usable_ks)],
                [floors[k] for k in reversed(usable_ks)],
            ))

        n_retested = n_lost = 0
        for w in t_words:
            A, B = tgt_cells[(w, src)], tgt_cells[(w, dst)]
            x, y = _centroid(A), _centroid(B)
            resid = float(np.linalg.norm(y - (mu_Yf + alpha_f * (x - mu_Xf))))
            k_eff = min(len(A), len(B))
            k_bin = max([k for k in usable_ks if k <= k_eff], default=usable_ks[0])
            floor_interp = floor_at(k_eff)
            floor_bin = floors[k_bin]
            sig_full = resid > floor_full
            sig_interp = resid > floor_interp
            if sig_full:
                n_retested += 1
                if not sig_interp:
                    n_lost += 1
            rows.append({
                "word": w, "src": src, "dst": dst,
                "resid_M_iso": resid, "k_eff": k_eff, "k_bin": k_bin,
                "floor_full": floor_full,
                "floor_matched": floor_interp,
                "floor_bin_conservative": floor_bin,
                "sig_full_floor": sig_full,
                "sig_matched_floor": sig_interp,
                "sig_bin_floor": resid > floor_bin,
            })
        print(f"   targets: {len(t_words)} | sig at full floor: {n_retested} | "
              f"lost at matched floor: {n_lost}")
        meta.append({"src": src, "dst": dst, "n_controls": len(c_words),
                     "floors": {str(k): v for k, v in floors.items()},
                     "n_sig_full": n_retested, "n_lost_matched": n_lost})

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)
    pd.DataFrame(floor_rows).to_csv(FLOORS_CSV, index=False)

    if len(df):
        surv = df[df.sig_full_floor].sort_values("resid_M_iso", ascending=False)
        print("\nSurvivors (full floor) retested at matched-K floor:")
        for _, r in surv.iterrows():
            verdict = "KEEPS sig" if r.sig_matched_floor else "LOSES sig"
            print(f"  {r.word} [{r.src}->{r.dst}] resid={r.resid_M_iso:.4f} "
                  f"K_eff={int(r.k_eff)} floor {r.floor_full:.4f} -> "
                  f"{r.floor_matched:.4f}  {verdict}")

    with open(RUN_LOG, "w") as f:
        json.dump({
            "timestamp": datetime.datetime.now().isoformat(),
            "controls_flag": ad._CONTROLS_FLAG,
            "data_dir": _D, "centroids_tag": ad._CENTROIDS_TAG,
            "k_grid": K_GRID, "reps": REPS, "seed": SEED,
            "transitions": meta,
            "output_csv": OUT_CSV, "floors_csv": FLOORS_CSV,
        }, f, indent=2, default=float)
    print(f"\nWrote {OUT_CSV}\nWrote {FLOORS_CSV}\nRun log -> {RUN_LOG}")


if __name__ == "__main__":
    main()
