"""
co_shift / Step 3b — Per-transition co-shift (Option 4)
========================================================
Instead of collapsing the timeline to "first vs last epoch," we scan each
consecutive epoch pair  (e_i → e_{i+1})  and ask, *per word*:

    • NDS_t(w)      mean over neighbors n of 1 - cos(c_{n,e_i}, c_{n,e_{i+1}})
    • SVA_t(w)      mean over neighbors n of cos(Δv_w^t, Δv_n^t)
                    where  Δv_x^t = c_{x,e_{i+1}} - c_{x,e_i}
    • Δd_t(w)       mean cos drift of w relative to its neighborhood

Neighborhoods are pinned at  e_i  (the start of each transition), built
fresh per transition from the (n_words, D) centroid slice.

This pins down WHICH papal transition carried the systemic doctrinal
mutation.  Output is a long-form CSV suitable for heat-maps and ranking.

Outputs
  <CO_SHIFT_OUTPUT_DIR>/coshift_transitions.csv
  <CO_SHIFT_OUTPUT_DIR>/coshift_transitions_wide.csv  (word × transition, SVA)
"""

import os, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd

from config import EPOCHS_OUTPUT_DIR, EPOCHS, MASTER_SEED, FDR_ALPHA

CO_SHIFT_OUTPUT_DIR = os.path.join(EPOCHS_OUTPUT_DIR, "co_shift")
CENTROIDS_NPZ = os.path.join(CO_SHIFT_OUTPUT_DIR, "centroids.npz")

USE_CONTROL_NULL = "--control-null" in sys.argv
CENTROIDS_CTRL_NPZ = os.path.join(CO_SHIFT_OUTPUT_DIR, "centroids_controls.npz")
_SUFFIX = "_ctrlnull" if USE_CONTROL_NULL else ""
OUT_LONG      = os.path.join(CO_SHIFT_OUTPUT_DIR, f"coshift_transitions{_SUFFIX}.csv")
OUT_WIDE_SVA  = os.path.join(CO_SHIFT_OUTPUT_DIR, f"coshift_transitions_wide{_SUFFIX}.csv")

TOP_K    = 10
N_PERM   = 5_000


def _bh_fdr(pvals: np.ndarray) -> np.ndarray:
    n = len(pvals)
    if n == 0:
        return pvals
    order = np.argsort(pvals)
    ranked = np.empty_like(pvals)
    ranked[order] = np.arange(1, n + 1)
    adjusted = pvals * n / ranked
    adjusted = np.minimum.accumulate(
        adjusted[np.argsort(-ranked)]
    )[np.argsort(np.argsort(-ranked))]
    return np.clip(adjusted, 0.0, 1.0)


def _cos_matrix(M: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(M, axis=1)
    norms[norms == 0] = 1.0
    Mn = M / norms[:, None]
    return Mn @ Mn.T


def _cos_batch(q: np.ndarray, M: np.ndarray) -> np.ndarray:
    qn = np.linalg.norm(q)
    mn = np.linalg.norm(M, axis=1)
    denom = qn * mn
    denom[denom == 0] = 1.0
    return (M @ q) / denom


def main():
    if not os.path.exists(CENTROIDS_NPZ):
        print(f"❌  {CENTROIDS_NPZ} missing.")
        sys.exit(1)

    rng = np.random.default_rng(MASTER_SEED)

    data = np.load(CENTROIDS_NPZ, allow_pickle=False)
    centroids = data["centroids"]              # (N, E, D)
    words     = [str(w) for w in data["words"]]
    epochs    = [str(e) for e in data["epochs"]]
    n_words, n_epochs, D = centroids.shape

    print(f"Loaded {n_words} words × {n_epochs} epochs × {D} dims")
    print(f"Epochs: {epochs}")

    # Optional control-word null pool
    ctrl_centroids = None
    if USE_CONTROL_NULL:
        if not os.path.exists(CENTROIDS_CTRL_NPZ):
            print(f"❌  --control-null requested but {CENTROIDS_CTRL_NPZ} missing")
            sys.exit(1)
        cdata = np.load(CENTROIDS_CTRL_NPZ, allow_pickle=False)
        ctrl_centroids = cdata["centroids"]
        ctrl_epochs    = [str(e) for e in cdata["epochs"]]
        if ctrl_epochs != epochs:
            print(f"❌  control epochs {ctrl_epochs} ≠ target epochs {epochs}")
            sys.exit(1)
        print(f"NULL POOL: {ctrl_centroids.shape[0]} control words "
              f"(--control-null mode)")
    else:
        print("NULL POOL: target words (within-target shuffle)")

    rows = []
    for ti in range(n_epochs - 1):
        ep_a, ep_b = epochs[ti], epochs[ti + 1]
        C_a = centroids[:, ti]
        C_b = centroids[:, ti + 1]

        valid = ~(np.isnan(C_a).any(axis=1) | np.isnan(C_b).any(axis=1))
        if valid.sum() < TOP_K + 3:
            print(f"[{ep_a} → {ep_b}]  only {valid.sum()} valid words — skip")
            continue
        idx = np.where(valid)[0]
        Ca = C_a[idx]; Cb = C_b[idx]
        shift = Cb - Ca                               # (P, D)
        P = len(idx)

        # neighborhoods pinned at start of transition
        sim = _cos_matrix(Ca)
        np.fill_diagonal(sim, -np.inf)
        neigh_top = np.argsort(-sim, axis=1)[:, :TOP_K]   # indices into idx-space

        # precompute row-wise cosine helpers for nulls
        shift_norms = np.linalg.norm(shift, axis=1)
        shift_norms[shift_norms == 0] = 1.0
        shift_unit  = shift / shift_norms[:, None]

        # Build the null-pool unit shifts for this transition
        if ctrl_centroids is not None:
            cA = ctrl_centroids[:, ti]
            cB = ctrl_centroids[:, ti + 1]
            cvalid = ~(np.isnan(cA).any(axis=1) | np.isnan(cB).any(axis=1))
            null_shift = (cB[cvalid] - cA[cvalid])
            ns_norms = np.linalg.norm(null_shift, axis=1)
            ns_norms[ns_norms == 0] = 1.0
            null_shift_unit = null_shift / ns_norms[:, None]
        else:
            null_shift_unit = shift_unit  # within-target null

        for local_i, global_i in enumerate(idx):
            w = words[global_i]
            nb = neigh_top[local_i]                   # local indices
            k  = len(nb)

            # NDS: how much neighbors' centroids moved this transition
            deltas = 1.0 - np.sum(
                (Ca[nb] / (np.linalg.norm(Ca[nb], axis=1, keepdims=True) + 1e-9))
                * (Cb[nb] / (np.linalg.norm(Cb[nb], axis=1, keepdims=True) + 1e-9)),
                axis=1,
            )
            nds = float(deltas.mean())

            # SVA: cos(Δv_w, Δv_n) averaged over neighbors
            sva_vals = shift_unit[nb] @ shift_unit[local_i]
            sva = float(sva_vals.mean())

            # Δd: drift of w toward/away from neighborhood
            cos_a = sim[local_i, nb]                  # cosine at start (pre-zeroed diag not at nb)
            # recompute end-of-transition cosines
            qb = Cb[local_i]
            denom_b = (np.linalg.norm(qb)
                       * np.linalg.norm(Cb[nb], axis=1))
            denom_b[denom_b == 0] = 1.0
            cos_b = (Cb[nb] @ qb) / denom_b
            delta_d = float((cos_b - cos_a).mean())

            # permutation null for SVA: draw k random Δv̂'s from null pool
            if ctrl_centroids is not None:
                # control pool: independent words, all are valid as nulls
                if len(null_shift_unit) < k:
                    p_sva = np.nan
                else:
                    sample = rng.integers(0, len(null_shift_unit), size=(N_PERM, k))
                    null = (null_shift_unit[sample] @ shift_unit[local_i]).mean(axis=1)
                    p_sva = float((np.sum(null >= sva) + 1) / (N_PERM + 1))
            else:
                # within-target: exclude w and its neighbors
                pool = np.setdiff1d(np.arange(P), np.append(nb, local_i))
                if len(pool) < k:
                    p_sva = np.nan
                else:
                    sample = rng.choice(pool, size=(N_PERM, k), replace=True)
                    null = (shift_unit[sample] @ shift_unit[local_i]).mean(axis=1)
                    p_sva = float((np.sum(null >= sva) + 1) / (N_PERM + 1))

            rows.append({
                "word": w,
                "transition": f"{ep_a}__{ep_b}",
                "from_epoch": ep_a,
                "to_epoch":   ep_b,
                "k_neighbors": k,
                "nds": nds,
                "sva": sva,
                "delta_d": delta_d,
                "p_sva_raw": p_sva,
            })

        print(f"[{ep_a} → {ep_b}]  P={P}  mean NDS={np.mean([r['nds'] for r in rows if r['transition']==f'{ep_a}__{ep_b}']):.3f}  "
              f"mean SVA={np.mean([r['sva'] for r in rows if r['transition']==f'{ep_a}__{ep_b}']):.3f}")

    df = pd.DataFrame(rows)
    if df.empty:
        print("❌  no transitions produced.")
        sys.exit(1)

    # FDR per transition
    parts = []
    for tr, sub in df.groupby("transition"):
        sub = sub.copy()
        valid_p = sub["p_sva_raw"].notna()
        adj = np.full(len(sub), np.nan)
        adj[valid_p.values] = _bh_fdr(sub.loc[valid_p, "p_sva_raw"].values)
        sub["p_sva_adj"] = adj
        sub["sva_significant"] = sub["p_sva_adj"] < FDR_ALPHA
        parts.append(sub)
    df = pd.concat(parts, ignore_index=True)
    df.to_csv(OUT_LONG, index=False)

    # wide pivot (word × transition) for heatmap — SVA is the headline metric
    wide = df.pivot(index="word", columns="transition", values="sva").reset_index()
    wide.to_csv(OUT_WIDE_SVA, index=False)

    print(f"\n✓  long-form → {OUT_LONG}")
    print(f"✓  wide(SVA) → {OUT_WIDE_SVA}")
    print("\nPer-transition summary:")
    summary = (df.groupby("transition")
                 .agg(mean_nds=("nds", "mean"),
                      mean_sva=("sva", "mean"),
                      n_sig_sva=("sva_significant", "sum"),
                      n_total=("word", "count")))
    print(summary.to_string())


if __name__ == "__main__":
    main()
