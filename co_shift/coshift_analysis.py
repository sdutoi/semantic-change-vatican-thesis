"""
co_shift / Step 3 — Co-shift statistical analysis  (v2)
========================================================
For each target word w with K neighbors (Era-1-pinned AND Era-final-pinned)
we compute THREE geometric signals plus one classification.

Signals
-------
NDS(w)  — Neighborhood Deformation Score
    mean over neighbors n of:  1 - cos(c_{n, first}, c_{n, last})
    How much the *neighbors themselves* moved over the full timeline.

Δd(w)   — Relative-move score
    mean over neighbors n of:
        cos(c_{w,last}, c_{n,last}) - cos(c_{w,first}, c_{n,first})
    >0  word drifted INTO its neighborhood (convergence)
    <0  word drifted OUT of its neighborhood (divergence)

SVA(w)  — Shift Vector Alignment   (NEW — "systemic mutation" detector)
    Δv_x = c_{x,last} - c_{x,first}
    SVA(w) = mean over neighbors n of:  cos(Δv_w, Δv_n)
    →1   entire neighborhood translated in the same direction (doctrinal drag)
    ≈0   chaotic / orthogonal dispersal
    <0   neighbors moved against the word

Statistical testing (replaces the saturated hypergeometric test)
----------------------------------------------------------------
1. Continuous neighbor-SAMD test
     observed = mean final-epoch SAMD over the word's K neighbors
     null     = 10 000 random draws of K words from the SAMD pool
     p_samd   = (#null >= observed + 1) / (n_null + 1)

2. Shift-Vector-Alignment null
     observed = SVA(w)
     null     = for each draw, pick K random words; compute mean cosine
                between Δv_w and their Δv's
     p_sva    = (#null >= observed + 1) / (n_null + 1)

Both are BH-FDR corrected per pinning.

Classification  (continuous, per pinning combined)
--------------------------------------------------
  systemic_mutation            — p_sva  significant (parallel drag)
  convergent_crystallization   — final-pinned p_samd significant AND Δd_final > 0
  divergent_fragmentation      — era1-pinned  p_samd significant AND Δd_era1  < 0
  chaotic_dispersal            — high NDS but low SVA (neighbors moved a lot,
                                 but not together)
  stable                       — none of the above

Outputs
  <CO_SHIFT_OUTPUT_DIR>/coshift_results.csv            (long form)
  <CO_SHIFT_OUTPUT_DIR>/coshift_results_classified.csv (wide + class)
"""

import os, sys, json

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd

from config import EPOCHS_OUTPUT_DIR, FDR_ALPHA, MASTER_SEED

CO_SHIFT_OUTPUT_DIR = os.path.join(EPOCHS_OUTPUT_DIR, "co_shift")
CENTROIDS_NPZ  = os.path.join(CO_SHIFT_OUTPUT_DIR, "centroids.npz")
NEIGH_ERA1     = os.path.join(CO_SHIFT_OUTPUT_DIR, "neighbors_era1.json")
NEIGH_FINAL    = os.path.join(CO_SHIFT_OUTPUT_DIR, "neighbors_final.json")
SAMD_CSV       = os.path.join(EPOCHS_OUTPUT_DIR, "timeline_samd_epochs.csv")

# Optional control-word null mode (--control-null on CLI):
# Draw permutation samples from the *control-word* population (independent
# words that should not have shifted theologically) instead of from within
# the curated target list. Cleaner null, less circular.
USE_CONTROL_NULL = "--control-null" in sys.argv
CENTROIDS_CTRL_NPZ = os.path.join(CO_SHIFT_OUTPUT_DIR, "centroids_controls.npz")
SAMD_CTRL_CSV      = os.path.join(EPOCHS_OUTPUT_DIR, "timeline_samd_epochs_controls.csv")

_SUFFIX = "_ctrlnull" if USE_CONTROL_NULL else ""
OUT_CSV        = os.path.join(CO_SHIFT_OUTPUT_DIR, f"coshift_results{_SUFFIX}.csv")
CLASSIFIED_CSV = os.path.join(CO_SHIFT_OUTPUT_DIR, f"coshift_results_classified{_SUFFIX}.csv")

N_PERM              = 10_000
SVA_HIGH_THRESHOLD  = 0.30    # mean parallelism above which we call neighborhood coherent
NDS_HIGH_THRESHOLD  = 0.15    # neighborhood moved a "noticeable" amount
DELTA_D_THRESHOLD   = 0.05    # non-trivial directional drift


# ── helpers ────────────────────────────────────────────────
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


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    na = np.linalg.norm(a); nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _cos_batch(query: np.ndarray, mat: np.ndarray) -> np.ndarray:
    """Cosine between one vector and each row of mat."""
    qn = np.linalg.norm(query)
    mn = np.linalg.norm(mat, axis=1)
    denom = (qn * mn)
    denom[denom == 0] = 1.0
    return (mat @ query) / denom


def _first_last_centroid(centroids: np.ndarray, idx: int):
    v = centroids[idx]
    valid = ~np.isnan(v).any(axis=1)
    if valid.sum() < 1:
        return None, None, None, None
    first = int(np.argmax(valid))
    last  = int(len(valid) - 1 - np.argmax(valid[::-1]))
    return v[first], v[last], first, last


# ── main ───────────────────────────────────────────────────
def main():
    for p in (CENTROIDS_NPZ, NEIGH_ERA1, NEIGH_FINAL, SAMD_CSV):
        if not os.path.exists(p):
            print(f"❌  missing: {p}")
            sys.exit(1)

    rng = np.random.default_rng(MASTER_SEED)

    data = np.load(CENTROIDS_NPZ, allow_pickle=False)
    centroids = data["centroids"]
    words     = [str(w) for w in data["words"]]
    w2i       = {w: i for i, w in enumerate(words)}
    n_words   = len(words)

    with open(NEIGH_ERA1) as f:
        neigh_era1 = json.load(f)
    with open(NEIGH_FINAL) as f:
        neigh_final = json.load(f)

    samd = pd.read_csv(SAMD_CSV)

    # ── per-word SAMD score = max SAMD across all non-baseline epochs ──
    samd_nonbase = samd[samd["epoch"] != samd["baseline"]].copy()
    samd_max = samd_nonbase.groupby("word")["samd"].max()
    samd_final = (
        samd_nonbase.sort_values(["word", "epoch"])
                    .groupby("word")["samd"].last()
    )
    # we use max (the peak disruption this word ever reached) as the score
    samd_score = samd_max    # ── per-word shift vector (Δv = last centroid - first centroid) ──
    D = centroids.shape[2]
    shift_vecs = np.full((n_words, D), np.nan, dtype=np.float32)
    first_vecs = np.full((n_words, D), np.nan, dtype=np.float32)
    last_vecs  = np.full((n_words, D), np.nan, dtype=np.float32)
    first_idx  = np.full(n_words, -1, dtype=np.int32)
    last_idx   = np.full(n_words, -1, dtype=np.int32)
    for i in range(n_words):
        f, l, fi, li = _first_last_centroid(centroids, i)
        if f is None or l is None or fi == li:
            continue
        first_vecs[i] = f; last_vecs[i] = l
        first_idx[i]  = fi; last_idx[i]  = li
        shift_vecs[i] = l - f
    has_shift = ~np.isnan(shift_vecs).any(axis=1)

    # ── null draw population ─────────────────────────────────
    # Default: draw from target words themselves (within-target permutation).
    # If --control-null: load the parallel control-word centroids + SAMD
    # table and draw exclusively from controls. This gives a clean
    # independent null and removes circularity.
    if USE_CONTROL_NULL:
        if not (os.path.exists(CENTROIDS_CTRL_NPZ) and os.path.exists(SAMD_CTRL_CSV)):
            print("❌  --control-null requested but missing:")
            print(f"     {CENTROIDS_CTRL_NPZ}")
            print(f"     {SAMD_CTRL_CSV}")
            print("   Run compute_centroids.py --controls and ensure phase3 controls exist.")
            sys.exit(1)
        ctrl_data = np.load(CENTROIDS_CTRL_NPZ, allow_pickle=False)
        ctrl_centroids = ctrl_data["centroids"]
        ctrl_words     = [str(w) for w in ctrl_data["words"]]
        ctrl_samd_df   = pd.read_csv(SAMD_CTRL_CSV)
        ctrl_samd_nb   = ctrl_samd_df[ctrl_samd_df["epoch"] != ctrl_samd_df["baseline"]]
        ctrl_samd_max  = ctrl_samd_nb.groupby("word")["samd"].max()

        # Build control Δv (same first/last logic)
        ctrl_n = len(ctrl_words)
        ctrl_first = np.full((ctrl_n, D), np.nan, dtype=np.float32)
        ctrl_last  = np.full((ctrl_n, D), np.nan, dtype=np.float32)
        ctrl_shift = np.full((ctrl_n, D), np.nan, dtype=np.float32)
        for i in range(ctrl_n):
            f, l, fi, li = _first_last_centroid(ctrl_centroids, i)
            if f is None or l is None or fi == li:
                continue
            ctrl_first[i] = f; ctrl_last[i] = l
            ctrl_shift[i] = l - f
        ctrl_has_shift = ~np.isnan(ctrl_shift).any(axis=1)
        ctrl_pop_mask  = ctrl_has_shift & np.array(
            [w in ctrl_samd_max.index for w in ctrl_words])
        ctrl_pop_idx   = np.where(ctrl_pop_mask)[0]
        null_words    = [ctrl_words[i] for i in ctrl_pop_idx]
        null_pool_samd = np.array([ctrl_samd_max[w] for w in null_words])
        null_pool_shifts = ctrl_shift[ctrl_pop_idx]    # (P_null, D)
        print(f"NULL POOL: {len(null_words)} control words "
              f"(--control-null mode)")
    else:
        # Default: targets-as-null (legacy)
        pop_mask  = has_shift & np.array([w in samd_score.index for w in words])
        target_pop_idx = np.where(pop_mask)[0]
        null_words    = [words[i] for i in target_pop_idx]
        null_pool_samd = np.array([samd_score[w] for w in null_words])
        null_pool_shifts = shift_vecs[target_pop_idx]
        print(f"NULL POOL: {len(null_words)} target words (within-target shuffle)")

    # population of words we *iterate over* (always targets)
    pop_mask = has_shift & np.array([w in samd_score.index for w in words])
    pop_idx  = np.where(pop_mask)[0]
    pop_words = [words[i] for i in pop_idx]
    pop_samd = np.array([samd_score[w] for w in pop_words])

    print(f"Population: {len(pop_idx)} words with both Δv and SAMD score")
    print(f"SAMD-score quartiles: "
          f"{np.percentile(pop_samd,[25,50,75,90]).round(3).tolist()}")
    print(f"Null-pool SAMD quartiles: "
          f"{np.percentile(null_pool_samd,[25,50,75,90]).round(3).tolist()}")

    # precompute shift-vector matrix aligned to pop_idx for fast nulls
    pop_shifts = shift_vecs[pop_idx]               # (P, D)
    pop_shifts_norm = np.linalg.norm(pop_shifts, axis=1)
    pop_shifts_norm[pop_shifts_norm == 0] = 1.0

    rows = []
    for w in sorted(set(pop_words)):
        wi = w2i[w]
        for label, neigh_dict in [("era1", neigh_era1), ("final", neigh_final)]:
            neigh = [n["word"] for n in neigh_dict.get(w, [])
                     if n["word"] in w2i and w2i[n["word"]] in set(pop_idx.tolist())]
            if len(neigh) < 3:
                continue

            neigh_i = np.array([w2i[n] for n in neigh])
            k = len(neigh_i)

            # ── NDS ──
            nds_vals = []
            for j in neigh_i:
                nds_vals.append(1.0 - _cos(first_vecs[j], last_vecs[j]))
            nds = float(np.mean(nds_vals))

            # ── Δd ──
            delta_vals = []
            for j in neigh_i:
                delta_vals.append(
                    _cos(last_vecs[wi], last_vecs[j])
                    - _cos(first_vecs[wi], first_vecs[j])
                )
            delta_d = float(np.mean(delta_vals))

            # ── SVA (parallel alignment of shift vectors) ──
            sva_vals = _cos_batch(shift_vecs[wi], shift_vecs[neigh_i])
            sva = float(np.mean(sva_vals))

            # ── mean neighbor SAMD ──
            neigh_samd = np.array([samd_score[n] for n in neigh])
            mean_nb_samd = float(neigh_samd.mean())

            # ── permutation null: neighbor-SAMD ──
            # draw k indices from null pool (excluding w if it's in the pool)
            keep = np.array([nw != w for nw in null_words])
            pool_samd = null_pool_samd[keep]
            null_samd = rng.choice(pool_samd, size=(N_PERM, k), replace=True).mean(axis=1)
            p_samd = float((np.sum(null_samd >= mean_nb_samd) + 1) / (N_PERM + 1))

            # ── permutation null: SVA ──
            pool_shifts = null_pool_shifts[keep]
            # cosine of Δv_w with every Δv in pool, then mean over k samples
            all_cos = _cos_batch(shift_vecs[wi], pool_shifts)
            sample_idx = rng.integers(0, len(all_cos), size=(N_PERM, k))
            null_sva = all_cos[sample_idx].mean(axis=1)
            p_sva = float((np.sum(null_sva >= sva) + 1) / (N_PERM + 1))

            rows.append({
                "word": w,
                "pinning": label,
                "self_samd": float(samd_score.get(w, np.nan)),
                "k_neighbors": k,
                "nds": nds,
                "delta_d": delta_d,
                "sva": sva,
                "mean_neighbor_samd": mean_nb_samd,
                "p_samd_raw": p_samd,
                "p_sva_raw":  p_sva,
            })

    df = pd.DataFrame(rows)
    if df.empty:
        print("❌  No rows produced.")
        sys.exit(1)

    # FDR per pinning, per test
    out = []
    for label, sub in df.groupby("pinning"):
        sub = sub.copy()
        sub["p_samd_adj"] = _bh_fdr(sub["p_samd_raw"].values)
        sub["p_sva_adj"]  = _bh_fdr(sub["p_sva_raw"].values)
        sub["samd_significant"] = sub["p_samd_adj"] < FDR_ALPHA
        sub["sva_significant"]  = sub["p_sva_adj"]  < FDR_ALPHA
        out.append(sub)
    df = pd.concat(out, ignore_index=True)
    df.to_csv(OUT_CSV, index=False)

    # pivot → wide
    piv_cols = ["nds", "delta_d", "sva", "mean_neighbor_samd",
                "p_samd_adj", "p_sva_adj",
                "samd_significant", "sva_significant"]
    wide = df.pivot(index="word", columns="pinning", values=piv_cols)
    wide.columns = [f"{a}_{b}" for a, b in wide.columns]
    wide = wide.reset_index()
    wide["self_samd"] = wide["word"].map(samd_score)

    def _classify(r):
        # systemic mutation: either pinning shows parallel drag
        if bool(r.get("sva_significant_era1", False)) or \
           bool(r.get("sva_significant_final", False)):
            if (r.get("sva_era1", 0) or 0) >= SVA_HIGH_THRESHOLD or \
               (r.get("sva_final", 0) or 0) >= SVA_HIGH_THRESHOLD:
                return "systemic_mutation"
        # convergent: neighbors shifted AND word drifted into them
        if bool(r.get("samd_significant_final", False)) and \
           (r.get("delta_d_final", 0) or 0) > DELTA_D_THRESHOLD:
            return "convergent_crystallization"
        # divergent: historical neighbors shifted AND word moved away
        if bool(r.get("samd_significant_era1", False)) and \
           (r.get("delta_d_era1", 0) or 0) < -DELTA_D_THRESHOLD:
            return "divergent_fragmentation"
        # chaotic: neighborhood moved a lot but not coherently
        nds_max = max(r.get("nds_era1", 0) or 0, r.get("nds_final", 0) or 0)
        sva_max = max(r.get("sva_era1", 0) or 0, r.get("sva_final", 0) or 0)
        if nds_max > NDS_HIGH_THRESHOLD and sva_max < 0.1:
            return "chaotic_dispersal"
        return "stable"

    wide["classification"] = wide.apply(_classify, axis=1)
    wide.to_csv(CLASSIFIED_CSV, index=False)

    print(f"\n✓  long-form   → {OUT_CSV}")
    print(f"✓  classified  → {CLASSIFIED_CSV}")
    print("\nClassification counts:")
    print(wide["classification"].value_counts())
    print("\nTop 10 by SVA (final-pinned):")
    top = (wide.dropna(subset=["sva_final"])
               .sort_values("sva_final", ascending=False)
               .head(10)[["word", "sva_final", "nds_final",
                          "delta_d_final", "p_sva_adj_final"]])
    print(top.to_string(index=False))


if __name__ == "__main__":
    main()
