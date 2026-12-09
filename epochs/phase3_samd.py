"""
epochs / Phase 3 variant — SAMD + t-stat Masked Timeline Trajectories
======================================================================
Same architecture as phase3_tstat_timeline.py but replaces the
many-to-one AMD metric with SAMD (Symmetric Average Minimum Distance),
computed exactly as in Goworek & Dubossarsky (LChange'26): equal-size
random downsample of the two usage sets, then GREEDY one-to-one matching
(smallest remaining distance, delete row+column). Pass
--matching=hungarian to reproduce our pre-realignment runs (rectangular
Hungarian assignment, no downsampling).

1. Dynamic baseline (earliest epoch with enough data).
2. Global t-stat mask from baseline vs. final epoch.
3. SAMD (one-to-one bipartite matching) per epoch vs. baseline.
4. Permutation test + bootstrap CI per (word, epoch) pair.
5. BH FDR correction across ALL (word, epoch) tests.

Reference: "Rethinking Metrics for Lexical Semantic Change Detection"
           (LChange'26)

Input  : <OUTPUT_DIR>/definitions_epochs.csv  (from Phase 2)
Output : <OUTPUT_DIR>/timeline_samd_epochs.csv
         <OUTPUT_DIR>/phase3_samd_run_log.json
"""

import os, sys, json, datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind
from sentence_transformers import SentenceTransformer

from samd_metrics import samd as _samd_metric

from config import (
    set_all_seeds,
    EPOCHS, EMBEDDER_MODEL, MASTER_SEED,
    TSTAT_RETENTION_RATE, TSTAT_MIN_DIMS, TSTAT_FDR_ALPHA,
    PERMUTATION_ITERS, BOOTSTRAP_ITERS, BOOTSTRAP_CI, FDR_ALPHA,
    MIN_SAMPLES_PER_EPOCH, EPOCHS_OUTPUT_DIR,
)

# ── paths (targets vs controls) ───────────────────────────
if "--controls-theo" in sys.argv:
    _SUFFIX = "_controls_theo"
elif "--controls" in sys.argv:
    _SUFFIX = "_controls"
else:
    _SUFFIX = ""
OUTPUT_DIR = EPOCHS_OUTPUT_DIR
INPUT_CSV  = os.path.join(OUTPUT_DIR, f"definitions_epochs{_SUFFIX}.csv")
OUTPUT_CSV = os.path.join(OUTPUT_DIR, f"timeline_samd_epochs{_SUFFIX}.csv")
RUN_LOG    = os.path.join(OUTPUT_DIR, f"phase3_samd_run_log{_SUFFIX}.json")

_MATCHING = "hungarian" if "--matching=hungarian" in sys.argv else "greedy"

EPOCH_NAMES = list(EPOCHS.keys())

# ── reproducibility ───────────────────────────────────────
set_all_seeds()


# ── helpers ───────────────────────────────────────────────
def _bh_fdr(pvals: np.ndarray, alpha: float) -> np.ndarray:
    """Benjamini-Hochberg FDR correction.  Returns adjusted p-values."""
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


def _select_sense_dims(vecs_A: np.ndarray, vecs_B: np.ndarray,
                       retention: float, min_dims: int,
                       fdr_alpha: float) -> np.ndarray:
    """Welch t-test per dim → BH FDR → top-K sense-aware dims."""
    t_stats, p_vals = ttest_ind(vecs_A, vecs_B, axis=0, equal_var=False)
    t_stats = np.nan_to_num(t_stats, nan=0.0)
    p_vals  = np.nan_to_num(p_vals, nan=1.0)

    adj_p = _bh_fdr(p_vals, fdr_alpha)
    sig_mask = adj_p < fdr_alpha

    D = vecs_A.shape[1]
    K = max(min_dims, int(D * retention))

    candidate_dims = np.where(sig_mask)[0]
    if len(candidate_dims) < min_dims:
        candidate_dims = np.arange(D)

    top_idx = np.argsort(np.abs(t_stats[candidate_dims]))[-K:]
    return candidate_dims[top_idx]


def _masked_samd(vecs_A: np.ndarray, vecs_B: np.ndarray,
                 dims: np.ndarray) -> tuple[float, int]:
    """
    SAMD on a subset of dimensions (paper-exact greedy matching with
    equal-size downsample by default; see samd_metrics.samd).
    Returns (samd_score, n_dropped_by_downsample).
    """
    a = vecs_A[:, dims]
    b = vecs_B[:, dims]
    score = _samd_metric(a, b, matching=_MATCHING, seed=MASTER_SEED)
    n_unmatched = abs(len(a) - len(b))
    return score, n_unmatched


def _permutation_pvalue(vecs_A: np.ndarray, vecs_B: np.ndarray,
                        dims: np.ndarray, observed: float,
                        n_perm: int) -> float:
    """Permutation test with a *fixed* mask (no re-selection)."""
    combined = np.vstack([vecs_A, vecs_B])
    n_a = len(vecs_A)
    rng = np.random.RandomState(MASTER_SEED)
    count_ge = 0
    for _ in range(n_perm):
        perm = rng.permutation(len(combined))
        null_samd, _ = _masked_samd(combined[perm[:n_a]],
                                    combined[perm[n_a:]], dims)
        if null_samd >= observed:
            count_ge += 1
    return (count_ge + 1) / (n_perm + 1)


def _bootstrap_ci(vecs_A: np.ndarray, vecs_B: np.ndarray,
                  dims: np.ndarray, n_boot: int,
                  ci: float) -> tuple[float, float]:
    rng = np.random.RandomState(MASTER_SEED)
    scores = []
    for _ in range(n_boot):
        ia = rng.choice(len(vecs_A), len(vecs_A), replace=True)
        ib = rng.choice(len(vecs_B), len(vecs_B), replace=True)
        s, _ = _masked_samd(vecs_A[ia], vecs_B[ib], dims)
        scores.append(s)
    lo = np.percentile(scores, (1 - ci) / 2 * 100)
    hi = np.percentile(scores, (1 + ci) / 2 * 100)
    return float(lo), float(hi)


# ── main ──────────────────────────────────────────────────
print("1. Loading definitions…")
if not os.path.exists(INPUT_CSV):
    print(f"❌  {INPUT_CSV} not found. Run phase2 first.")
    sys.exit(1)

df = pd.read_csv(INPUT_CSV)
df = df[~df["definition_clean"].astype(str).str.startswith("ERROR")]
df = df.dropna(subset=["definition_clean"])

print("2. Booting embedder…")
import torch
device = "cuda" if torch.cuda.is_available() else "cpu"
embedder = SentenceTransformer(EMBEDDER_MODEL, trust_remote_code=True,
                               device=device)

unique_words = sorted(df["word"].unique())
print(f"\n3. Computing SAMD timeline trajectories for {len(unique_words)} words…\n")

all_rows: list[dict] = []       # one row per (word, epoch) comparison
skipped: list[dict] = []

for wi, word in enumerate(unique_words, 1):
    sub = df[df["word"] == word]

    # ─ collect embeddings per epoch ─
    epoch_vecs: dict[str, np.ndarray] = {}
    for ep in EPOCH_NAMES:
        defs = sub[sub["epoch"] == ep]["definition_clean"].tolist()
        if len(defs) < MIN_SAMPLES_PER_EPOCH:
            continue
        epoch_vecs[ep] = embedder.encode(defs, show_progress_bar=False)

    # ─ find dynamic baseline (earliest epoch with data) ─
    baseline_ep = None
    for ep in EPOCH_NAMES:
        if ep in epoch_vecs:
            baseline_ep = ep
            break

    if baseline_ep is None or len(epoch_vecs) < 2:
        skipped.append({"word": word, "reason": "not enough epochs"})
        print(f"[{wi:>3}/{len(unique_words)}]  ⚠  {word:<20}  skipped")
        continue

    base_vecs = epoch_vecs[baseline_ep]

    # ─ find final epoch (for global mask) ─
    final_ep = None
    for ep in reversed(EPOCH_NAMES):
        if ep in epoch_vecs and ep != baseline_ep:
            final_ep = ep
            break

    if final_ep is None:
        skipped.append({"word": word, "reason": "only 1 epoch"})
        print(f"[{wi:>3}/{len(unique_words)}]  ⚠  {word:<20}  skipped (1 epoch)")
        continue

    # ─ GLOBAL mask: baseline vs final (maximum contrast) ─
    global_dims = _select_sense_dims(
        base_vecs, epoch_vecs[final_ep],
        TSTAT_RETENTION_RATE, TSTAT_MIN_DIMS, TSTAT_FDR_ALPHA
    )

    print(f"[{wi:>3}/{len(unique_words)}]  {word:<20}  "
          f"baseline={baseline_ep}  mask={len(global_dims)} dims")

    # ─ compute trajectory ─
    for ep in EPOCH_NAMES:
        if ep == baseline_ep:
            all_rows.append({
                "word": word,
                "epoch": ep,
                "baseline": baseline_ep,
                "samd": 0.0,
                "p_raw": 1.0,
                "ci_lo": 0.0,
                "ci_hi": 0.0,
                "dims_kept": len(global_dims),
                "n_base": len(base_vecs),
                "n_epoch": len(base_vecs),
                "n_unmatched": 0,
            })
            continue

        if ep not in epoch_vecs:
            all_rows.append({
                "word": word,
                "epoch": ep,
                "baseline": baseline_ep,
                "samd": None,
                "p_raw": None,
                "ci_lo": None,
                "ci_hi": None,
                "dims_kept": len(global_dims),
                "n_base": len(base_vecs),
                "n_epoch": 0,
                "n_unmatched": None,
            })
            continue

        target_vecs = epoch_vecs[ep]

        samd, n_unmatched = _masked_samd(base_vecs, target_vecs, global_dims)
        p_raw = _permutation_pvalue(base_vecs, target_vecs,
                                    global_dims, samd,
                                    PERMUTATION_ITERS)
        ci_lo, ci_hi = _bootstrap_ci(base_vecs, target_vecs,
                                     global_dims, BOOTSTRAP_ITERS,
                                     BOOTSTRAP_CI)

        all_rows.append({
            "word": word,
            "epoch": ep,
            "baseline": baseline_ep,
            "samd": round(samd, 4),
            "p_raw": round(p_raw, 4),
            "ci_lo": round(ci_lo, 4),
            "ci_hi": round(ci_hi, 4),
            "dims_kept": len(global_dims),
            "n_base": len(base_vecs),
            "n_epoch": len(target_vecs),
            "n_unmatched": n_unmatched,
        })

        print(f"       {ep}:  SAMD={samd:.4f}  p={p_raw:.4f}  "
              f"CI=[{ci_lo:.4f},{ci_hi:.4f}]  unmatched={n_unmatched}")


# ── BH FDR across ALL (word, epoch) tests ─────────────────
result_df = pd.DataFrame(all_rows)

# only correct non-baseline, non-missing rows
mask = result_df["p_raw"].notna() & (result_df["samd"] > 0)
if mask.sum() > 0:
    result_df.loc[mask, "p_adj"] = _bh_fdr(
        result_df.loc[mask, "p_raw"].values, FDR_ALPHA
    )
    result_df["significant"] = False
    result_df.loc[mask, "significant"] = result_df.loc[mask, "p_adj"] < FDR_ALPHA
else:
    result_df["p_adj"] = None
    result_df["significant"] = False

result_df.to_csv(OUTPUT_CSV, index=False)

# ── summary table (final epoch shift, sorted) ─────────────
final_epoch = EPOCH_NAMES[-1]
summary = result_df[result_df["epoch"] == final_epoch].dropna(subset=["samd"])
summary = summary.sort_values("samd", ascending=False)

n_sig = result_df["significant"].sum() if "significant" in result_df.columns else 0

print(f"\n{'='*78}")
print(f"TOP 20 — LARGEST SHIFT BY FINAL EPOCH ({final_epoch})")
print(f"{'='*78}")
cols = ["word", "baseline", "samd", "p_adj", "ci_lo", "ci_hi", "n_unmatched"]
cols_present = [c for c in cols if c in summary.columns]
print(summary.head(20)[cols_present].to_string(index=False))

print(f"\n{'='*78}")
print(f"BOTTOM 10 — MOST STABLE")
print(f"{'='*78}")
print(summary.tail(10).iloc[::-1][cols_present].to_string(index=False))

print(f"\n{n_sig} (word, epoch) tests pass BH FDR at α={FDR_ALPHA}")
print(f"{'='*78}")

# ── run log ───────────────────────────────────────────────
run_meta = {
    "timestamp": datetime.datetime.now().isoformat(),
    "variant": "SAMD + t-stat mask",
    "matching": _MATCHING,
    "samd_downsample_equal_n": _MATCHING == "greedy",
    "seed": MASTER_SEED,
    "embedder": EMBEDDER_MODEL,
    "epochs": {k: list(v) for k, v in EPOCHS.items()},
    "retention_rate": TSTAT_RETENTION_RATE,
    "fdr_alpha_dims": TSTAT_FDR_ALPHA,
    "fdr_alpha_global": FDR_ALPHA,
    "permutation_iters": PERMUTATION_ITERS,
    "bootstrap_iters": BOOTSTRAP_ITERS,
    "bootstrap_ci": BOOTSTRAP_CI,
    "words_processed": len(unique_words) - len(skipped),
    "words_skipped": skipped,
    "total_tests": int(mask.sum()) if mask is not None else 0,
    "significant_tests": int(n_sig),
}
with open(RUN_LOG, "w") as f:
    json.dump(run_meta, f, indent=2)

print(f"\nTimeline → {OUTPUT_CSV}")
print(f"Run log  → {RUN_LOG}")
