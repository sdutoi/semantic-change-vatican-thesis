"""
epochs / Phase 3 variant — AMD + PCA (k=10) Timeline
=====================================================
Same structure as phase3_tstat_timeline.py but replaces the
Mitsuzawa t-stat mask with PCA to k=10 components.
PCA is fit per word on pooled embeddings across all epochs.

Input  : <OUTPUT_DIR>/definitions_epochs.csv  (from Phase 2)
Output : <OUTPUT_DIR>/timeline_amd_pca.csv
         <OUTPUT_DIR>/phase3_amd_pca_log.json
"""

import os, sys, json, datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
from sentence_transformers import SentenceTransformer

from config import (
    set_all_seeds,
    EPOCHS, EMBEDDER_MODEL, MASTER_SEED,
    PERMUTATION_ITERS, BOOTSTRAP_ITERS, BOOTSTRAP_CI, FDR_ALPHA,
    MIN_SAMPLES_PER_EPOCH, EPOCHS_OUTPUT_DIR,
)

PCA_K = 10

# ── paths ─────────────────────────────────────────────────
OUTPUT_DIR = EPOCHS_OUTPUT_DIR
INPUT_CSV  = os.path.join(OUTPUT_DIR, "definitions_epochs.csv")
OUTPUT_CSV = os.path.join(OUTPUT_DIR, "timeline_amd_pca.csv")
RUN_LOG    = os.path.join(OUTPUT_DIR, "phase3_amd_pca_log.json")

EPOCH_NAMES = list(EPOCHS.keys())

set_all_seeds()


# ── helpers ───────────────────────────────────────────────
def _bh_fdr(pvals: np.ndarray, alpha: float) -> np.ndarray:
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


def _amd(vecs_A: np.ndarray, vecs_B: np.ndarray) -> float:
    dm = cdist(vecs_A, vecs_B, metric="cosine")
    return float((np.mean(np.min(dm, axis=1)) +
                  np.mean(np.min(dm, axis=0))) / 2.0)


def _permutation_pvalue(vecs_A: np.ndarray, vecs_B: np.ndarray,
                        observed: float, n_perm: int) -> float:
    combined = np.vstack([vecs_A, vecs_B])
    n_a = len(vecs_A)
    rng = np.random.RandomState(MASTER_SEED)
    count_ge = 0
    for _ in range(n_perm):
        perm = rng.permutation(len(combined))
        null = _amd(combined[perm[:n_a]], combined[perm[n_a:]])
        if null >= observed:
            count_ge += 1
    return (count_ge + 1) / (n_perm + 1)


def _bootstrap_ci(vecs_A: np.ndarray, vecs_B: np.ndarray,
                  n_boot: int, ci: float) -> tuple[float, float]:
    rng = np.random.RandomState(MASTER_SEED)
    scores = []
    for _ in range(n_boot):
        ia = rng.choice(len(vecs_A), len(vecs_A), replace=True)
        ib = rng.choice(len(vecs_B), len(vecs_B), replace=True)
        scores.append(_amd(vecs_A[ia], vecs_B[ib]))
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
print(f"\n3. AMD + PCA(k={PCA_K}) trajectories for {len(unique_words)} words…\n")

all_rows: list[dict] = []
skipped: list[dict] = []

for wi, word in enumerate(unique_words, 1):
    sub = df[df["word"] == word]

    # ─ embed all definitions for this word ─
    epoch_raw: dict[str, np.ndarray] = {}
    for ep in EPOCH_NAMES:
        defs = sub[sub["epoch"] == ep]["definition_clean"].tolist()
        if len(defs) < MIN_SAMPLES_PER_EPOCH:
            continue
        epoch_raw[ep] = embedder.encode(defs, show_progress_bar=False)

    # ─ dynamic baseline ─
    baseline_ep = None
    for ep in EPOCH_NAMES:
        if ep in epoch_raw:
            baseline_ep = ep
            break

    if baseline_ep is None or len(epoch_raw) < 2:
        skipped.append({"word": word, "reason": "not enough epochs"})
        print(f"[{wi:>3}/{len(unique_words)}]  ⚠  {word:<20}  skipped")
        continue

    # ─ fit PCA on pooled embeddings ─
    pooled = np.vstack(list(epoch_raw.values()))
    k = min(PCA_K, pooled.shape[0], pooled.shape[1])
    pca = PCA(n_components=k, random_state=MASTER_SEED)
    pca.fit(pooled)

    # project each epoch
    epoch_vecs = {ep: pca.transform(v) for ep, v in epoch_raw.items()}
    base_vecs = epoch_vecs[baseline_ep]

    print(f"[{wi:>3}/{len(unique_words)}]  {word:<20}  "
          f"baseline={baseline_ep}  PCA k={k}")

    # ─ trajectory ─
    for ep in EPOCH_NAMES:
        if ep == baseline_ep:
            all_rows.append({
                "word": word, "epoch": ep, "baseline": baseline_ep,
                "amd": 0.0, "p_raw": 1.0,
                "ci_lo": 0.0, "ci_hi": 0.0,
                "pca_k": k, "n_base": len(base_vecs),
                "n_epoch": len(base_vecs),
            })
            continue

        if ep not in epoch_vecs:
            all_rows.append({
                "word": word, "epoch": ep, "baseline": baseline_ep,
                "amd": None, "p_raw": None,
                "ci_lo": None, "ci_hi": None,
                "pca_k": k, "n_base": len(base_vecs), "n_epoch": 0,
            })
            continue

        target_vecs = epoch_vecs[ep]
        amd = _amd(base_vecs, target_vecs)
        p_raw = _permutation_pvalue(base_vecs, target_vecs, amd,
                                    PERMUTATION_ITERS)
        ci_lo, ci_hi = _bootstrap_ci(base_vecs, target_vecs,
                                     BOOTSTRAP_ITERS, BOOTSTRAP_CI)

        all_rows.append({
            "word": word, "epoch": ep, "baseline": baseline_ep,
            "amd": round(amd, 4), "p_raw": round(p_raw, 4),
            "ci_lo": round(ci_lo, 4), "ci_hi": round(ci_hi, 4),
            "pca_k": k, "n_base": len(base_vecs),
            "n_epoch": len(target_vecs),
        })

        print(f"       {ep}:  AMD={amd:.4f}  p={p_raw:.4f}  "
              f"CI=[{ci_lo:.4f},{ci_hi:.4f}]")

# ── BH FDR ────────────────────────────────────────────────
result_df = pd.DataFrame(all_rows)
mask = result_df["p_raw"].notna() & (result_df["amd"] > 0)
if mask.sum() > 0:
    result_df.loc[mask, "p_adj"] = _bh_fdr(
        result_df.loc[mask, "p_raw"].values, FDR_ALPHA)
    result_df["significant"] = False
    result_df.loc[mask, "significant"] = result_df.loc[mask, "p_adj"] < FDR_ALPHA
else:
    result_df["p_adj"] = None
    result_df["significant"] = False

result_df.to_csv(OUTPUT_CSV, index=False)

n_sig = int(result_df["significant"].sum())
n_tests = int(mask.sum())
print(f"\n{n_sig}/{n_tests} (word, epoch) tests pass BH FDR at α={FDR_ALPHA}")

# ── run log ───────────────────────────────────────────────
run_meta = {
    "timestamp": datetime.datetime.now().isoformat(),
    "variant": "AMD + PCA",
    "pca_k": PCA_K,
    "seed": MASTER_SEED,
    "embedder": EMBEDDER_MODEL,
    "permutation_iters": PERMUTATION_ITERS,
    "bootstrap_iters": BOOTSTRAP_ITERS,
    "fdr_alpha": FDR_ALPHA,
    "words_processed": len(unique_words) - len(skipped),
    "words_skipped": skipped,
    "total_tests": n_tests,
    "significant_tests": n_sig,
}
with open(RUN_LOG, "w") as f:
    json.dump(run_meta, f, indent=2)

print(f"\nTimeline → {OUTPUT_CSV}")
print(f"Run log  → {RUN_LOG}")
