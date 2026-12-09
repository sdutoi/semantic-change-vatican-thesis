"""
co_shift / Step 1 — Compute per-word per-epoch centroids
=========================================================
Reads definitions_epochs.csv, embeds each definition once, and computes
a (n_words, n_epochs, D) centroid tensor plus a per-word t-stat mask
(baseline epoch vs final epoch).

Outputs
  <CO_SHIFT_OUTPUT_DIR>/centroids.npz    — centroids, word_index, epoch_index
  <CO_SHIFT_OUTPUT_DIR>/masks.npz        — per-word t-stat dim masks (variable length)
  <CO_SHIFT_OUTPUT_DIR>/centroids_meta.json

Runtime: dominated by embedder. Prefer GPU (cluster).
"""

import os, sys, json

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind
from sentence_transformers import SentenceTransformer

from config import (
    set_all_seeds, EPOCHS, EMBEDDER_MODEL,
    TSTAT_RETENTION_RATE, TSTAT_MIN_DIMS, TSTAT_FDR_ALPHA,
    MIN_SAMPLES_PER_EPOCH, EPOCHS_OUTPUT_DIR,
)

# ── paths (targets vs controls) ─────────────────────────────────
USE_CONTROLS = "--controls" in sys.argv
_SUFFIX = "_controls" if USE_CONTROLS else ""

CO_SHIFT_OUTPUT_DIR = os.path.join(EPOCHS_OUTPUT_DIR, "co_shift")
os.makedirs(CO_SHIFT_OUTPUT_DIR, exist_ok=True)

INPUT_CSV      = os.path.join(EPOCHS_OUTPUT_DIR, f"definitions_epochs{_SUFFIX}.csv")
CENTROIDS_NPZ  = os.path.join(CO_SHIFT_OUTPUT_DIR, f"centroids{_SUFFIX}.npz")
MASKS_NPZ      = os.path.join(CO_SHIFT_OUTPUT_DIR, f"masks{_SUFFIX}.npz")
META_JSON      = os.path.join(CO_SHIFT_OUTPUT_DIR, f"centroids_meta{_SUFFIX}.json")

EPOCH_NAMES = list(EPOCHS.keys())
set_all_seeds()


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


def _select_sense_dims(vecs_A: np.ndarray, vecs_B: np.ndarray,
                       retention: float, min_dims: int,
                       fdr_alpha: float) -> np.ndarray:
    t_stats, p_vals = ttest_ind(vecs_A, vecs_B, axis=0, equal_var=False)
    t_stats = np.nan_to_num(t_stats, nan=0.0)
    p_vals  = np.nan_to_num(p_vals,  nan=1.0)
    adj_p = _bh_fdr(p_vals, fdr_alpha)
    sig_mask = adj_p < fdr_alpha
    D = vecs_A.shape[1]
    K = max(min_dims, int(D * retention))
    candidate = np.where(sig_mask)[0]
    if len(candidate) < min_dims:
        candidate = np.arange(D)
    top_idx = np.argsort(np.abs(t_stats[candidate]))[-K:]
    return candidate[top_idx]


# ── main ──────────────────────────────────────────────────
print("1. Loading definitions…")
if not os.path.exists(INPUT_CSV):
    print(f"❌  {INPUT_CSV} not found. Run epochs/phase2 first.")
    sys.exit(1)

df = pd.read_csv(INPUT_CSV)
df = df[~df["definition_clean"].astype(str).str.startswith("ERROR")]
df = df.dropna(subset=["definition_clean"])

print("2. Booting embedder…")
import torch
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"   device: {device}")
embedder = SentenceTransformer(EMBEDDER_MODEL, trust_remote_code=True, device=device)

unique_words = sorted(df["word"].unique())
n_words  = len(unique_words)
n_epochs = len(EPOCH_NAMES)

print(f"3. Embedding {n_words} words × up to {n_epochs} epochs …")

# Discover embedding dim from first batch
first_defs = df["definition_clean"].iloc[:1].tolist()
D = embedder.encode(first_defs, show_progress_bar=False).shape[1]

centroids = np.full((n_words, n_epochs, D), np.nan, dtype=np.float32)
counts    = np.zeros((n_words, n_epochs), dtype=np.int32)
masks     = {}  # word -> int dim indices

for wi, word in enumerate(unique_words, 1):
    sub = df[df["word"] == word]
    epoch_vecs: dict = {}
    for ei, ep in enumerate(EPOCH_NAMES):
        defs = sub[sub["epoch"] == ep]["definition_clean"].tolist()
        if len(defs) < MIN_SAMPLES_PER_EPOCH:
            continue
        V = embedder.encode(defs, show_progress_bar=False).astype(np.float32)
        epoch_vecs[ep] = V
        centroids[wi-1, ei] = V.mean(axis=0)
        counts[wi-1, ei]    = len(defs)

    # per-word t-stat mask (baseline vs final)
    avail = [ep for ep in EPOCH_NAMES if ep in epoch_vecs]
    if len(avail) < 2:
        masks[word] = np.arange(D, dtype=np.int32)
    else:
        base_ep, last_ep = avail[0], avail[-1]
        dims = _select_sense_dims(
            epoch_vecs[base_ep], epoch_vecs[last_ep],
            TSTAT_RETENTION_RATE, TSTAT_MIN_DIMS, TSTAT_FDR_ALPHA,
        )
        masks[word] = dims.astype(np.int32)

    print(f"[{wi:>3}/{n_words}]  {word:<24}  epochs={len(avail)}  mask={len(masks[word])}")

# ── save ──────────────────────────────────────────────────
np.savez_compressed(
    CENTROIDS_NPZ,
    centroids=centroids,
    counts=counts,
    words=np.array(unique_words),
    epochs=np.array(EPOCH_NAMES),
)
# variable-length masks stored as object array
mask_words = np.array(list(masks.keys()))
mask_arrs  = np.empty(len(mask_words), dtype=object)
for i, w in enumerate(mask_words):
    mask_arrs[i] = masks[w]
np.savez_compressed(MASKS_NPZ, words=mask_words, masks=mask_arrs)

with open(META_JSON, "w") as f:
    json.dump({
        "n_words": n_words, "n_epochs": n_epochs, "embed_dim": int(D),
        "words": unique_words, "epochs": EPOCH_NAMES,
        "retention_rate": TSTAT_RETENTION_RATE,
    }, f, indent=2)

print(f"\n✓  centroids → {CENTROIDS_NPZ}")
print(f"✓  masks     → {MASKS_NPZ}")
print(f"✓  meta      → {META_JSON}")
