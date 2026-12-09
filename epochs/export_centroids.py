"""
epochs / Export per-(word, epoch) centroids in raw 1024-d.
==========================================================

Reads `definitions_epochs{,_controls,_controls_theo}.csv` (Phase 2 output),
embeds each definition with the same Qwen3 model used by Phase 3, and
writes a parquet of mean centroids — one row per (word, epoch).

These centroids are the raw inputs for the per-transition affine-drift
model (`affine_drift.py`): unlike Phase 3, no t-stat masking is applied,
because the drift model is fitted globally across controls and operates
in the full 1024-d embedding space.

Centroid = mean of L2-normalised definition embeddings, then re-normalised.
This matches standard practice for cosine-space centroids and keeps the
drift residuals scale-invariant.

Usage (cluster):
    python epochs/export_centroids.py                 # targets
    python epochs/export_centroids.py --controls      # concrete controls
    python epochs/export_centroids.py --controls-theo # theological controls

Output:
    epochs/output/centroids_epochs{,_controls,_controls_theo}.parquet

Schema: word | epoch | n_defs | centroid (list[float], length 1024)
"""

import os
import sys
import json
import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from config import (
    set_all_seeds,
    EPOCHS,
    EMBEDDER_MODEL,
    MASTER_SEED,
    MIN_SAMPLES_PER_EPOCH,
    EPOCHS_OUTPUT_DIR,
)

# ── controls selector ─────────────────────────────────────
if "--controls-theo" in sys.argv:
    _SUFFIX = "_controls_theo"
elif "--controls" in sys.argv:
    _SUFFIX = "_controls"
else:
    _SUFFIX = ""

INPUT_CSV = os.path.join(EPOCHS_OUTPUT_DIR, f"definitions_epochs{_SUFFIX}.csv")
OUTPUT_PARQUET = os.path.join(EPOCHS_OUTPUT_DIR, f"centroids_epochs{_SUFFIX}.parquet")
RUN_LOG = os.path.join(EPOCHS_OUTPUT_DIR, f"export_centroids_run_log{_SUFFIX}.json")

EPOCH_NAMES = list(EPOCHS.keys())
set_all_seeds()


def _l2(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    n = np.where(n < 1e-12, 1.0, n)
    return x / n


def main():
    if not os.path.exists(INPUT_CSV):
        print(f"❌  {INPUT_CSV} not found. Run phase2 first.")
        sys.exit(1)

    print(f"1. Loading definitions from {INPUT_CSV}…")
    df = pd.read_csv(INPUT_CSV)
    df = df[~df["definition_clean"].astype(str).str.startswith("ERROR")]
    df = df.dropna(subset=["definition_clean"])

    print("2. Booting embedder…")
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    embedder = SentenceTransformer(
        EMBEDDER_MODEL, trust_remote_code=True, device=device
    )

    rows = []
    unique_words = sorted(df["word"].unique())
    print(f"\n3. Computing centroids for {len(unique_words)} words × {len(EPOCH_NAMES)} epochs…\n")

    for wi, word in enumerate(unique_words, 1):
        sub = df[df["word"] == word]
        for ep in EPOCH_NAMES:
            defs = sub[sub["epoch"] == ep]["definition_clean"].tolist()
            if len(defs) < MIN_SAMPLES_PER_EPOCH:
                continue
            vecs = embedder.encode(defs, show_progress_bar=False)
            vecs = _l2(np.asarray(vecs, dtype=np.float32))
            centroid = _l2(vecs.mean(axis=0, keepdims=True))[0]
            rows.append({
                "word": word,
                "epoch": ep,
                "n_defs": int(len(defs)),
                "centroid": centroid.astype(np.float32).tolist(),
            })
        print(f"[{wi:>3}/{len(unique_words)}]  {word:<20}  "
              f"epochs={sum(1 for r in rows if r['word']==word)}")

    out = pd.DataFrame(rows)
    out.to_parquet(OUTPUT_PARQUET, index=False)

    meta = {
        "timestamp": datetime.datetime.now().isoformat(),
        "seed": MASTER_SEED,
        "embedder": EMBEDDER_MODEL,
        "epochs": {k: list(v) for k, v in EPOCHS.items()},
        "input_csv": INPUT_CSV,
        "output_parquet": OUTPUT_PARQUET,
        "n_words": len(unique_words),
        "n_centroid_rows": len(out),
        "centroid_dim": int(len(rows[0]["centroid"])) if rows else 0,
        "min_samples_per_epoch": MIN_SAMPLES_PER_EPOCH,
    }
    with open(RUN_LOG, "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\nCentroids → {OUTPUT_PARQUET}")
    print(f"  rows: {len(out)}  words: {out['word'].nunique()}  "
          f"epochs: {out['epoch'].nunique()}")
    print(f"Run log → {RUN_LOG}")


if __name__ == "__main__":
    main()
