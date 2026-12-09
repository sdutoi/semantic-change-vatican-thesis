"""
epochs / Aggregate per-def embeddings → per-(word, epoch) centroids.
====================================================================

Companion to `export_def_embeddings.py` for the **embedder ablation**.

`export_def_embeddings.py --model <hf_id>` writes one row per definition
in 1024-d (suffixed with `__<model_slug>`). For downstream consumers
(`affine_drift.py`, `centroid_aware_sva.py`, `orbital_per_transition.py`,
`compute_excess_samd.py`) we need the SAME shape as
`export_centroids.py` output:

    word | epoch | n_defs | centroid (list[float], length D)

This script:
  1. reads `def_embeddings_epochs{,_controls,_controls_theo}__<slug>.parquet`
  2. groups by (word, epoch), averages the L2-normed def vectors
  3. re-L2-normalises the mean
  4. writes `centroids_epochs{,_controls,_controls_theo}__<slug>.parquet`
     in the exact schema of export_centroids.py

Usage (local, after downloading parquets from cluster):

    # all three control classes for one model
    python epochs/aggregate_def_embeddings_to_centroids.py \\
        --model-slug multilingual-e5-large

    # only targets:
    python epochs/aggregate_def_embeddings_to_centroids.py \\
        --model-slug bge-m3 --targets-only

Why a separate aggregator (vs running export_centroids.py with the
new model on the cluster)? Two reasons:
  - we already pay the GPU cost in export_def_embeddings.py; the per-def
    parquet is a superset that lets α-ablation AND centroid analyses
    re-use the same embeddings.
  - aggregation is CPU-cheap (~1s/file); no reason to spend cluster time.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd

from config import EPOCHS_OUTPUT_DIR


def _l2_rows(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    n = np.where(n < 1e-12, 1.0, n)
    return x / n


def aggregate(model_slug: str, suffix: str, data_dir: str) -> None:
    # Default Qwen export (no --model) writes untagged
    # def_embeddings_epochs.parquet; ablation runs use __<slug>.
    tag = f"__{model_slug}" if model_slug and model_slug not in {"-", "none", "default"} else ""
    in_path = os.path.join(
        data_dir,
        f"def_embeddings_epochs{suffix}{tag}.parquet",
    )
    out_path = os.path.join(
        data_dir,
        f"centroids_epochs{suffix}{tag}.parquet",
    )
    if not os.path.exists(in_path):
        print(f"  skip (missing): {in_path}")
        return

    df = pd.read_parquet(in_path)
    print(f"  {in_path}: {len(df)} defs, {df.groupby(['word','epoch']).ngroups} cells")

    # stack list-of-floats column → 2-D array
    vecs = np.asarray(df["embedding"].tolist(), dtype=np.float32)

    rows = []
    for (word, epoch), idx in df.groupby(["word", "epoch"]).groups.items():
        sub = vecs[idx.values if hasattr(idx, "values") else list(idx)]
        mean = sub.mean(axis=0)
        mean = _l2_rows(mean[None, :])[0]
        rows.append({
            "word": word,
            "epoch": epoch,
            "n_defs": int(len(sub)),
            "centroid": mean.astype(np.float32).tolist(),
        })

    out = pd.DataFrame(rows)
    out.to_parquet(out_path, index=False)
    print(f"  → {out_path}: {len(out)} centroids, dim={len(out['centroid'].iloc[0])}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-slug", required=True,
                    help="HF model slug (e.g. 'bge-m3'), or '-' / 'default' "
                         "for untagged Qwen outputs (def_embeddings_epochs.parquet)")
    ap.add_argument("--dir", default=EPOCHS_OUTPUT_DIR,
                    help="directory with def_embeddings_epochs* parquet "
                         "(default: config.EPOCHS_OUTPUT_DIR)")
    ap.add_argument("--targets-only", action="store_true")
    args = ap.parse_args()

    suffixes = [""] if args.targets_only else ["", "_controls", "_controls_theo"]
    for suf in suffixes:
        aggregate(args.model_slug, suf, args.dir)


if __name__ == "__main__":
    main()
