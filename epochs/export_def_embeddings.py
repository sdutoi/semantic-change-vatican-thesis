"""
epochs / Export per-definition raw embeddings (1024-d).
=======================================================

Twin of `export_centroids.py`, but emits ONE ROW PER DEFINITION
instead of aggregating. Used by the α-ablation analysis
(`alpha_ablation.py`) which subsamples K defs per (word, epoch)
cell to refit the M_iso contraction coefficient α and check
whether α is sample-size driven or genuine geometric contraction.

Schema:
    word | epoch | uid | n_defs_in_cell | embedding (list[float] 1024)

`uid` is the per-definition hex hash already present in
definitions_epochs*.csv — usable as a stable join key.

Note: embeddings are L2-normalised (matches export_centroids.py).
No mean-aggregation, no MIN_SAMPLES filter — keep all defs so the
ablation can sweep K freely.

Usage (cluster):
    python epochs/export_def_embeddings.py                  # targets
    python epochs/export_def_embeddings.py --controls       # concrete controls
    python epochs/export_def_embeddings.py --controls-theo  # theological controls

Embedder ablation (May 2026):
    --model <hf_id>   override config.EMBEDDER_MODEL. The HF id is slugified
                      (slashes -> '_', kept lowercase) and appended to the
                      output filename as `__<slug>` so multiple embedders
                      coexist on disk. Default model writes no suffix
                      (back-compat with existing Qwen3 outputs).

    For e5-family models (id contains 'e5'), inputs are auto-prefixed with
    'passage: ' as required by the e5 recipe.

Output:
    epochs/output/def_embeddings_epochs{,_controls,_controls_theo}[__<slug>].parquet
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
    EPOCHS_OUTPUT_DIR,
)

# ── controls selector ─────────────────────────────────────
if "--controls-theo" in sys.argv:
    _SUFFIX = "_controls_theo"
elif "--controls" in sys.argv:
    _SUFFIX = "_controls"
else:
    _SUFFIX = ""

# ── model selector (embedder ablation) ───────────────────
def _parse_model_arg(argv):
    if "--model" in argv:
        i = argv.index("--model")
        if i + 1 >= len(argv):
            print("❌  --model requires a HF model id argument")
            sys.exit(2)
        return argv[i + 1]
    return EMBEDDER_MODEL

MODEL_ID = _parse_model_arg(sys.argv)
_IS_DEFAULT = (MODEL_ID == EMBEDDER_MODEL)
_MODEL_SLUG = MODEL_ID.split("/")[-1].lower()
_MODEL_TAG = "" if _IS_DEFAULT else f"__{_MODEL_SLUG}"
# e5-family needs 'passage: ' prefix on every input
_E5_PREFIX = "passage: " if "e5" in MODEL_ID.lower() else ""

# --dir=<path> overrides the input/output directory (e.g. the new-corpus
# mining folder) — defaults to config.EPOCHS_OUTPUT_DIR.
_DIR = next(
    (a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--dir=")),
    EPOCHS_OUTPUT_DIR,
)

INPUT_CSV = os.path.join(_DIR, f"definitions_epochs{_SUFFIX}.csv")
OUTPUT_PARQUET = os.path.join(
    _DIR, f"def_embeddings_epochs{_SUFFIX}{_MODEL_TAG}.parquet"
)
RUN_LOG = os.path.join(
    _DIR, f"export_def_embeddings_run_log{_SUFFIX}{_MODEL_TAG}.json"
)

EPOCH_NAMES = list(EPOCHS.keys())
# Pontificate cells (1939_pius_xii, …) are not keys of config.EPOCHS.
# Without this flag the calendar filter below drops every row and the
# script writes an empty parquet.
_EPOCHS_FROM_DATA = "--epochs-from-data" in sys.argv
BATCH_SIZE = 64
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
    if _EPOCHS_FROM_DATA:
        present = sorted(df["epoch"].dropna().unique())
        print(f"   --epochs-from-data: keeping {len(present)} cells {present}")
    else:
        df = df[df["epoch"].isin(EPOCH_NAMES)]
    df = df.reset_index(drop=True)
    print(f"   {len(df)} valid definitions across {df['word'].nunique()} words")
    if len(df) == 0:
        print("❌  no definitions left to embed. Pontificate cells need "
              "--epochs-from-data; the calendar-epoch filter drops them.")
        sys.exit(1)

    print("2. Booting embedder…")
    import torch
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"   device={device}  model={MODEL_ID}")
    embedder = SentenceTransformer(
        MODEL_ID, trust_remote_code=True, device=device
    )

    print(f"\n3. Embedding {len(df)} definitions in batches of {BATCH_SIZE}…")
    texts = df["definition_clean"].astype(str).tolist()
    if _E5_PREFIX:
        print(f"   prepending '{_E5_PREFIX}' to every input (e5 recipe)")
        texts = [_E5_PREFIX + t for t in texts]
    vecs = embedder.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
    )
    vecs = _l2(np.asarray(vecs, dtype=np.float32))
    print(f"   embeddings shape: {vecs.shape}")

    # cell sizes for convenience
    n_defs_in_cell = (
        df.groupby(["word", "epoch"])["uid"].transform("count").astype(int)
    )

    out = pd.DataFrame({
        "word": df["word"].values,
        "epoch": df["epoch"].values,
        "uid": df["uid"].values,
        "n_defs_in_cell": n_defs_in_cell.values,
        "embedding": [v.astype(np.float32).tolist() for v in vecs],
    })
    out.to_parquet(OUTPUT_PARQUET, index=False)

    meta = {
        "timestamp": datetime.datetime.now().isoformat(),
        "seed": MASTER_SEED,
        "embedder": MODEL_ID,
        "embedder_default": EMBEDDER_MODEL,
        "e5_prefix": _E5_PREFIX,
        "epochs": {k: list(v) for k, v in EPOCHS.items()},
        "input_csv": INPUT_CSV,
        "output_parquet": OUTPUT_PARQUET,
        "n_definitions": int(len(out)),
        "n_words": int(out["word"].nunique()),
        "n_cells": int(out.groupby(["word", "epoch"]).ngroups),
        "embedding_dim": int(vecs.shape[1]) if len(vecs) else 0,
        "l2_normalised": True,
        "device": device,
        "batch_size": BATCH_SIZE,
    }
    with open(RUN_LOG, "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\nDef-embeddings → {OUTPUT_PARQUET}")
    print(f"  rows: {len(out)}  words: {out['word'].nunique()}  "
          f"cells: {meta['n_cells']}  dim: {meta['embedding_dim']}")
    print(f"Run log → {RUN_LOG}")


if __name__ == "__main__":
    main()
