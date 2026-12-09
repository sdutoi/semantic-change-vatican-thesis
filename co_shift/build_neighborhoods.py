"""
co_shift / Step 2 — Build Era-1 and Era-final semantic neighborhoods
=====================================================================
From centroids.npz, builds TWO pairwise cosine-similarity matrices:
  (a) Era-1-pinned     — neighbors defined by the EARLIEST epoch in which
                         the word has data
  (b) Era-final-pinned — neighbors defined by the LATEST epoch in which
                         the word has data

For each word we save its top-K neighbors under each pinning.

Outputs
  <CO_SHIFT_OUTPUT_DIR>/neighbors_era1.json
  <CO_SHIFT_OUTPUT_DIR>/neighbors_final.json
  <CO_SHIFT_OUTPUT_DIR>/similarity_matrices.npz
"""

import os, sys, json

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from config import EPOCHS, EPOCHS_OUTPUT_DIR

CO_SHIFT_OUTPUT_DIR = os.path.join(EPOCHS_OUTPUT_DIR, "co_shift")
CENTROIDS_NPZ  = os.path.join(CO_SHIFT_OUTPUT_DIR, "centroids.npz")
NEIGH_ERA1     = os.path.join(CO_SHIFT_OUTPUT_DIR, "neighbors_era1.json")
NEIGH_FINAL    = os.path.join(CO_SHIFT_OUTPUT_DIR, "neighbors_final.json")
SIM_NPZ        = os.path.join(CO_SHIFT_OUTPUT_DIR, "similarity_matrices.npz")

TOP_K = 10  # size of each word's neighborhood


def _row_centroid(centroids: np.ndarray, idx: int, which: str):
    """Return the centroid of this word at its first/last non-NaN epoch."""
    v = centroids[idx]  # (n_epochs, D)
    valid = ~np.isnan(v).any(axis=1)
    if not valid.any():
        return None
    if which == "first":
        ep_idx = int(np.argmax(valid))              # earliest True
    else:
        ep_idx = int(len(valid) - 1 - np.argmax(valid[::-1]))  # latest True
    return v[ep_idx]


def _build_matrix(centroids: np.ndarray, words: list, which: str) -> np.ndarray:
    rows = []
    for i in range(len(words)):
        vec = _row_centroid(centroids, i, which)
        rows.append(vec if vec is not None else np.full(centroids.shape[2], np.nan))
    M = np.vstack(rows)
    # replace NaN rows with zeros (similarity will be ~0)
    M = np.nan_to_num(M, nan=0.0)
    return cosine_similarity(M)


def _top_k_neighbors(sim: np.ndarray, words: list, k: int) -> dict:
    out = {}
    for i, w in enumerate(words):
        s = sim[i].copy()
        s[i] = -np.inf  # drop self
        order = np.argsort(-s)[:k]
        out[w] = [{"word": words[j], "similarity": float(sim[i, j])} for j in order]
    return out


def main():
    if not os.path.exists(CENTROIDS_NPZ):
        print(f"❌  {CENTROIDS_NPZ} missing. Run compute_centroids.py first.")
        sys.exit(1)

    data = np.load(CENTROIDS_NPZ, allow_pickle=False)
    centroids = data["centroids"]           # (N, E, D)
    words     = [str(w) for w in data["words"]]
    epochs    = [str(e) for e in data["epochs"]]

    print(f"Loaded {len(words)} words × {len(epochs)} epochs × {centroids.shape[2]} dims")

    print("Building Era-1-pinned similarity…")
    sim_era1 = _build_matrix(centroids, words, which="first")
    neigh_era1 = _top_k_neighbors(sim_era1, words, TOP_K)

    print("Building Era-final-pinned similarity…")
    sim_final = _build_matrix(centroids, words, which="last")
    neigh_final = _top_k_neighbors(sim_final, words, TOP_K)

    np.savez_compressed(SIM_NPZ, sim_era1=sim_era1, sim_final=sim_final,
                        words=np.array(words))
    with open(NEIGH_ERA1, "w") as f:
        json.dump(neigh_era1, f, indent=2, ensure_ascii=False)
    with open(NEIGH_FINAL, "w") as f:
        json.dump(neigh_final, f, indent=2, ensure_ascii=False)

    print(f"\n✓  sim matrices   → {SIM_NPZ}")
    print(f"✓  era1 top-{TOP_K}    → {NEIGH_ERA1}")
    print(f"✓  final top-{TOP_K}   → {NEIGH_FINAL}")


if __name__ == "__main__":
    main()
