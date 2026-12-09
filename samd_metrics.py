"""
Canonical AMD / SAMD implementations, aligned with Goworek & Dubossarsky,
"Rethinking Metrics for Lexical Semantic Change Detection" (LChange'26,
`RethinkingMetrics2026`), §3.2.

Paper definitions (δ = cosine distance):

  AMD(A→B)  = mean over a∈A of min_b δ(a, b)
  AMD(A,B)  = (AMD(A→B) + AMD(B→A)) / 2            (many-to-one allowed)

  SAMD(A,B) : downsample the larger set uniformly at random so |A| = |B|
              (= the minimum available across the two periods), then build a
              one-to-one matching GREEDILY — repeatedly take the smallest
              remaining pairwise distance and delete its row and column —
              and average the matched distances.

The paper's footnote 2 reports the Hungarian optimum to be near-identical
to the greedy matching; greedy is what defines the metric, so it is the
default here. `matching="hungarian"` is kept only to reproduce our
pre-realignment runs (which used a rectangular Hungarian assignment with
no downsampling — see run logs with "matching": "hungarian").
"""

import numpy as np
from scipy.spatial.distance import cdist


def greedy_one_to_one(dm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Greedy matching per the paper: repeatedly select the smallest
    remaining distance in `dm`, removing its row and column.
    Returns (row_idx, col_idx) of the min(dm.shape) matched pairs."""
    n_rows, n_cols = dm.shape
    n = min(n_rows, n_cols)
    row_used = np.zeros(n_rows, dtype=bool)
    col_used = np.zeros(n_cols, dtype=bool)
    ri, ci = [], []
    for flat in np.argsort(dm, axis=None):
        r, c = divmod(int(flat), n_cols)
        if row_used[r] or col_used[c]:
            continue
        row_used[r] = True
        col_used[c] = True
        ri.append(r)
        ci.append(c)
        if len(ri) == n:
            break
    return np.asarray(ri), np.asarray(ci)


def amd(vecs_a: np.ndarray, vecs_b: np.ndarray,
        metric: str = "cosine") -> float:
    """Symmetric Average Minimum Distance (both directions averaged)."""
    dm = cdist(vecs_a, vecs_b, metric=metric)
    return float((dm.min(axis=1).mean() + dm.min(axis=0).mean()) / 2.0)


def samd(vecs_a: np.ndarray, vecs_b: np.ndarray, metric: str = "cosine",
         matching: str = "greedy", seed: int = 42) -> float:
    """SAMD: equal-size random downsample, then one-to-one matching.

    `seed` makes the downsample deterministic; it only matters when
    |A| != |B| (equal-size cells are untouched).
    """
    rng = np.random.RandomState(seed)
    n = min(len(vecs_a), len(vecs_b))
    if len(vecs_a) > n:
        vecs_a = vecs_a[rng.choice(len(vecs_a), n, replace=False)]
    if len(vecs_b) > n:
        vecs_b = vecs_b[rng.choice(len(vecs_b), n, replace=False)]
    dm = cdist(vecs_a, vecs_b, metric=metric)
    if matching == "hungarian":
        from scipy.optimize import linear_sum_assignment
        ri, ci = linear_sum_assignment(dm)
    elif matching == "greedy":
        ri, ci = greedy_one_to_one(dm)
    else:
        raise ValueError(f"unknown matching: {matching!r}")
    return float(dm[ri, ci].mean())
