"""
epochs / Checks behind "The Field's Scores" in the cross-lingual chapter (5 Dec 2026).
=====================================================================================

Read-only on the aligned slice (Italian, 1979-2012 and 2013-2024, the same
windows under both representations, cells of up to 50).  Prints four blocks.

1. APD as an identity.  For cosine distance, the average pairwise distance
   between two cells equals 1 - <mean of unit vectors of one, mean of unit
   vectors of the other>, which is 1 - L_x L_y cos(centroids), where L is the
   length of a cell's mean unit vector.  PRT is 1 - cos(centroids).  So APD
   holds PRT and, besides it, the spread of each cell.  The block checks the
   identity numerically and reports how each score goes with the spread.
2. The geometry of the two spaces at the same cell size: cosine between the
   two period centroids of one word, and between the centroids of two
   different words in one period.
3. The same two cosines in the earlier run (K = 15) and the production run
   (K = 50, definitions only), for the figures quoted in the notes.
4. Overlap between languages of the twenty least-moved and the twenty
   most-moved words on definition APD (144 words).

Usage:
    python epochs/xl_grid_checks.py
"""

import itertools
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
TA = os.path.join(ROOT, "track_a")
REPS = {"definitions": os.path.join(TA, "defs_it", "def_embeddings_epochs.parquet"),
        "XL-LEXEME": os.path.join(TA, "xl_it", "def_embeddings_epochs__xl-lexeme.parquet")}
E1, E2 = "1979_2012", "2013_2024"
EPOCHS5 = ["1800_1890", "1891_1958", "1959_1978", "1979_2012", "2013_2024"]


def unit(X):
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def cells(path):
    d = pd.read_parquet(path)
    out = {}
    for (w, e), g in d.groupby(["word", "epoch"]):
        out[(w, e)] = unit(np.vstack(g.embedding.values))
    return out


def block12():
    per_rep = {}
    for rep, path in REPS.items():
        c = cells(path)
        words = sorted({w for (w, e) in c if (w, E1) in c and (w, E2) in c})
        rows, worst = [], 0.0
        for w in words:
            X, Y = c[(w, E1)], c[(w, E2)]
            mx, my = X.mean(0), Y.mean(0)
            lx, ly = np.linalg.norm(mx), np.linalg.norm(my)
            apd = float(np.mean(1.0 - X @ Y.T))
            cosc = float(mx @ my / (lx * ly))
            worst = max(worst, abs(apd - (1.0 - lx * ly * cosc)))
            rows.append({"word": w, "apd": apd, "prt": 1.0 - cosc, "LL": lx * ly, "spread": 1.0 - lx * ly,
                         "n": min(len(X), len(Y))})
        r = pd.DataFrame(rows)
        per_rep[rep] = r
        print(f"\n== 1. {rep}: {len(r)} words ==")
        print(f"identity APD = 1 - L_x L_y cos: largest absolute error {worst:.2e}")
        print(f"mean-vector length product L_x L_y: median {r.LL.median():.3f}, 5th to 95th percentile "
              f"{r.LL.quantile(.05):.3f} to {r.LL.quantile(.95):.3f}")
        print(f"1 - cos (PRT): median {r.prt.median():.4f}; APD median {r.apd.median():.3f}")
        print(f"share of APD that is spread, median of (1 - L_x L_y) / APD: {(r.spread / r.apd).median():.3f}")
        print(f"Spearman APD with spread {spearmanr(r.apd, r.spread)[0]:.2f}; PRT with spread "
              f"{spearmanr(r.prt, r.spread)[0]:.2f}; APD with PRT {spearmanr(r.apd, r.prt)[0]:.2f}")
        full = r[r.n == 50]
        print(f"cells of 50 on both sides only ({len(full)} words): APD with spread "
              f"{spearmanr(full.apd, full.spread)[0]:.2f}; PRT with spread {spearmanr(full.prt, full.spread)[0]:.2f}")

        # geometry at the same cell size
        cen = {k: unit(v.mean(0, keepdims=True))[0] for k, v in c.items()}
        same = np.array([cen[(w, E1)] @ cen[(w, E2)] for w in words])
        diff = []
        for e in (E1, E2):
            M = np.vstack([cen[(w, e)] for w in words])
            diff.append((M @ M.T)[np.triu_indices(len(words), 1)])
        diff = np.concatenate(diff)
        print(f"== 2. {rep}: geometry, same windows ==")
        print(f"same word, two periods: median cosine {np.median(same):.3f} ({np.quantile(same, .05):.3f} to "
              f"{np.quantile(same, .95):.3f}); different words, one period: median {np.median(diff):.3f} "
              f"({np.quantile(diff, .05):.3f} to {np.quantile(diff, .95):.3f})")
        print(f"pairs of different words closer than the median same-word cosine: {np.mean(diff > np.median(same)):.4f}; "
              f"closer than the 5th percentile of same-word cosines: {np.mean(diff > np.quantile(same, .05)):.4f}")
        # how large is a word's movement against the distance to other words
        print(f"median (1 - same) / (1 - different): {np.median(1 - same) / np.median(1 - diff):.3f}")
    a, b = per_rep["definitions"].set_index("word"), per_rep["XL-LEXEME"].set_index("word")
    j = a.join(b, lsuffix="_d", rsuffix="_x", how="inner")
    print(f"\nbetween the representations, {len(j)} words: APD {spearmanr(j.apd_d, j.apd_x)[0]:.2f}, "
          f"PRT {spearmanr(j.prt_d, j.prt_x)[0]:.2f}, spread {spearmanr(j.spread_d, j.spread_x)[0]:.2f}")


def block3():
    print("\n== 3. Centroid files of the earlier run and of the production run ==")
    files = [("XL-LEXEME, earlier run (K = 15)", os.path.join(ROOT, "epochs", "output", "centroids_epochs__xl-lexeme-nc.parquet")),
             ("definitions, earlier run (K = 15, earlier word list)", os.path.join(ROOT, "epochs", "output", "centroids_epochs.parquet")),
             ("definitions, production run (K = 50)", os.path.join(ROOT, "epochs_v2", "k50", "centroids_epochs.parquet"))]
    for label, path in files:
        if not os.path.exists(path):
            print(f"{label}: file missing")
            continue
        d = pd.read_parquet(path)
        d = d[d.epoch.isin(EPOCHS5)].reset_index(drop=True)
        X = unit(np.vstack(d.centroid.values))
        same = []
        for _, g in d.groupby("word"):
            idx = dict(zip(g.epoch, g.index))
            same += [X[idx[a]] @ X[idx[b]] for a, b in zip(EPOCHS5[:-1], EPOCHS5[1:]) if a in idx and b in idx]
        diff = np.concatenate([(X[g.index.values] @ X[g.index.values].T)[np.triu_indices(len(g), 1)]
                               for _, g in d.groupby("epoch")])
        print(f"{label}: {d.word.nunique()} words; same word, adjacent periods: median {np.median(same):.3f}, mean "
              f"{np.mean(same):.3f}; different words, one period: median {np.median(diff):.3f}, mean {np.mean(diff):.3f}")


def block4():
    print("\n== 4. Stable end and moving end, definition APD, four languages ==")
    g = pd.read_csv(os.path.join(TA, "track_a_apd_defs_grid_modern_transition.csv"))
    langs = ["it", "fr", "es", "pt"]
    for name, asc in [("twenty least-moved", True), ("twenty most-moved", False)]:
        sets = {l: set(g.sort_values(l, ascending=asc).it_word.head(20)) for l in langs}
        pair = [len(sets[a] & sets[b]) for a, b in itertools.combinations(langs, 2)]
        allfour = set.intersection(*sets.values())
        print(f"{name}: {len(g)} words; mean pairwise overlap {np.mean(pair):.1f} of 20 (pairs {pair}); "
              f"in all four languages {len(allfour)}: {', '.join(sorted(allfour))}")


if __name__ == "__main__":
    block12()
    block3()
    block4()
