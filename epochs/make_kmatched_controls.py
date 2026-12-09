"""
Rebuild control centroids K-matched to the targets (the vetted_k15 fix).

Control cells mined at K=50 give unfairly low q95 floors when targets sit
at K=15 (floors are cell-size-dependent). This subsamples the control def
embeddings to ≤ --cap defs per (word, epoch) with a fixed seed and
re-aggregates, overwriting centroids_epochs_controls.parquet in --dir
(the full-K version is backed up as *.fullK.parquet first).

Usage:
    python epochs/make_kmatched_controls.py --dir epochs_v2/ablation_dsv32 [--cap 15]
"""

import argparse
import os
import shutil

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True)
ap.add_argument("--cap", type=int, default=15)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

emb_pq = os.path.join(args.dir, "def_embeddings_epochs_controls.parquet")
out_pq = os.path.join(args.dir, "centroids_epochs_controls.parquet")

df = pd.read_parquet(emb_pq)
print(f"{emb_pq}: {len(df)} defs, "
      f"{df.groupby(['word', 'epoch']).ngroups} cells")

sub = (df.groupby(["word", "epoch"], group_keys=False)
         .apply(lambda g: g.sample(min(len(g), args.cap),
                                   random_state=args.seed)))
print(f"subsampled to ≤{args.cap}/cell (seed {args.seed}): {len(sub)} defs")

rows = []
for (word, epoch), g in sub.groupby(["word", "epoch"]):
    v = np.asarray(g["embedding"].tolist(), dtype=np.float32).mean(axis=0)
    v /= np.linalg.norm(v)
    rows.append({"word": word, "epoch": epoch, "n_defs": int(len(g)),
                 "centroid": v.astype(np.float32).tolist()})
out = pd.DataFrame(rows)

if os.path.exists(out_pq):
    bak = out_pq.replace(".parquet", ".fullK.parquet")
    shutil.copy2(out_pq, bak)
    print(f"backed up existing centroids → {bak}")
out.to_parquet(out_pq, index=False)
print(f"→ {out_pq}: {len(out)} K-matched control centroids")
