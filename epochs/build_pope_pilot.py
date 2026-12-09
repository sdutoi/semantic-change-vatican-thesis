"""
$0 per-pope pilot — re-partition existing definition embeddings into
pontificate cells via the context→pope maps (no new mining, no new defs).

Inputs (produced by epochs/map_contexts_to_popes.py + existing pipeline):
  targets : epochs_v2/newcorpus/contexts_epochs_pope_map.csv
            epochs_v2/newcorpus/def_embeddings_epochs.parquet     (K≤15/epoch)
  controls: epochs/output/contexts_epochs_controls_pope_map.csv
            epochs/output/def_embeddings_epochs_controls.parquet  (K≤50/epoch)

K-matching: control cells are subsampled to ≤15 defs (seed 0) so the q95
floor is comparable to the K≤15 target cells — floors are K-dependent
(the vetted_k15 lesson; K=50 controls against K=15 targets inflate flags).

Cells with <5 defs are dropped. This is a ranking-tier pilot (decision 3):
uneven inherited K, no significance claims.

Output: epochs_v2/popes_pilot/centroids_epochs.parquet
        epochs_v2/popes_pilot/centroids_epochs_controls.parquet

Then (user terminal — BLAS-heavy):
    python epochs/affine_drift.py --dir=epochs_v2/popes_pilot \
        --controls=concrete --epochs-from-data \
        --exclude=latte,tenda,cavallo,neve,letto,formula,terzo
"""

import hashlib
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from pope_reigns import REIGNS  # noqa: E402

_REPO = os.path.join(os.path.dirname(__file__), "..")
OUT_DIR = os.path.join(_REPO, "epochs_v2", "popes_pilot")
os.makedirs(OUT_DIR, exist_ok=True)

MIN_DEFS = 5
CAP_CONTROL_DEFS = 15
SEED = 0


def _uid(word: str, epoch: str, ctx: str) -> str:
    return hashlib.sha256(f"{word}|{epoch}|{ctx}".encode()).hexdigest()[:16]


def _slug(author: str) -> str:
    return f"{REIGNS[author][0]}_{author.lower().replace(' ', '_')}"


def build(map_csv: str, emb_pq: str, out_pq: str, cap: int | None) -> pd.DataFrame:
    m = pd.read_csv(map_csv)
    m = m[(m["status"] == "ok") & m["gate_ok"]].copy()
    m["uid"] = [_uid(w, e, c)
                for w, e, c in zip(m["word"], m["epoch"], m["context"])]
    m["cell"] = m["author"].map(_slug)
    m = m.drop_duplicates("uid")

    emb = pd.read_parquet(emb_pq).drop_duplicates("uid")
    j = emb.merge(m[["uid", "cell"]], on="uid", how="inner")
    print(f"  {os.path.basename(emb_pq)}: {len(emb):,} defs → "
          f"{len(j):,} pope-attributed ({len(j) / len(emb):.1%})")

    if cap:
        j = (j.groupby(["word", "cell"], group_keys=False)
              .apply(lambda g: g.sample(min(len(g), cap), random_state=SEED)))

    rows = []
    for (word, cell), g in j.groupby(["word", "cell"]):
        if len(g) < MIN_DEFS:
            continue
        v = np.asarray(g["embedding"].tolist(), dtype=np.float32).mean(axis=0)
        v /= np.linalg.norm(v)
        rows.append({"word": word, "epoch": cell, "n_defs": int(len(g)),
                     "centroid": v.astype(np.float32).tolist()})
    out = pd.DataFrame(rows)
    out.to_parquet(out_pq, index=False)

    cells = sorted(out["epoch"].unique())
    print(f"  → {os.path.basename(out_pq)}: {len(out)} centroids, "
          f"{out['word'].nunique()} words, {len(cells)} cells "
          f"(min {MIN_DEFS} defs/cell"
          f"{f', controls capped at {cap}' if cap else ''})")
    stats = out.groupby("epoch").agg(words=("word", "nunique"),
                                     median_K=("n_defs", "median"))
    print(stats.to_string(), "\n")
    return out


print("1. Targets (existing K=15 defs)…")
tg = build(
    os.path.join(_REPO, "epochs_v2", "newcorpus",
                 "contexts_epochs_pope_map.csv"),
    os.path.join(_REPO, "epochs_v2", "newcorpus",
                 "def_embeddings_epochs.parquet"),
    os.path.join(OUT_DIR, "centroids_epochs.parquet"),
    cap=None,
)

print("2. Controls (new 312-word defs, capped to K-match)…")
ct = build(
    os.path.join(_REPO, "epochs", "output",
                 "contexts_epochs_controls_pope_map.csv"),
    os.path.join(_REPO, "epochs", "output",
                 "def_embeddings_epochs_controls.parquet"),
    os.path.join(OUT_DIR, "centroids_epochs_controls.parquet"),
    cap=CAP_CONTROL_DEFS,
)

# drift-fit preview: controls must span each consecutive cell pair
cells = sorted(set(tg["epoch"]) | set(ct["epoch"]))
print("3. Transition coverage preview:")
for src, dst in zip(cells[:-1], cells[1:]):
    c_span = len(set(ct[ct["epoch"] == src]["word"])
                 & set(ct[ct["epoch"] == dst]["word"]))
    t_span = len(set(tg[tg["epoch"] == src]["word"])
                 & set(tg[tg["epoch"] == dst]["word"]))
    flag = "" if c_span >= 5 else "   ⚠ <5 controls — drift fit will skip"
    print(f"   {src:>22} → {dst:<22} controls {c_span:>3}  "
          f"targets {t_span:>3}{flag}")
