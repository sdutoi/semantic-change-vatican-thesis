"""
Definition-space sense-evolution Sankey (APP-figure analogue, see novità).

For one target word:
  1. per-epoch KMeans over that epoch's definition embeddings
     (k chosen by silhouette over 2..MAX_K among splits whose cluster
     centroids are all at least MIN_SPLIT_DIST apart in cosine distance;
     otherwise k=1, so a cell with one sense is one block)
  2. flows between consecutive epochs via greedy mass transport:
     mass = def counts, cost = cosine distance between cluster centroids —
     cheap pairs first, so a persisting sense forms a thick straight band,
     a new sense shows up as mass arriving over a high-cost (pale) link,
     and merges show several sources feeding one node
  3. sense lineages: each cluster inherits the lineage (and colour) of the
     cluster contributing most of its incoming mass, unless that link is
     weak (cost above NEW_LINEAGE_COST_FRAC of the word's max) or the
     lineage was already claimed by a bigger heir — then it starts a new
     lineage. Same colour across epochs = same reconstructed sense
     (APP-figure persistent-band analogue).
  4. cluster labels = the cluster's medoid definition (the definition
     closest to the centroid), truncated; hover shows it in full
     (labels are descriptive only; the geometry does the work)

Usage:
    python epochs/plot_def_sankey.py --word novità
    python epochs/plot_def_sankey.py --word concentrazione \
        [--dir epochs_v2/newcorpus] [--out docs]

Output: <out>/sankey_<word>.html  (PNG too if kaleido is installed)
"""

import argparse
import os
import re
import sys

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import MASTER_SEED  # noqa: E402

MAX_K = 3
MIN_CLUSTER = 3          # don't create clusters smaller than this
NEW_LINEAGE_COST_FRAC = 0.5   # dominant links paler than this start new senses
LABEL_CHARS = 56              # medoid-label truncation (wrapped to 2 lines)
# A cell is split only if every pair of cluster centroids is at least this far apart
# (cosine distance). Silhouette alone splits a one-sense cell into paraphrase groups:
# on usura and occupazione at K = 50, cells with two readable senses give 0.39-0.53 and
# cells with one give 0.10-0.24. Fixed by hand from those two words.
MIN_SPLIT_DIST = 0.30

ap = argparse.ArgumentParser()
ap.add_argument("--word", required=True)
ap.add_argument("--dir", default=os.path.join("epochs_v2", "newcorpus"))
ap.add_argument("--out", default="docs")
args = ap.parse_args()

emb = pd.read_parquet(os.path.join(args.dir, "def_embeddings_epochs.parquet"))
txt = pd.read_csv(os.path.join(args.dir, "definitions_epochs.csv"))
df = (emb[emb["word"] == args.word]
      .merge(txt[["uid", "definition_clean"]], on="uid", how="left"))
if df.empty:
    raise SystemExit(f"'{args.word}' not found in {args.dir}")

epochs = sorted(df["epoch"].unique())
print(f"{args.word}: {len(df)} defs across {epochs}")


def _cluster(g: pd.DataFrame):
    X = np.asarray(g["embedding"].tolist(), dtype=np.float32)
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    best_k, best_lbl, best_s = 1, np.zeros(len(X), dtype=int), -1.0
    for k in range(2, MAX_K + 1):
        if len(X) < k * MIN_CLUSTER:
            break
        km = KMeans(n_clusters=k, random_state=MASTER_SEED, n_init=10).fit(X)
        if np.bincount(km.labels_).min() < MIN_CLUSTER:
            continue
        c = np.stack([X[km.labels_ == i].mean(0) for i in range(k)])
        c = c / np.linalg.norm(c, axis=1, keepdims=True)
        if (1.0 - c @ c.T)[np.triu_indices(k, 1)].min() < MIN_SPLIT_DIST:
            continue
        s = silhouette_score(X, km.labels_, metric="cosine")
        if s > best_s:
            best_k, best_lbl, best_s = k, km.labels_, s
    cents = np.stack([X[best_lbl == c].mean(0) for c in range(best_k)])
    cents = cents / np.linalg.norm(cents, axis=1, keepdims=True)
    return best_lbl, cents


def _medoid_text(X: np.ndarray, mask: np.ndarray, centroid: np.ndarray,
                 texts: list[str]) -> str:
    """The member definition closest to the cluster centroid."""
    sims = X[mask] @ centroid
    return texts[int(np.argmax(sims))].strip() or "(no text)"


def _wrap(text: str, limit: int = LABEL_CHARS) -> str:
    """Truncate to `limit` chars and wrap at a word boundary near the middle
    (plotly Sankey labels honour <br> but do not wrap on their own)."""
    if len(text) > limit:
        text = text[:limit - 1].rsplit(" ", 1)[0] + "…"
    if len(text) <= limit // 2 + 6:
        return text
    cut = text.rfind(" ", 0, len(text) // 2 + 8)
    return text if cut <= 0 else text[:cut] + "<br>" + text[cut + 1:]


# ── per-epoch clusters ─────────────────────────────────────
nodes, node_of = [], {}     # node_of[(epoch, cluster)] = node index
clusters = {}               # (epoch) -> (labels array, centroids, texts df)
for ep in epochs:
    g = df[df["epoch"] == ep].reset_index(drop=True)
    lbl, cents = _cluster(g)
    clusters[ep] = (lbl, cents, g)
    X = np.asarray(g["embedding"].tolist(), dtype=np.float32)
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    for c in range(cents.shape[0]):
        mask = lbl == c
        texts = g.loc[mask, "definition_clean"].fillna("").tolist()
        medoid = _medoid_text(X, mask, cents[c], texts)
        node_of[(ep, c)] = len(nodes)
        nodes.append({"epoch": ep, "cluster": c, "n": int(mask.sum()),
                      "label": f"{_wrap(medoid)} ({mask.sum()})",
                      "medoid": medoid})
    print(f"  {ep}: {cents.shape[0]} sense cluster(s)  "
          f"{[n['medoid'][:60] for n in nodes if n['epoch'] == ep]}")

# ── greedy transport between consecutive epochs ────────────
links = []
for e0, e1 in zip(epochs[:-1], epochs[1:]):
    l0, c0, _ = clusters[e0]
    l1, c1, _ = clusters[e1]
    m0 = np.bincount(l0, minlength=c0.shape[0]).astype(float)
    m1 = np.bincount(l1, minlength=c1.shape[0]).astype(float)
    m0 *= m1.sum() / m0.sum()          # normalize masses to the dst epoch
    cost = 1.0 - c0 @ c1.T
    pairs = sorted(((cost[i, j], i, j) for i in range(len(m0))
                    for j in range(len(m1))))
    for cst, i, j in pairs:
        if m0[i] <= 1e-9 or m1[j] <= 1e-9:
            continue
        f = min(m0[i], m1[j])
        m0[i] -= f
        m1[j] -= f
        links.append({"src": node_of[(e0, i)], "dst": node_of[(e1, j)],
                      "value": f, "cost": cst})

# ── sense lineages (APP persistent-band analogue) ──────────
# Each node inherits the lineage of the source contributing most of its
# incoming mass. A lineage can only be continued by one heir per epoch
# (the one receiving the most mass wins); losers and nodes whose dominant
# incoming link is weak (relative cost > NEW_LINEAGE_COST_FRAC) start a
# new lineage. Same lineage = same colour across epochs.
max_cost = max((l["cost"] for l in links), default=1.0) or 1.0
lineage, next_lin = {}, 0
for c in range(clusters[epochs[0]][1].shape[0]):
    lineage[node_of[(epochs[0], c)]] = next_lin
    next_lin += 1
for e0, e1 in zip(epochs[:-1], epochs[1:]):
    ep_links = [l for l in links if nodes[l["src"]]["epoch"] == e0
                and nodes[l["dst"]]["epoch"] == e1]
    claims = []
    for dst in {l["dst"] for l in ep_links}:
        best = max((l for l in ep_links if l["dst"] == dst),
                   key=lambda l: l["value"])
        claims.append((best["value"], dst, lineage[best["src"]],
                       best["cost"] / max_cost))
    taken = set()
    for _, dst, lin, rel_cost in sorted(claims, reverse=True):
        if lin in taken or rel_cost > NEW_LINEAGE_COST_FRAC:
            lineage[dst] = next_lin
            next_lin += 1
        else:
            lineage[dst] = lin
            taken.add(lin)

# ── plot ───────────────────────────────────────────────────
import plotly.graph_objects as go

palette = ["#4c78a8", "#f58518", "#54a24b", "#e45756", "#72b7b2",
           "#b279a2", "#ff9da6", "#9d755d"]
ep_x = {ep: i / max(len(epochs) - 1, 1) for i, ep in enumerate(epochs)}


def _rgba(hex_color: str, alpha: float) -> str:
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    return f"rgba({r},{g},{b},{alpha:.2f})"


fig = go.Figure(go.Sankey(
    arrangement="snap",
    node=dict(
        label=[n["label"] for n in nodes],
        x=[min(max(ep_x[n["epoch"]], 0.001), 0.999) for n in nodes],
        color=[palette[lineage[i] % len(palette)]
               for i in range(len(nodes))],
        customdata=[n["medoid"] for n in nodes],
        hovertemplate="%{customdata}<br>n = %{value}<extra></extra>",
        pad=25, thickness=16,
    ),
    link=dict(
        source=[l["src"] for l in links],
        target=[l["dst"] for l in links],
        value=[l["value"] for l in links],
        # link takes its source lineage's colour;
        # pale = high-cost transport (sense creation), dark = persistence
        color=[_rgba(palette[lineage[l["src"]] % len(palette)],
                     max(0.15, 0.7 * (1 - l["cost"] / max_cost)))
               for l in links],
    ),
))
fig.update_layout(
    font=dict(size=12), width=1250, height=520,
    margin=dict(l=20, r=20, t=20, b=55),
)
# epoch axis annotations
for ep, x in ep_x.items():
    fig.add_annotation(x=x, y=-0.08, xref="paper", yref="paper",
                       text=ep.replace("_", "–"), showarrow=False, font=dict(size=13))

os.makedirs(args.out, exist_ok=True)
out_html = os.path.join(args.out, f"sankey_{args.word}.html")
fig.write_html(out_html, include_plotlyjs="cdn")
print(f"→ {out_html}")
try:
    out_png = os.path.join(args.out, "images", f"fig_sankey_{args.word}.png")
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.write_image(out_png, scale=2)
    print(f"→ {out_png}")
except Exception as e:
    print(f"(png skipped: {type(e).__name__} — install kaleido for png export)")
