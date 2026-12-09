"""
epochs / Per-transition orbital trajectory decomposition (Task A).
==================================================================

The whole-timeline orbital displacement ‖ρ_T − ρ_1‖ summarises a word's
total trajectory in control-centred coordinates ρ_w^(t) = c_w^(t) − μ_C^(t).
This script *decomposes* that motion into the four era-to-era jumps
‖Δρ_w^(t)‖ = ‖ρ_w^(t) − ρ_w^(t-1)‖, exposing whether a high-orbital
word travels in one big jump or accumulates motion across all transitions.

Inputs (already on disk — no cluster work):
    centroids_epochs.parquet               (targets, mean centroids)
    centroids_epochs_controls.parquet
    centroids_epochs_controls_theo.parquet

Outputs:
    epochs/output/orbital_per_transition.csv
        word, src, dst, delta_rho_norm, raw_delta_norm,
        rho_src_norm, rho_dst_norm, cos_rho_src_dst
    epochs/output/orbital_per_transition_wide.csv  (one row per word; 4 cols)
    images/orbital_per_transition.html              (heatmap)

Usage:
    python epochs/orbital_per_transition.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd

from config import EPOCHS, EPOCHS_OUTPUT_DIR

# ── embedder-ablation tag (centroids parquet suffix) ───────────
_CENTROIDS_TAG = next(
    (a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--centroids-tag=")),
    "",
).strip()
_CTAG = f"__{_CENTROIDS_TAG}" if _CENTROIDS_TAG else ""

TARGETS_PQ = os.path.join(EPOCHS_OUTPUT_DIR, f"centroids_epochs{_CTAG}.parquet")
CTRL_CONCRETE_PQ = os.path.join(
    EPOCHS_OUTPUT_DIR, f"centroids_epochs_controls{_CTAG}.parquet"
)
CTRL_THEO_PQ = os.path.join(
    EPOCHS_OUTPUT_DIR, f"centroids_epochs_controls_theo{_CTAG}.parquet"
)
OUT_LONG = os.path.join(
    EPOCHS_OUTPUT_DIR, f"orbital_per_transition{_CTAG}.csv"
)
OUT_WIDE = os.path.join(
    EPOCHS_OUTPUT_DIR, f"orbital_per_transition_wide{_CTAG}.csv"
)
OUT_HTML = os.path.join(os.path.dirname(__file__), "..", "images",
                        f"orbital_per_transition{_CTAG}.html")

EPOCH_NAMES = list(EPOCHS.keys())
TRANSITIONS = list(zip(EPOCH_NAMES[:-1], EPOCH_NAMES[1:]))


def _load(path: str) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df = df.copy()
    df["centroid"] = df["centroid"].apply(lambda v: np.asarray(v, dtype=np.float32))
    return df


def _stack(df: pd.DataFrame, epoch: str) -> tuple[list[str], np.ndarray]:
    sub = df[df["epoch"] == epoch].set_index("word")["centroid"]
    words = sorted(sub.index.tolist())
    if not words:
        return [], np.zeros((0, 0))
    return words, np.stack([sub[w] for w in words])


def main():
    print("1. Loading centroids…")
    targets = _load(TARGETS_PQ)
    pooled = pd.concat(
        [_load(CTRL_CONCRETE_PQ), _load(CTRL_THEO_PQ)], ignore_index=True
    ).drop_duplicates(subset=["word", "epoch"])

    # control mean per era μ_C^(t)
    print("2. Computing pooled control means per era…")
    mu_C = {}
    for ep in EPOCH_NAMES:
        _, M = _stack(pooled, ep)
        if len(M):
            mu_C[ep] = M.mean(axis=0)
            print(f"   {ep}: n_controls={len(M)}  ‖μ_C‖={np.linalg.norm(mu_C[ep]):.4f}")

    # target ρ per era
    print("\n3. Computing target ρ_w^(t) = c_w^(t) − μ_C^(t)…")
    rho = {}  # (word, epoch) -> vector
    for ep in EPOCH_NAMES:
        if ep not in mu_C:
            continue
        sub = targets[targets["epoch"] == ep]
        for _, r in sub.iterrows():
            rho[(r["word"], ep)] = r["centroid"] - mu_C[ep]

    # per-transition Δρ
    print("\n4. Per-transition Δρ_w^(t)…")
    rows = []
    for src, dst in TRANSITIONS:
        for w in sorted(targets["word"].unique()):
            r0 = rho.get((w, src))
            r1 = rho.get((w, dst))
            if r0 is None or r1 is None:
                continue
            d = r1 - r0
            r0n = float(np.linalg.norm(r0))
            r1n = float(np.linalg.norm(r1))
            cos = float(np.dot(r0, r1) / (r0n * r1n)) if r0n > 0 and r1n > 0 else 0.0
            # raw delta: c_w^(t) − c_w^(t-1) (no control re-centring)
            c0 = targets.loc[(targets["word"] == w) & (targets["epoch"] == src),
                             "centroid"].iloc[0]
            c1 = targets.loc[(targets["word"] == w) & (targets["epoch"] == dst),
                             "centroid"].iloc[0]
            rows.append({
                "word": w,
                "src": src,
                "dst": dst,
                "transition": f"{src}→{dst}",
                "delta_rho_norm": float(np.linalg.norm(d)),
                "raw_delta_norm": float(np.linalg.norm(c1 - c0)),
                "rho_src_norm": r0n,
                "rho_dst_norm": r1n,
                "cos_rho_src_dst": cos,
            })

    long = pd.DataFrame(rows)
    long.to_csv(OUT_LONG, index=False)
    print(f"   wrote {OUT_LONG}  ({len(long)} rows)")

    # wide pivot: one row per word, 4 columns of Δρ norms + summary
    wide = long.pivot_table(index="word", columns="transition",
                            values="delta_rho_norm").reset_index()
    transition_cols = [f"{s}→{d}" for s, d in TRANSITIONS
                       if f"{s}→{d}" in wide.columns]
    wide = wide[["word"] + transition_cols]

    # path length, dominant transition, max share
    arr = wide[transition_cols].to_numpy()
    wide["path_length"] = arr.sum(axis=1)
    dom_idx = np.nanargmax(arr, axis=1)
    wide["dominant_transition"] = [transition_cols[i] for i in dom_idx]
    wide["dominant_share"] = arr[np.arange(len(arr)), dom_idx] / wide["path_length"]
    wide["max_jump"] = arr[np.arange(len(arr)), dom_idx]
    wide.to_csv(OUT_WIDE, index=False)
    print(f"   wrote {OUT_WIDE}  ({len(wide)} words)")

    # ── summary ──
    print("\n── per-transition Δρ summary ──")
    print(long.groupby("transition")["delta_rho_norm"].describe()[
        ["count", "mean", "50%", "max"]].to_string())

    print("\n── top 15 by path length ──")
    print(wide.sort_values("path_length", ascending=False)
              .head(15).to_string(index=False))

    print("\n── top 15 by max single-transition jump ──")
    print(wide.sort_values("max_jump", ascending=False)
              .head(15)[["word", "max_jump", "dominant_transition",
                         "dominant_share", "path_length"]].to_string(index=False))

    # ── heatmap ──
    print("\n5. Building heatmap…")
    try:
        import plotly.graph_objects as go
        # rows: top 25 by path_length
        top = wide.sort_values("path_length", ascending=False).head(25)
        z = top[transition_cols].to_numpy()
        fig = go.Figure(data=go.Heatmap(
            z=z, x=transition_cols, y=top["word"].tolist(),
            colorscale="Viridis",
            colorbar=dict(title="‖Δρ‖"),
            hovertemplate="%{y}<br>%{x}<br>‖Δρ‖=%{z:.3f}<extra></extra>",
        ))
        fig.update_layout(
            title="Per-transition orbital displacement ‖Δρ_w^(t)‖ "
                  "(top 25 by total path length)",
            xaxis_title="transition",
            yaxis_title="word",
            yaxis=dict(autorange="reversed"),
            template="plotly_white",
            height=720,
        )
        os.makedirs(os.path.dirname(OUT_HTML), exist_ok=True)
        fig.write_html(OUT_HTML, include_plotlyjs="cdn")
        print(f"   wrote {OUT_HTML}")
    except ImportError:
        print("   plotly not available — skipping heatmap")


if __name__ == "__main__":
    main()
