"""Cross-embedder agreement for M_iso strict survivors.

Joins per-transition M_iso residual CSVs from three embedders
(Qwen3-0.6B baseline, multilingual-e5-large, BGE-M3) and reports
which target words are flagged ``sig_M_iso=True`` under each.

Outputs
-------
- ``epochs/output/cross_embedder_agreement.csv`` — long form, one row per
  (word, transition) with three boolean columns + ``n_agree``.
- ``epochs/output/cross_embedder_agreement_by_word.csv`` — collapsed to
  word level (``sig_<embedder>`` = any-transition strict, ``n_agree`` ∈ {0..3}).
- ``images/embedder_agreement.html`` — Plotly figure (two panels):
    1. bar chart of survivor counts per embedder + agreement tiers
    2. UpSet-style intersection bar
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from config import EPOCHS_OUTPUT_DIR

EMBEDDERS = {
    "qwen3":  os.path.join(EPOCHS_OUTPUT_DIR, "timeline_residual_epochs.csv"),
    "e5":     os.path.join(EPOCHS_OUTPUT_DIR, "timeline_residual_epochs__multilingual-e5-large.csv"),
    "bge-m3": os.path.join(EPOCHS_OUTPUT_DIR, "timeline_residual_epochs__bge-m3.csv"),
}

OUT_LONG    = os.path.join(EPOCHS_OUTPUT_DIR, "cross_embedder_agreement.csv")
OUT_BYWORD  = os.path.join(EPOCHS_OUTPUT_DIR, "cross_embedder_agreement_by_word.csv")
OUT_HTML    = os.path.join(os.path.dirname(__file__), "..", "images",
                           "embedder_agreement.html")


def main() -> None:
    frames = {}
    for name, path in EMBEDDERS.items():
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"{path} missing — run affine_drift.py with "
                f"--centroids-tag={name} first."
            )
        df = pd.read_csv(path)[["word", "src", "dst", "sig_M_iso"]]
        df = df.rename(columns={"sig_M_iso": f"sig_{name}"})
        frames[name] = df

    # ── long: per (word, transition) ─────────────────────────────
    merged = frames["qwen3"].merge(
        frames["e5"], on=["word", "src", "dst"]
    ).merge(
        frames["bge-m3"], on=["word", "src", "dst"]
    )
    sig_cols = [f"sig_{n}" for n in EMBEDDERS]
    merged["n_agree"] = merged[sig_cols].sum(axis=1)
    merged.to_csv(OUT_LONG, index=False)
    print(f"long CSV  → {OUT_LONG}  ({len(merged)} rows)")

    # ── by-word: any-transition strict per embedder ──────────────
    byword = (
        merged.groupby("word")[sig_cols]
        .any()
        .astype(int)
        .reset_index()
    )
    byword["n_agree"] = byword[sig_cols].sum(axis=1)
    byword = byword.sort_values(["n_agree"] + sig_cols, ascending=False)
    byword.to_csv(OUT_BYWORD, index=False)
    print(f"by-word   → {OUT_BYWORD}  ({len(byword)} rows; "
          f"{(byword.n_agree > 0).sum()} survive in ≥1)")

    # ── headline counts ──────────────────────────────────────────
    per_emb = {n: int(byword[f"sig_{n}"].sum()) for n in EMBEDDERS}
    n3 = int((byword.n_agree == 3).sum())
    n2 = int((byword.n_agree == 2).sum())
    n1 = int((byword.n_agree == 1).sum())
    print()
    print(f"  per embedder: {per_emb}")
    print(f"  3/3 (rock-solid):     {n3}")
    print(f"  ≥2/3 (robust):        {n3 + n2}")
    print(f"  ≥1/3 (union):         {n3 + n2 + n1}")

    # ── plot ─────────────────────────────────────────────────────
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=(
            "Per-embedder strict-survivor counts",
            "Agreement tiers (any-transition M_iso strict)",
        ),
        column_widths=[0.45, 0.55],
    )

    embs = list(EMBEDDERS.keys())
    fig.add_trace(
        go.Bar(
            x=embs, y=[per_emb[e] for e in embs],
            text=[per_emb[e] for e in embs], textposition="outside",
            marker_color=["#1f77b4", "#ff7f0e", "#2ca02c"],
            showlegend=False,
        ),
        row=1, col=1,
    )

    tiers = ["1/3 only", "2/3", "3/3"]
    counts = [n1, n2, n3]
    fig.add_trace(
        go.Bar(
            x=tiers, y=counts,
            text=counts, textposition="outside",
            marker_color=["#bbbbbb", "#888888", "#d62728"],
            showlegend=False,
        ),
        row=1, col=2,
    )

    fig.update_layout(
        title="Cross-embedder agreement on M_iso strict survivors "
              "(Qwen3 vs e5-large vs BGE-M3)",
        height=460, template="plotly_white",
    )
    fig.update_yaxes(title_text="# unique words")
    fig.write_html(OUT_HTML)
    print(f"\nplot      → {OUT_HTML}")

    # ── named lists for the slide ────────────────────────────────
    rock = sorted(byword.loc[byword.n_agree == 3, "word"].tolist())
    twoof3 = sorted(byword.loc[byword.n_agree == 2, "word"].tolist())
    print(f"\n3/3 (n={n3}): {rock}")
    print(f"\n2/3 (n={n2}): {twoof3}")


if __name__ == "__main__":
    main()
