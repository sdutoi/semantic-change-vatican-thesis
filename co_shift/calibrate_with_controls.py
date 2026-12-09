"""
co_shift / calibrate_with_controls.py
======================================
Compare SAMD significance & co-shift signal between curated target words
and the control-word null list.

Inputs (relative to repo root):
    epochs/output/timeline_samd_epochs.csv          (targets)
    epochs/output/timeline_samd_epochs_controls.csv (controls)

Outputs (epochs/output/co_shift/):
    calibration_summary.txt
    calibration_samd_distribution.html
"""

import os, sys
import numpy as np
import pandas as pd
import plotly.graph_objects as go

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
EPOCH_OUT = os.path.join(ROOT, "epochs", "output")
OUT_DIR = os.path.join(EPOCH_OUT, "co_shift")
os.makedirs(OUT_DIR, exist_ok=True)

T = pd.read_csv(os.path.join(EPOCH_OUT, "timeline_samd_epochs.csv"))
C = pd.read_csv(os.path.join(EPOCH_OUT, "timeline_samd_epochs_controls.csv"))

# Drop self-baseline rows (samd==0, p_raw==1.0)
T = T[T["epoch"] != T["baseline"]].copy()
C = C[C["epoch"] != C["baseline"]].copy()


def block(df, label):
    n_tests = len(df)
    n_words = df["word"].nunique()
    sig_raw = int((df["p_raw"] < 0.05).sum())
    sig_adj = int((df["significant"] == True).sum())
    any_sig = int(df.groupby("word")["significant"].any().sum())
    return (
        f"{label}\n"
        f"  words           : {n_words}\n"
        f"  (word,epoch)    : {n_tests}\n"
        f"  p_raw < .05     : {sig_raw} ({100*sig_raw/n_tests:.1f}%)\n"
        f"  BH-FDR sig      : {sig_adj} ({100*sig_adj/n_tests:.1f}%)\n"
        f"  any-epoch sig   : {any_sig}/{n_words} ({100*any_sig/n_words:.1f}%)\n"
        f"  mean SAMD       : {df['samd'].mean():.4f}\n"
        f"  median SAMD     : {df['samd'].median():.4f}\n"
    )


# -- Empirical null thresholds from controls --
ctrl_q90 = C["samd"].quantile(0.90)
ctrl_q95 = C["samd"].quantile(0.95)
ctrl_q99 = C["samd"].quantile(0.99)

# Re-flag targets using the control distribution as null
T["above_ctrl_q95"] = T["samd"] > ctrl_q95
T["above_ctrl_q99"] = T["samd"] > ctrl_q99

# Per-epoch comparison
per_epoch = (
    pd.concat([
        T.assign(set="targets"),
        C.assign(set="controls"),
    ])
    .groupby(["set", "epoch"])
    .agg(n=("samd", "size"),
         mean_samd=("samd", "mean"),
         median_samd=("samd", "median"),
         pct_BH_sig=("significant", lambda s: 100 * s.mean()))
    .round(3)
    .reset_index()
)

summary = (
    "=" * 60 + "\n"
    "CONTROL-WORD CALIBRATION FOR SAMD + t-stat (Italian epochs)\n"
    + "=" * 60 + "\n\n"
    + block(T, "TARGETS  (curated list)")
    + "\n"
    + block(C, "CONTROLS (concrete nouns / temporal terms)")
    + "\n"
    + "Control SAMD percentiles (empirical null):\n"
    + f"  q50={C['samd'].quantile(.5):.3f}  q90={ctrl_q90:.3f}  "
      f"q95={ctrl_q95:.3f}  q99={ctrl_q99:.3f}\n\n"
    + "Targets re-thresholded against control null:\n"
    + f"  above ctrl-95th pct: {int(T['above_ctrl_q95'].sum())}/{len(T)} "
      f"({100*T['above_ctrl_q95'].mean():.1f}%)\n"
    + f"  above ctrl-99th pct: {int(T['above_ctrl_q99'].sum())}/{len(T)} "
      f"({100*T['above_ctrl_q99'].mean():.1f}%)\n\n"
    + "Per-epoch (% BH-sig):\n"
    + per_epoch.pivot(index="epoch", columns="set", values="pct_BH_sig").to_string()
    + "\n\nPer-epoch mean SAMD:\n"
    + per_epoch.pivot(index="epoch", columns="set", values="mean_samd").to_string()
    + "\n"
)

print(summary)
with open(os.path.join(OUT_DIR, "calibration_summary.txt"), "w") as f:
    f.write(summary)


# -- Plot: SAMD distribution targets vs controls (overlaid by epoch) --
fig = go.Figure()
for label, df, color in [("targets", T, "#d62728"), ("controls", C, "#1f77b4")]:
    fig.add_trace(go.Box(
        y=df["samd"], x=df["epoch"],
        name=label, marker_color=color, boxmean=True,
    ))
# control 95th pct as horizontal line
fig.add_hline(y=ctrl_q95, line_dash="dash", line_color="#1f77b4",
              annotation_text=f"control q95 = {ctrl_q95:.3f}",
              annotation_position="top right")
fig.update_layout(
    boxmode="group",
    title="SAMD distribution per epoch — targets vs controls",
    yaxis_title="SAMD",
    xaxis_title="epoch (vs baseline 1800–1890)",
    template="plotly_white",
    height=520,
)
out_html = os.path.join(OUT_DIR, "calibration_samd_distribution.html")
fig.write_html(out_html)
print(f"\nWrote: {out_html}")

# Save re-thresholded target table
T[["word", "epoch", "samd", "p_adj", "significant",
   "above_ctrl_q95", "above_ctrl_q99"]].to_csv(
    os.path.join(OUT_DIR, "targets_vs_control_null.csv"), index=False)
print(f"Wrote: {os.path.join(OUT_DIR, 'targets_vs_control_null.csv')}")
