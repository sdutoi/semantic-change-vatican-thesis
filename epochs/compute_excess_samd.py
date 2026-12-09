"""
Compute control-baseline-corrected sAMD ("excess sAMD") for IT epoch timelines.

Rationale: even concrete, semantically stable controls (acqua, bocca, albero, …)
register-drift in the papal corpus from doctrinal/legalistic Italian (1800s) to
pastoral/colloquial Italian (post-Vatican II). This drift surfaces in the GPT-
generated definitions and inflates raw sAMD significance for every word.

For each (baseline, epoch) pair, this script computes the control sAMD
distribution and reports for each target row:
  * `control_mean`  — mean control sAMD at this (baseline, epoch)
  * `control_p95`   — empirical 95th percentile of control sAMD
  * `n_controls`    — number of controls contributing to this estimate
  * `excess_samd`   — target sAMD − control_mean
  * `sig_excess`    — target sAMD strictly above control_p95 (per-pair noise floor)

A target with `significant=True` (raw FDR) but `sig_excess=False` is one whose
"semantic shift" is consistent with the corpus-wide register drift and does not
warrant a sense-change interpretation.

Inputs (relative to repo root):
    epochs/output/timeline_samd_epochs.csv                (targets)
    epochs/output/timeline_samd_epochs_controls.csv       (concrete-noun controls)
    epochs/output/timeline_samd_epochs_controls_theo.csv  (theological-invariant controls)

Output (default, concrete controls):
    epochs/output/timeline_samd_epochs_excess.csv

Output (--controls=theo):
    epochs/output/timeline_samd_epochs_excess_theo.csv

Output (--controls=pooled):
    epochs/output/timeline_samd_epochs_excess_pooled.csv

Pass --controls=theo to use the theological-invariant control list as the
noise-floor source instead of the concrete-noun list. This gives a noise floor calibrated *inside the religious
register* rather than over everyday Italian.

Pass --controls=pooled to use the union of the concrete and theological
control lists (72 anchors) as a single register-mixed noise floor. This
is the defensible "merge, don't filter" alternative to score-based control
selection: both sub-lists are constructed by a priori rules, so pooling
them keeps the null distribution unbiased while halving its standard error.
"""

import os
import sys
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ── control-source selector ──────────────────────────────
_CONTROLS_FLAG = next(
    (a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--controls=")),
    "concrete",
).lower()
if _CONTROLS_FLAG not in {"concrete", "theo", "pooled"}:
    raise SystemExit(
        f"Unknown --controls value '{_CONTROLS_FLAG}'. "
        "Use 'concrete', 'theo', or 'pooled'."
    )

_OUT_SUFFIX_MAP = {"concrete": "", "theo": "_theo", "pooled": "_pooled"}
_OUT_SUFFIX = _OUT_SUFFIX_MAP[_CONTROLS_FLAG]

TARGETS_CSV = os.path.join(ROOT, "epochs/output/timeline_samd_epochs.csv")
CONTROLS_CONCRETE_CSV = os.path.join(
    ROOT, "epochs/output/timeline_samd_epochs_controls.csv"
)
CONTROLS_THEO_CSV = os.path.join(
    ROOT, "epochs/output/timeline_samd_epochs_controls_theo.csv"
)
OUT_CSV = os.path.join(
    ROOT, f"epochs/output/timeline_samd_epochs_excess{_OUT_SUFFIX}.csv"
)

PERCENTILE = 95.0  # empirical noise-floor percentile


def control_distribution(controls: pd.DataFrame) -> pd.DataFrame:
    """Per (baseline, epoch) summary of the control sAMD distribution.
    Drops rows where epoch == baseline (self-comparison sAMD = 0)."""
    df = controls.dropna(subset=["samd"]).copy()
    df = df[df["epoch"] != df["baseline"]]
    g = df.groupby(["baseline", "epoch"])["samd"]
    out = g.agg(
        control_mean="mean",
        control_std="std",
        control_p95=lambda s: float(np.percentile(s, PERCENTILE)),
        n_controls="size",
    ).reset_index()
    return out


def control_distribution_by_epoch(controls: pd.DataFrame) -> pd.DataFrame:
    """Fallback: pool controls by `epoch` only when a target's (baseline, epoch)
    key is unrepresented in the control set."""
    df = controls.dropna(subset=["samd"]).copy()
    df = df[df["epoch"] != df["baseline"]]
    g = df.groupby(["epoch"])["samd"]
    out = g.agg(
        control_mean_fb="mean",
        control_std_fb="std",
        control_p95_fb=lambda s: float(np.percentile(s, PERCENTILE)),
        n_controls_fb="size",
    ).reset_index()
    return out


def _load_controls(flag: str) -> pd.DataFrame:
    if flag == "concrete":
        return pd.read_csv(CONTROLS_CONCRETE_CSV)
    if flag == "theo":
        return pd.read_csv(CONTROLS_THEO_CSV)
    # pooled: concatenate both, drop any duplicate (word, baseline, epoch) rows
    a = pd.read_csv(CONTROLS_CONCRETE_CSV)
    b = pd.read_csv(CONTROLS_THEO_CSV)
    pooled = pd.concat([a, b], ignore_index=True)
    pooled = pooled.drop_duplicates(subset=["word", "baseline", "epoch"])
    return pooled


def main():
    targets = pd.read_csv(TARGETS_CSV)
    controls = _load_controls(_CONTROLS_FLAG)
    print(
        f"Control source: --controls={_CONTROLS_FLAG} "
        f"({controls['word'].nunique()} unique control words, {len(controls)} rows)"
    )

    pair_dist = control_distribution(controls)
    epoch_dist = control_distribution_by_epoch(controls)

    merged = targets.merge(pair_dist, on=["baseline", "epoch"], how="left")
    merged = merged.merge(epoch_dist, on=["epoch"], how="left")

    # If pair-level estimate missing, use epoch-level fallback.
    used_fallback = merged["control_mean"].isna()
    for col in ("control_mean", "control_std", "control_p95", "n_controls"):
        merged[col] = merged[col].fillna(merged[col + "_fb"])
    merged["control_estimate_source"] = np.where(
        used_fallback, "epoch_fallback", "pair"
    )
    merged = merged.drop(
        columns=["control_mean_fb", "control_std_fb", "control_p95_fb", "n_controls_fb"]
    )

    # Excess + tightened significance
    merged["excess_samd"] = merged["samd"] - merged["control_mean"]
    merged["sig_excess"] = (
        merged["samd"].notna()
        & merged["control_p95"].notna()
        & (merged["samd"] > merged["control_p95"])
    )
    # Combine with raw FDR significance for the strictest claim
    merged["sig_strict"] = merged["significant"].fillna(False).astype(bool) & merged[
        "sig_excess"
    ]

    merged.to_csv(OUT_CSV, index=False)

    # Summary
    n_total = len(merged.dropna(subset=["samd"]))
    n_raw = int(merged["significant"].fillna(False).sum())
    n_excess = int(merged["sig_excess"].sum())
    n_strict = int(merged["sig_strict"].sum())

    print(f"Wrote {OUT_CSV}")
    print(f"  rows: {len(merged)}")
    print(f"  comparable (samd not null, epoch != baseline): {n_total}")
    print(f"  raw FDR-significant         : {n_raw} ({n_raw/n_total:.1%})")
    print(f"  excess>control_p95          : {n_excess} ({n_excess/n_total:.1%})")
    print(f"  STRICT (raw AND excess>p95) : {n_strict} ({n_strict/n_total:.1%})")

    # Per-target word: max excess & strictest verdict over all (baseline, epoch).
    by_word = (
        merged.dropna(subset=["samd"])
        .groupby("word")
        .agg(
            max_excess=("excess_samd", "max"),
            any_raw_sig=("significant", lambda s: bool(s.fillna(False).any())),
            any_strict_sig=("sig_strict", "any"),
        )
        .sort_values("max_excess", ascending=False)
    )
    print("\nTop 15 targets by max excess sAMD over control mean:")
    print(by_word.head(15).to_string())
    print("\nTargets that pass strict (raw FDR + excess>control_p95) in any epoch:")
    strict_words = by_word[by_word["any_strict_sig"]].index.tolist()
    print(f"  {len(strict_words)} / {len(by_word)} words")
    print("  " + ", ".join(strict_words[:50]))


if __name__ == "__main__":
    main()
