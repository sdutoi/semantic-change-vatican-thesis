"""
epochs / Per-pontificate figures.
=================================

Reads epochs_v2/popes/stress_kfloor<suffix>.csv (output of stress_kfloor.py)
and writes

    docs/images/fig_pope_flags_by_transition.png
        flags per transition on the plain floor (controls at full K) vs the
        K-matched floor
    docs/images/fig_pope_supported_flags.png
        word x transition grid of the flags that survive the matched floor

A "surviving" flag = flagged on the plain floor AND still above the floor
rebuilt at the cell's own size (sig_full_floor & sig_matched_floor).

Usage:
    python epochs/make_pope_figures.py                 # pooled controls (no suffix)
    python epochs/make_pope_figures.py --suffix=_concrete
"""

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SUFFIX = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--suffix=")), "")
IN = os.path.join(ROOT, "epochs_v2", "popes", f"stress_kfloor{SUFFIX}.csv")
OUT_DIR = os.path.join(ROOT, "docs", "images")

LABELS = {
    "1939_pius_xii": "Pius XII", "1958_john_xxiii": "John XXIII", "1963_paul_vi": "Paul VI",
    "1978_john_paul_ii": "John Paul II", "2005_benedict_xvi": "Benedict XVI",
    "2013_francis": "Francis", "2025_leo_xiv": "Leo XIV",
}
SHORT = dict(LABELS, **{"1978_john_paul_ii": "JP II", "2005_benedict_xvi": "Benedict"})

plt.rcParams.update({"font.family": "serif", "font.size": 11})

k = pd.read_csv(IN)
order = sorted(k["src"].unique())
dst_of = k.drop_duplicates("src").set_index("src")["dst"].to_dict()
k["survives"] = k["sig_full_floor"] & k["sig_matched_floor"]

# ── figure 1: flags per transition ──────────────────────────────
# a flag is decided by the fit (timeline_residual_epochs.csv), as in the tables; the matched-size script
# recomputes the floor and differs on one boundary word
res = pd.read_csv(os.path.join(ROOT, "epochs_v2", "popes", f"timeline_residual_epochs{SUFFIX}.csv"))
full = res.groupby("src")["sig_M_iso"].sum().reindex(order)
chance = 0.05 * res.groupby("src").size().reindex(order)
surv = k.groupby("src")["survives"].sum().reindex(order)
fig, ax = plt.subplots(figsize=(10, 4.2))
x = range(len(order))
w = 0.38
b1 = ax.bar([i - w / 2 for i in x], full.values, w, color="#bfb8ae", label=r"flag ($\tau_t$, controls at actual size)")
b2 = ax.bar([i + w / 2 for i in x], surv.values, w, color="#3b4a5e", label=r"supported ($\tau_t$ and $\tau_t(k_{\min})$)")
for bars, color in [(b1, "#6b6b6b"), (b2, "#222222")]:
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.3, f"{int(b.get_height())}",
                ha="center", va="bottom", fontsize=10, color=color)
for i, c in zip(x, chance.values):
    ax.plot([i - w, i], [c, c], color="#b03a2e", lw=1.4, label="5% of the words tested" if i == 0 else None)
ax.set_xticks(list(x))
ax.set_xticklabels([f"{LABELS[s]}\n→ {LABELS[dst_of[s]]}" for s in order])
ax.set_ylabel("Target words flagged")
ax.set_ylim(0, max(full.max(), 1) * 1.15)
ax.legend(frameon=False, loc="upper right")
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
fig.tight_layout()
p1 = os.path.join(OUT_DIR, "fig_pope_flags_by_transition.png")
fig.savefig(p1, dpi=160)
print(f"wrote {p1}  ({int(full.sum())} flags -> {int(surv.sum())} survive)")

# ── figure 2: surviving flags grid ──────────────────────────────
s = k[k["survives"]].copy()
s["col"] = s["src"].map({t: i for i, t in enumerate(order)})
first = s.groupby("word")["col"].min()
words = sorted(first.index, key=lambda w_: (first[w_], w_))
fig, ax = plt.subplots(figsize=(10, 0.3 * len(words) + 1.2))
for yi, w_ in enumerate(words):
    for c in s[s["word"] == w_]["col"]:
        ax.add_patch(plt.Rectangle((c, yi - 0.45), 1, 0.9, color="black"))
ax.set_xlim(0, len(order))
ax.set_ylim(len(words) - 0.5, -0.5)
ax.set_yticks(range(len(words)))
ax.set_yticklabels(words)
ax.set_xticks([i + 0.5 for i in range(len(order))])
ax.set_xticklabels([f"{SHORT[t]}\n→ {SHORT[dst_of[t]]}" for t in order], fontsize=9.5)
ax.tick_params(axis="x", length=0)
for side in ("top", "right", "bottom"):
    ax.spines[side].set_visible(False)
fig.tight_layout()
p2 = os.path.join(OUT_DIR, "fig_pope_supported_flags.png")
fig.savefig(p2, dpi=160)
print(f"wrote {p2}  ({len(words)} words)")
