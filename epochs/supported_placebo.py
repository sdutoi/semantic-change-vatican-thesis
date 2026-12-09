"""Placebo rate of the supported tier (no new run; stored files of the production run only).

A flag is a residual above the actual-size floor.  A supported flag is also above the floor
rebuilt at the word's own thinner cell (stress_kfloor.py).  The placebo audit
(stress_placebo_controls.py) scores every control as a left-out word against the actual-size
floor only.  Here the same left-out residuals are also set against the matched floor at the
control's own thinner cell, with the interpolation of stress_kfloor.py (linear in 1/K, clipped
to the grid ends).  That gives the share of control tests that would be a supported flag.

Caveat: the matched floors were built from every control, the tested one included (25 of the
several thousand draws at each K are its own).  The actual-size floor is leave-one-out.

It then sets the targets' flags against what the control rates give, by transition and at the
targets' own cell sizes (full = at the cap, mid = at least half the cap, thin = below that).

Usage:
    python epochs/supported_placebo.py                    # calendar run, cap 50
    python epochs/supported_placebo.py epochs_v2/popes 25 # run by reign, cap 25
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

HERE = os.path.dirname(os.path.abspath(__file__))
LAST = ("2013_2024", "2025_2026")          # the Leo XIV transition, reported apart in the calendar run


def cell_sizes(run):
    n = {}
    for f in ("definitions_epochs_controls.csv", "definitions_epochs_controls_theo.csv"):
        d = pd.read_csv(os.path.join(run, f))
        d = d[~d.definition_clean.astype(str).str.startswith("ERROR")].dropna(subset=["definition_clean"])
        for k, v in d.groupby(["word", "epoch"]).size().items():
            n.setdefault(k, int(v))
    return n


def floor_at(grid, k_eff):
    ks = sorted(grid)
    if k_eff <= ks[0]:
        return grid[ks[0]]
    if k_eff >= ks[-1]:
        return grid[ks[-1]]
    return float(np.interp(1.0 / k_eff, [1.0 / k for k in reversed(ks)], [grid[k] for k in reversed(ks)]))


def control_tests(run):
    """Every left-out control test of a run, with its thinner cell, the matched floor there, and both tiers."""
    pl = pd.read_csv(os.path.join(run, "stress_placebo_controls.csv"))
    fl = pd.read_csv(os.path.join(run, "stress_kfloor_floors.csv"))
    fl = fl[fl.K != "full"]
    grids = {(s, d): {int(k): v for k, v in zip(g.K, g.floor_q95)} for (s, d), g in fl.groupby(["src", "dst"])}
    n = cell_sizes(run)
    pl["k_eff"] = [min(n[(w, s)], n[(w, d)]) for w, s, d in zip(pl.word, pl.src, pl.dst)]
    pl["floor_matched"] = [floor_at(grids[(s, d)], k) for s, d, k in zip(pl.src, pl.dst, pl.k_eff)]
    pl["flag"] = pl.flagged_M_iso.astype(bool)
    pl["supported"] = pl.flag & (pl.resid_M_iso_loo > pl.floor_matched)
    return pl


def main():
    RUN = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "epochs_v2", "k50")
    CAP = int(sys.argv[2]) if len(sys.argv) > 2 else 50
    pl = control_tests(RUN)
    pl["thin"] = pl.k_eff < CAP

    print(f"run: {os.path.relpath(RUN)}")
    print(f"control tests {len(pl)}, flagged {int(pl.flag.sum())} ({pl.flag.mean():.2%}), "
          f"supported {int(pl.supported.sum())} ({pl.supported.mean():.2%})")
    by = pl.groupby(["src", "dst"], sort=False).agg(tests=("flag", "size"), flagged=("flag", "sum"),
                                                     supported=("supported", "sum"), thin=("thin", "sum"))
    by["flag_rate"] = (by.flagged / by.tests).round(4)
    by["supp_rate"] = (by.supported / by.tests).round(4)
    print(by.to_string())
    for name, g in (("full cells", pl[~pl.thin]), ("a cell below the cap", pl[pl.thin])):
        print(f"{name}: tests {len(g)}, flagged {int(g.flag.sum())} ({g.flag.mean():.2%}), "
              f"supported {int(g.supported.sum())} ({g.supported.mean():.2%})")

    # what chance gives for the targets, from the control rates
    kf_path = os.path.join(RUN, "stress_kfloor.csv")
    if os.path.exists(kf_path):
        kf = pd.read_csv(kf_path)
        is_k50 = (kf.src == LAST[0]).any() and (kf.dst == LAST[1]).any() and "1800_1890" in set(kf.src)
        head = kf[~((kf.src == LAST[0]) & (kf.dst == LAST[1]))] if is_k50 else kf
        plh = pl[~((pl.src == LAST[0]) & (pl.dst == LAST[1]))] if is_k50 else pl
        t_flag = head.sig_full_floor.astype(bool)
        t_supp = t_flag & head.sig_matched_floor.astype(bool)
        print(f"\ntargets{' (four calendar transitions)' if is_k50 else ''}: tests {len(head)}, words {head.word.nunique()}, "
              f"flags {int(t_flag.sum())} on {head[t_flag].word.nunique()} words, "
              f"supported {int(t_supp.sum())} on {head[t_supp].word.nunique()} words")
        p_f, p_s = plh.flag.mean(), plh.supported.mean()
        print(f"control rates on the same transitions: flag {p_f:.2%}, supported {p_s:.2%}")
        print(f"chance, flags: {p_f * len(head):.1f}; supported flags: {p_s * len(head):.1f}")
        # words: one minus the product over each word's own transitions
        per_tr = plh.groupby(["src", "dst"]).agg(pf=("flag", "mean"), ps=("supported", "mean"))
        exp_f = exp_s = 0.0
        for w, g in head.groupby("word"):
            qf = qs = 1.0
            for s, d in zip(g.src, g.dst):
                qf *= 1 - per_tr.loc[(s, d), "pf"]
                qs *= 1 - per_tr.loc[(s, d), "ps"]
            exp_f += 1 - qf
            exp_s += 1 - qs
        print(f"chance, words with a flag: {exp_f:.1f}; words with a supported flag: {exp_s:.1f}")
        # the same with the supported rate taken at the targets' cell sizes (full or thin)
        rate = plh.groupby("thin").supported.mean()
        thin_t = head.k_eff < CAP
        exp = float((thin_t.map(rate)).sum())
        print(f"supported rate by cell size on controls: full {rate.get(False, float('nan')):.2%}, thin {rate.get(True, float('nan')):.2%}; "
              f"target tests thin: {int(thin_t.sum())} of {len(head)}; chance for supported flags at the targets' sizes: {exp:.1f}")
        cw = plh.groupby("word").agg(any_flag=("flag", "any"), any_supp=("supported", "any"))
        print(f"control words with a flag on any of these transitions: {int(cw.any_flag.sum())} of {len(cw)} ({cw.any_flag.mean():.1%}); "
              f"with a supported one: {int(cw.any_supp.sum())} of {len(cw)} ({cw.any_supp.mean():.1%})")

        # by transition, and at the targets' own cell sizes
        def cls(k):
            return "full" if k >= CAP else ("mid" if k >= CAP // 2 else "thin")
        plh = plh.assign(cls=plh.k_eff.map(cls))
        head = head.assign(cls=head.k_eff.map(cls), flag=t_flag, supp=t_supp)
        print("\ncontrols by cell size:")
        print(plh.groupby("cls").agg(tests=("flag", "size"), flagged=("flag", "sum"), supported=("supported", "sum"),
                                     flag_rate=("flag", "mean"), supp_rate=("supported", "mean")).round(4).to_string())
        print("targets by cell size:")
        print(head.groupby("cls").agg(tests=("flag", "size"), flags=("flag", "sum"), supported=("supp", "sum")).to_string())
        rows = []
        for (s_, d_), g in head.groupby(["src", "dst"], sort=False):
            c = plh[(plh.src == s_) & (plh.dst == d_)]
            rows.append(dict(transition=f"{s_} -> {d_}", target_tests=len(g), flags=int(g.flag.sum()),
                             chance_flags=round(c.flag.mean() * len(g), 1), supported=int(g.supp.sum()),
                             chance_supported=round(c.supported.mean() * len(g), 1),
                             control_tests=len(c), control_supported=int(c.supported.sum()),
                             fisher_p=round(fisher_exact([[int(g.supp.sum()), len(g) - int(g.supp.sum())],
                                                          [int(c.supported.sum()), len(c) - int(c.supported.sum())]],
                                                         alternative="greater")[1], 3)))
        print("\nby transition (chance = control rate on that transition times the target tests; fisher_p = one-sided "
              "Fisher test, supported targets against supported controls):")
        print(pd.DataFrame(rows).to_string(index=False))
        r = plh.groupby("cls").agg(pf=("flag", "mean"), ps=("supported", "mean"))
        ef = sum(r.loc[c, "pf"] for c in head.cls)
        es = sum(r.loc[c, "ps"] for c in head.cls)
        print(f"chance at the targets' cell sizes: flags {ef:.1f} (observed {int(t_flag.sum())}), "
              f"supported {es:.1f} (observed {int(t_supp.sum())})")


if __name__ == "__main__":
    main()
