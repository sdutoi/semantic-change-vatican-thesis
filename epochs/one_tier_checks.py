"""Counts for the one-tier wording of 7 Dec: a flag is a residual above both floors (the old "supported flag"),
a candidate is above the first floor only. Stored files of epochs_v2/k50 only, nothing is recomputed.

    python epochs/one_tier_checks.py

Prints: flags and candidates per calendar transition and in words; the cell sizes of both; how the 34 flags fare
under resampled control lists (floor_precision_flags.csv), on the concrete list alone
(timeline_residual_epochs_concrete.csv), without the map (sig_M0) and in the shuffle test
(stress_permutation_null.csv); and the flagged left-out controls that are theological words.
"""
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_thesis_assets as m  # noqa: E402
import supported_placebo as sp  # noqa: E402

R = os.path.join(HERE, "..", "epochs_v2", "k50")


def main():
    res = m.miso_flags(pd.read_csv(f"{R}/timeline_residual_epochs.csv"))
    kf = pd.read_csv(f"{R}/stress_kfloor.csv")
    kf["supp"] = m.supported(kf)
    d = res.merge(kf[["word", "src", "dst", "supp", "k_eff"]], on=["word", "src", "dst"], how="left")
    d["flag"] = d.supp.fillna(False) & d.sig_M_iso
    d["cand"] = d.sig_M_iso & ~d.flag
    order = list(dict.fromkeys(res.src))
    cal = d[d.src.isin(order[:4])]
    fw, cw = set(cal[cal.flag].word), set(cal[cal.cand].word)
    print(f"four calendar transitions: above the first floor {int(cal.sig_M_iso.sum())}, flags {int(cal.flag.sum())} "
          f"on {len(fw)} words, candidates {int(cal.cand.sum())} on {len(cw)} words; candidate only {len(cw - fw)} words; "
          f"flagged on one transition and candidate on another: {sorted(cw & fw)}")
    print(d.groupby("src")[["sig_M_iso", "flag", "cand"]].sum().loc[order].to_string())
    c = cal[cal.cand]
    print(f"candidates: thinner cell median {c.k_eff.median():.0f}, under 25 in {(c.k_eff < 25).mean():.0%}, max {c.k_eff.max()}")
    f = cal[cal.flag]
    print(f"flags: thinner cell min {f.k_eff.min()}, at 50 in {int((f.k_eff == 50).sum())}, under 25 in {int((f.k_eff < 25).sum())}")

    fp = pd.read_csv(f"{R}/floor_precision_flags.csv")[["word", "src", "flag_freq", "se_above_floor"]]
    g = fp.merge(cal.loc[cal.flag, ["word", "src"]], on=["word", "src"])
    print(f"resampled control lists: of the {len(g)} flags, above the floor in every subset {int((g.flag_freq == 1).sum())}, "
          f"lowest share {g.flag_freq.min():.3f}; within one standard error of the floor: {sorted(g[g.se_above_floor < 1].word)}")

    rc = m.miso_flags(pd.read_csv(f"{R}/timeline_residual_epochs_concrete.csv"))
    x = cal.merge(rc[["word", "src", "sig_M_iso", "resid_M_iso", "ctrl_q95_M_iso"]].rename(
        columns={"sig_M_iso": "sig_c", "resid_M_iso": "r_c", "ctrl_q95_M_iso": "q_c"}), on=["word", "src"])
    lost = x[x.flag & ~x.sig_c]
    print(f"concrete list alone: {int(x[x.flag].sig_c.sum())} of {int(x.flag.sum())} flags above its floor; the others miss it by "
          + ", ".join(f"{w} {q - r:.4f}" for w, r, q in zip(lost.word, lost.r_c, lost.q_c)))
    print(f"no map: {int(f.sig_M0.sum())} of {len(f)} flags above the M0 floor, on {len(set(f[f.sig_M0].word))} words; "
          f"flagged words never above the M0 floor: {sorted(fw - set(cal[cal.sig_M0].word))}")

    pm = pd.read_csv(f"{R}/stress_permutation_null.csv")
    pm["ok"] = pm.p_perm_M_iso < 0.05
    y = cal.merge(pm[["word", "src", "ok"]], on=["word", "src"])
    print(f"shuffle test: {len(y)} pairs, {int(y.ok.sum())} pass; flags {int(y[y.flag].ok.sum())} of {int(y.flag.sum())}; "
          f"candidates {int(y[y.cand].ok.sum())} of {int(y.cand.sum())}; under the first floor {int(y[~y.sig_M_iso].ok.sum())}")
    fail = y[y.cand & ~y.ok].merge(kf[["word", "src", "k_eff"]], on=["word", "src"], suffixes=("", "_k"))
    print(f"candidates that fail: thinner cell {fail.k_eff.min()} to {fail.k_eff.max()}, median {fail.k_eff.median():.0f}")
    e6 = d[d.src == order[4]].merge(pm[["word", "src", "ok"]], on=["word", "src"], how="left")
    print(f"last transition: flags {sorted(e6[e6.flag].word)}, candidates {sorted(e6[e6.cand].word)}, "
          f"thinner cells of candidates {e6[e6.cand].k_eff.min()} to {e6[e6.cand].k_eff.max()}, "
          f"above the first floor and passing the shuffle test {sorted(e6[e6.sig_M_iso & (e6.ok == True)].word)}")

    ct = sp.control_tests(R)
    theo = set(pd.read_csv(f"{R}/definitions_epochs_controls_theo.csv").word)
    t = ct[ct.word.isin(theo)]
    print(f"left-out theological controls: above the first floor {t[t.flag][['word', 'src']].values.tolist()}, "
          f"flagged {t[t.supported][['word', 'src']].values.tolist()}")
    cal_ct = ct[ct.src.isin(order[:4])]
    w = cal_ct.groupby("word").supported.any()
    print(f"control words flagged on at least one of the four calendar transitions: {int(w.sum())} of {len(w)} ({w.mean():.1%})")


if __name__ == "__main__":
    main()
