"""
How precisely is the control floor known on the production run?

For each of REPS random subsets holding FRAC of the control words (drawn
without replacement, per transition), refit M_iso, rebuild the held-out q95
floor on the subset, and rescore every target. Nothing is regenerated: the
script reads the frozen centroids of the run directory.

Reported, per transition: the floor on all controls, and its spread over the
subsets. Reported, for the four calendar transitions: how often each of the
run's flags (sig_M_iso in timeline_residual_epochs.csv) is flagged again, and
how often each supported flag is.

Run:
    python epochs/floor_precision.py --dir=epochs_v2/k50 --controls=pooled
The excluded controls are read from the run's affine_drift_run_log.json.

A second estimate resamples the held-out control residuals with replacement
(--boot draws) and gives the standard error of the percentile itself.

Outputs (in --dir):
    floor_precision_floors.csv   one row per transition
    floor_precision_flags.csv    one row per target and transition
"""

import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_HERE, ".."))

_DIR = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--dir=")), None)
if _DIR is None:
    raise SystemExit("--dir=<run directory> is required")
if not any(a.startswith("--exclude=") for a in sys.argv[1:]):
    with open(os.path.join(_DIR, "affine_drift_run_log.json")) as f:
        _excl = json.load(f).get("excluded_controls", [])
    if _excl:
        sys.argv.append("--exclude=" + ",".join(_excl))

import numpy as np
import pandas as pd

import affine_drift as ad


def _argval(prefix, default):
    for a in sys.argv[1:]:
        if a.startswith(prefix):
            return a.split("=", 1)[1]
    return default


REPS = int(_argval("--reps=", 200))
FRAC = float(_argval("--frac=", 0.8))
SEED = int(_argval("--seed=", 0))
BOOT = int(_argval("--boot=", 2000))
MAIN_SRC = ["1800_1890", "1891_1958", "1959_1978", "1979_2012"]


def main():
    targets = ad._load_centroids(ad.TARGETS_PQ)
    controls = ad._load_pooled_controls()
    rng = np.random.default_rng(SEED)

    floor_rows, flag_rows = [], []
    for src, dst in ad.TRANSITIONS:
        c_words, cX, cY = ad._pivot(controls, src, dst)
        t_words, tX, tY = ad._pivot(targets, src, dst)
        if len(c_words) < 10 or not t_words:
            continue
        n = len(c_words)
        alpha, mu_X, mu_Y = ad._fit_iso(cX, cY)
        null_full = ad._kfold_residuals_iso(cX, cY)
        q_full = np.percentile(null_full, ad.PERCENTILE)
        # standard error of the percentile: resample the held-out control
        # residuals with replacement (the map is not refitted)
        boot = np.percentile(rng.choice(null_full, size=(BOOT, n), replace=True),
                             ad.PERCENTILE, axis=1)
        resid_full = np.linalg.norm(tY - (mu_Y + alpha * (tX - mu_X)), axis=1)

        floors = np.empty(REPS)
        hits = np.zeros(len(t_words))
        k = int(round(FRAC * n))
        for r in range(REPS):
            sub = rng.choice(n, size=k, replace=False)
            a, mX, mY = ad._fit_iso(cX[sub], cY[sub])
            q = np.percentile(ad._kfold_residuals_iso(cX[sub], cY[sub], seed=SEED + r),
                              ad.PERCENTILE)
            floors[r] = q
            hits += np.linalg.norm(tY - (mY + a * (tX - mX)), axis=1) > q

        floor_rows.append({
            "src": src, "dst": dst, "n_controls": n, "n_subset": k,
            "floor_all": q_full, "floor_mean": floors.mean(), "floor_sd": floors.std(ddof=1),
            "floor_cv_pct": 100 * floors.std(ddof=1) / floors.mean(),
            "floor_p2.5": np.percentile(floors, 2.5), "floor_p97.5": np.percentile(floors, 97.5),
            "boot_se": boot.std(ddof=1), "boot_se_pct": 100 * boot.std(ddof=1) / q_full,
            "boot_p2.5": np.percentile(boot, 2.5), "boot_p97.5": np.percentile(boot, 97.5),
        })
        for w, rf, h in zip(t_words, resid_full, hits):
            flag_rows.append({"word": w, "src": src, "dst": dst, "resid": rf,
                              "flag_freq": h / REPS})

    fl = pd.DataFrame(floor_rows)
    fg = pd.DataFrame(flag_rows)

    # the run's own decisions
    res = pd.read_csv(os.path.join(_DIR, "timeline_residual_epochs.csv"))
    kf = pd.read_csv(os.path.join(_DIR, "stress_kfloor.csv"))
    res = res[["word", "src", "dst", "resid_M_iso", "ctrl_q95_M_iso", "sig_M_iso"]]
    kf = kf[["word", "src", "dst", "sig_full_floor", "sig_matched_floor"]]
    fg = fg.merge(res, on=["word", "src", "dst"], how="left").merge(kf, on=["word", "src", "dst"], how="left")
    # as in make_thesis_assets.miso_flags: a residual that equals the floor to
    # three decimals is not a flag
    tie = fg["resid_M_iso"].round(3) == fg["ctrl_q95_M_iso"].round(3)
    fg["flag"] = fg["sig_M_iso"].fillna(False).astype(bool) & ~tie
    fg["supported"] = (fg["flag"] & fg["sig_full_floor"].fillna(False).astype(bool)
                       & fg["sig_matched_floor"].fillna(False).astype(bool))

    fg = fg.merge(fl[["src", "dst", "boot_se"]], on=["src", "dst"], how="left")
    fg["se_above_floor"] = (fg["resid_M_iso"] - fg["ctrl_q95_M_iso"]) / fg["boot_se"]
    fl.to_csv(os.path.join(_DIR, "floor_precision_floors.csv"), index=False)
    fg.to_csv(os.path.join(_DIR, "floor_precision_flags.csv"), index=False)

    pd.set_option("display.width", 200)
    print(f"reps={REPS} frac={FRAC} seed={SEED}")
    print(fl.round(4).to_string(index=False))

    m = fg[fg.src.isin(MAIN_SRC)]
    flags, supp, rest = m[m.flag], m[m.supported], m[~m.flag]
    print(f"\ncalendar transitions: {len(m)} tests, {len(flags)} flags, {len(supp)} supported")
    for name, d in [("flags", flags), ("supported flags", supp)]:
        f = d.flag_freq
        print(f"{name}: flagged again in every subset {int((f == 1).sum())}, "
              f"in >=90% {int((f >= .9).sum())}, in >=50% {int((f >= .5).sum())}, "
              f"min {f.min():.3f}, median {f.median():.3f}")
    print(f"not flagged in the run: flagged in >=50% of subsets {int((rest.flag_freq >= .5).sum())}, "
          f"in >=10% {int((rest.flag_freq >= .1).sum())}, never {int((rest.flag_freq == 0).sum())} of {len(rest)}")
    print("\nflags of the run flagged again in under half of the subsets:")
    print(flags[flags.flag_freq < .5][["word", "src", "resid", "ctrl_q95_M_iso", "flag_freq", "supported"]]
          .round(4).to_string(index=False))
    print("\nsupported flags below 0.9:")
    print(supp[supp.flag_freq < .9][["word", "src", "resid", "ctrl_q95_M_iso", "flag_freq"]].round(4).to_string(index=False))
    print("\nunflagged tests at or above 0.5:")
    print(rest[rest.flag_freq >= .5][["word", "src", "resid", "ctrl_q95_M_iso", "flag_freq"]].round(4).to_string(index=False))
    for name, d in [("flags", flags), ("supported flags", supp)]:
        z = d.se_above_floor
        print(f"{name}: within one bootstrap SE of the floor {int((z < 1).sum())}, within two {int((z < 2).sum())}")
    z = rest.se_above_floor
    print(f"unflagged tests within one SE below the floor {int((z > -1).sum())}, within two {int((z > -2).sum())}")
    print("supported flags within two SE:", ", ".join(
        f"{w} ({x:.1f})" for w, x in supp[supp.se_above_floor < 2][["word", "se_above_floor"]].values))
    words_run = set(flags.word)
    stable = set(m[m.flag_freq >= .5].word)
    print(f"\nflagged words in the run {len(words_run)}; words with a test flagged in >=50% of subsets {len(stable)}; "
          f"shared {len(words_run & stable)}")


if __name__ == "__main__":
    main()
