"""
epochs / APD literature baseline (average pairwise distance)
============================================================
Standard diachronic LSC setup: contextual embeddings of usages in two
periods, scored by Average Pairwise Distance (APD) — mean cosine distance
between all cross-period pairs. Also reports PRT (prototype / centroid
cosine distance) for free, since it is the usual companion metric.

This is the "compare against established practice" baseline. It does **not** use M_iso; it ranks words by raw distributional
shift so we can contrast with the definition + affine-drift pipeline.

Inputs (reuse any def_embeddings-schema parquet):
    def_embeddings_epochs{,_controls,_controls_theo}__<tag>.parquet

Typical tags:
    xl-lexeme       window XL-LEXEME (already have)
    xl-lexeme-sent  sentence XL-LEXEME (phase2 --unit sentence)
    (future)        Qwen / e5 context embeddings if you encode those

Usage (local CPU; after embeddings exist):

    python epochs/apd_baseline.py --tag xl-lexeme \\
        --embeddings-dir epochs_v2/newcorpus

    python epochs/apd_baseline.py --tag xl-lexeme-sent \\
        --embeddings-dir epochs_v2/newcorpus

    # compare to definition M_iso ranking if you have it:
    python epochs/apd_baseline.py --tag xl-lexeme-sent \\
        --embeddings-dir epochs_v2/newcorpus \\
        --compare-ranking epochs/output/timeline_residual_epochs.csv

Outputs:
    <dir>/apd_baseline__<tag>.csv
    <dir>/apd_baseline_run_log__<tag>.json
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from config import EPOCHS, EPOCHS_OUTPUT_DIR

EPOCH_ORDER = list(EPOCHS.keys())


def _l2(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.where(n < 1e-12, 1.0, n)


def _stack(df: pd.DataFrame) -> np.ndarray:
    return _l2(np.asarray(df["embedding"].tolist(), dtype=np.float32))


def apd_prt(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """APD and PRT between two L2-normalised embedding sets."""
    if len(a) == 0 or len(b) == 0:
        return float("nan"), float("nan")
    # cosine distance matrix via (1 - a @ b.T)
    sims = a @ b.T
    apd = float(np.mean(1.0 - sims))
    ca, cb = a.mean(axis=0), b.mean(axis=0)
    ca, cb = _l2(ca[None, :])[0], _l2(cb[None, :])[0]
    prt = float(1.0 - np.dot(ca, cb))
    return apd, prt


def load_embeddings(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    df = pd.read_parquet(path)
    df = df[df["epoch"].isin(EPOCH_ORDER)].copy()
    return df


def per_word_scores(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for word, g in df.groupby("word"):
        by_ep = {ep: _stack(sub) for ep, sub in g.groupby("epoch")}
        present = [ep for ep in EPOCH_ORDER if ep in by_ep and len(by_ep[ep])]
        if len(present) < 2:
            continue
        pair_apd, pair_prt = {}, {}
        for i in range(len(present) - 1):
            e0, e1 = present[i], present[i + 1]
            apd, prt = apd_prt(by_ep[e0], by_ep[e1])
            key = f"{e0}→{e1}"
            pair_apd[key] = apd
            pair_prt[key] = prt
        # also first→last if more than one transition
        apd_fl, prt_fl = apd_prt(by_ep[present[0]], by_ep[present[-1]])
        rows.append({
            "word": word,
            "n_epochs": len(present),
            "n_usages": int(len(g)),
            "apd_max": float(np.nanmax(list(pair_apd.values()))),
            "apd_mean": float(np.nanmean(list(pair_apd.values()))),
            "apd_first_last": apd_fl,
            "prt_max": float(np.nanmax(list(pair_prt.values()))),
            "prt_mean": float(np.nanmean(list(pair_prt.values()))),
            "prt_first_last": prt_fl,
            "apd_by_transition": json.dumps(pair_apd, ensure_ascii=False),
            "prt_by_transition": json.dumps(pair_prt, ensure_ascii=False),
        })
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out = out.sort_values("apd_max", ascending=False).reset_index(drop=True)
    out["rank_apd_max"] = np.arange(1, len(out) + 1)
    out["rank_apd_mean"] = out["apd_mean"].rank(ascending=False, method="min").astype(int)
    out["rank_prt_max"] = out["prt_max"].rank(ascending=False, method="min").astype(int)
    return out


def control_floors(ctrl: pd.DataFrame) -> dict:
    """q95 of control apd_max / apd_mean for a crude survivor cut."""
    if ctrl.empty:
        return {}
    return {
        "q95_apd_max": float(ctrl["apd_max"].quantile(0.95)),
        "q95_apd_mean": float(ctrl["apd_mean"].quantile(0.95)),
        "q95_prt_max": float(ctrl["prt_max"].quantile(0.95)),
        "n_controls": int(len(ctrl)),
    }


def compare_to_miso(apd: pd.DataFrame, residual_csv: str) -> dict:
    """Spearman vs definition (or other) M_iso ranking if timeline CSV exists."""
    if not os.path.exists(residual_csv):
        return {"compare_ranking": residual_csv, "status": "missing"}
    r = pd.read_csv(residual_csv)
    # Prefer M_iso excess (affine_drift timeline schema); fall back gracefully.
    for cand in ("excess_M_iso", "excess", "resid_M_iso", "resid_norm",
                 "max_excess_M_iso", "max_excess"):
        if cand in r.columns:
            score_col = cand
            break
    else:
        cands = [c for c in r.columns if "excess" in c or "resid" in c]
        if not cands:
            return {"compare_ranking": residual_csv, "status": "no_score_column",
                    "columns": list(r.columns)}
        score_col = cands[0]
    if "word" not in r.columns:
        return {"compare_ranking": residual_csv, "status": "no_word_column"}
    per = r.groupby("word")[score_col].max().rename("miso_score")
    m = apd.merge(per, left_on="word", right_index=True, how="inner")
    if len(m) < 5:
        return {"compare_ranking": residual_csv, "status": "too_few_overlap",
                "n": int(len(m))}
    rho_max, p_max = spearmanr(m["apd_max"], m["miso_score"])
    rho_mean, p_mean = spearmanr(m["apd_mean"], m["miso_score"])
    top20_apd = set(m.nsmallest(20, "rank_apd_max")["word"])
    m2 = m.copy()
    m2["rank_miso"] = m2["miso_score"].rank(ascending=False, method="min")
    top20_miso = set(m2.nsmallest(20, "rank_miso")["word"])
    return {
        "compare_ranking": residual_csv,
        "status": "ok",
        "score_column": score_col,
        "n_overlap": int(len(m)),
        "spearman_apd_max_vs_miso": float(rho_max),
        "pvalue_apd_max": float(p_max),
        "spearman_apd_mean_vs_miso": float(rho_mean),
        "pvalue_apd_mean": float(p_mean),
        "top20_overlap": int(len(top20_apd & top20_miso)),
        "top20_shared": sorted(top20_apd & top20_miso),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True,
                    help="embeddings tag, e.g. xl-lexeme or xl-lexeme-sent")
    ap.add_argument("--embeddings-dir", default=EPOCHS_OUTPUT_DIR)
    ap.add_argument("--output-dir", default="",
                    help="default: same as --embeddings-dir")
    ap.add_argument("--targets-only", action="store_true",
                    help="skip control floors")
    ap.add_argument("--compare-ranking", default="",
                    help="optional timeline_residual_epochs*.csv for Spearman")
    args = ap.parse_args()

    out_dir = args.output_dir or args.embeddings_dir
    os.makedirs(out_dir, exist_ok=True)
    tag = args.tag.strip()

    tgt_path = os.path.join(
        args.embeddings_dir, f"def_embeddings_epochs__{tag}.parquet")
    print(f"1. Loading targets: {tgt_path}")
    targets = load_embeddings(tgt_path)
    print(f"   {len(targets)} usages, {targets['word'].nunique()} words")

    print("2. Scoring APD / PRT …")
    tgt_scores = per_word_scores(targets)

    floors = {}
    ctrl_scores = pd.DataFrame()
    if not args.targets_only:
        ctrl_parts = []
        for suf in ("_controls", "_controls_theo"):
            p = os.path.join(
                args.embeddings_dir, f"def_embeddings_epochs{suf}__{tag}.parquet")
            if os.path.exists(p):
                print(f"   + controls {p}")
                ctrl_parts.append(load_embeddings(p))
            else:
                print(f"   (missing {p})")
        if ctrl_parts:
            ctrl_scores = per_word_scores(pd.concat(ctrl_parts, ignore_index=True))
            floors = control_floors(ctrl_scores)
            if floors:
                tgt_scores["above_q95_apd_max"] = (
                    tgt_scores["apd_max"] > floors["q95_apd_max"])
                tgt_scores["above_q95_apd_mean"] = (
                    tgt_scores["apd_mean"] > floors["q95_apd_mean"])

    out_csv = os.path.join(out_dir, f"apd_baseline__{tag}.csv")
    tgt_scores.to_csv(out_csv, index=False)

    compare = {}
    if args.compare_ranking:
        compare = compare_to_miso(tgt_scores, args.compare_ranking)
        print(f"3. vs M_iso ranking: {compare}")

    meta = {
        "timestamp": datetime.datetime.now().isoformat(),
        "tag": tag,
        "embeddings_dir": args.embeddings_dir,
        "targets_parquet": tgt_path,
        "n_target_words": int(len(tgt_scores)),
        "n_control_words": int(len(ctrl_scores)) if len(ctrl_scores) else 0,
        "control_floors": floors,
        "compare": compare,
        "output_csv": out_csv,
        "metric": "cosine_distance = 1 - cos; APD = mean cross-period pairwise",
        "rank_primary": "apd_max (max over consecutive epoch transitions)",
    }
    log_path = os.path.join(out_dir, f"apd_baseline_run_log__{tag}.json")
    with open(log_path, "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\nAPD baseline → {out_csv}")
    print(f"  words: {len(tgt_scores)}")
    if floors:
        n_surv = int(tgt_scores["above_q95_apd_max"].sum())
        print(f"  survivors vs ctrl q95(apd_max)={floors['q95_apd_max']:.4f}: "
              f"{n_surv}/{len(tgt_scores)}")
        print("  top-10 by apd_max:")
        print(tgt_scores.head(10)[["word", "apd_max", "apd_mean", "prt_max"]]
              .to_string(index=False))
    print(f"Run log → {log_path}")


if __name__ == "__main__":
    main()
