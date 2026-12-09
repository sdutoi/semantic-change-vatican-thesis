"""
epochs / Stress test 1b: K-matched, noise-standardised placebo on the controls.
================================================================================

Question answered: "Did the theological controls fail the placebo audit
because their meaning moved, or because their centroids were noisier?"

The original audit (stress_placebo_controls.py, pooled) scored theological
words with K=15 definitions per cell against a floor set mostly by concrete
words with K=50. A centroid is a sample mean, so its noise scales with
spread/sqrt(K): the theological words carried a ~1.8x noise handicap by
construction, and within a list the placebo residual tracks per-word
paraphrase spread (Spearman ~0.6). Neither is semantic change.

This test removes both confounds:

  1. K-matching. Every control cell (concrete and theological) is
     subsampled to exactly K definitions. Cells with fewer than K are
     dropped (a word needs both src and dst at K). Theological embeddings
     can be read from a different tag (--theo-tag=def-k100) so that the
     K=100 pool is subsampled to K=50 alongside the K=50 concrete pool.

  2. Standardisation. Per transition, double-LOO as before: hold out word i,
     fit M_iso on the rest, residual r_i = ||Y_i - yhat_i||. Then
         z_i = r_i / sqrt(alpha^2 * se_src^2 + se_dst^2)
     where se is the standard error of the word's own cell centroid
     (sqrt(mean ||v - mean||^2 / K) / ||mean||, i.e. the per-cell
     definition scatter divided by sqrt(K), after re-normalisation).
     Floors are q95 of the OTHER controls' r (raw) and z (standardised).

  3. Two floors per word: the pooled floor (all lists together, the floor
     targets face) and the own-list floor (exchangeability within the list).

  Repeated over --seeds subsamples; a word x transition is reported with
  its flag frequency across seeds, so a word that trips the floor only
  under one draw is visible as such.

Interpretation:
  * raw flag rate >> 5% for theo but z flag rate ~5%  -> the failure was
    a noise artefact; the list is exchangeable once noise is matched.
  * a theo word flags on z too, repeatedly               -> referent change
    (expected for croce / paradiso / inferno).
  * Spearman(spread, r) high and Spearman(spread, z) ~0 -> standardisation
    removed the paraphrase-spread confound.

CLI (--key=value, as in the other stress scripts):
    --dir=<path>          data dir (default epochs/output)
    --k=<int>             matched K per cell (default 50)
    --seeds=<int>         subsample repeats (default 20)
    --tag=<slug>          embeddings tag for concrete controls ('' default)
    --theo-tag=<slug>     embeddings tag for theological controls
                          (default: same as --tag; use def-k100 in epochs/output)
    --exclude=w1,w2       drop these control words before anything
    --percentile=<float>  default 95
    --lists=concrete,theo which lists to load (default both)

Outputs (in --dir):
    stress_placebo_matched_K{k}{tag}.csv          per word x transition
    stress_placebo_matched_K{k}{tag}_words.csv    per word, over transitions
    stress_placebo_matched_K{k}{tag}_log.json
"""

import os
import sys
import json
import datetime

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from config import EPOCHS_OUTPUT_DIR  # noqa: E402


def _argval(prefix: str, default):
    for a in sys.argv[1:]:
        if a.startswith(prefix):
            return a.split("=", 1)[1]
    return default


DATA_DIR = _argval("--dir=", EPOCHS_OUTPUT_DIR).strip() or EPOCHS_OUTPUT_DIR
K = int(_argval("--k=", 50))
SEEDS = int(_argval("--seeds=", 20))
TAG = _argval("--tag=", "").strip()
THEO_TAG = _argval("--theo-tag=", TAG).strip()
PERCENTILE = float(_argval("--percentile=", 95.0))
LISTS = [s for s in _argval("--lists=", "concrete,theo").split(",") if s]
EXCLUDE = {w.strip() for w in _argval("--exclude=", "").split(",") if w.strip()}
MIN_CONTROLS = 10

_tag_out = f"__{TAG}" if TAG else ""
_theo_note = f"__theo-{THEO_TAG}" if THEO_TAG != TAG else ""
STEM = os.path.join(DATA_DIR, f"stress_placebo_matched_K{K}{_tag_out}{_theo_note}")
OUT_CSV = STEM + ".csv"
WORDS_CSV = STEM + "_words.csv"
RUN_LOG = STEM + "_log.json"

LIST_FILES = {
    "concrete": ("def_embeddings_epochs_controls{tag}.parquet", TAG),
    "theo": ("def_embeddings_epochs_controls_theo{tag}.parquet", THEO_TAG),
}


def _l2(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.where(n < 1e-12, 1.0, n)


def _fit_iso(Xtr, Ytr):
    # mirrors affine_drift._fit_iso: y = alpha * x + b, scalar alpha
    mu_X, mu_Y = Xtr.mean(0), Ytr.mean(0)
    Xc, Yc = Xtr - mu_X, Ytr - mu_Y
    den = float(np.sum(Xc * Xc))
    alpha = float(np.sum(Xc * Yc)) / den if den > 0 else 1.0
    return alpha, mu_X, mu_Y


def _load_cells(list_name: str) -> dict:
    """{(word, epoch): (N, D) array} for one control list."""
    pattern, tag = LIST_FILES[list_name]
    path = os.path.join(DATA_DIR, pattern.format(tag=f"__{tag}" if tag else ""))
    if not os.path.exists(path):
        print(f"  {list_name}: missing {path} — skipped")
        return {}
    df = pd.read_parquet(path, columns=["word", "epoch", "embedding"])
    if EXCLUDE:
        df = df[~df["word"].isin(EXCLUDE)]
    vecs = np.asarray(df["embedding"].tolist(), dtype=np.float32)
    cells = {}
    for (w, e), idx in df.groupby(["word", "epoch"]).indices.items():
        cells[(w, e)] = vecs[idx]
    n_full = sum(len(v) >= K for v in cells.values())
    print(f"  {list_name}: {df['word'].nunique()} words, {len(cells)} cells, "
          f"{n_full} with >= {K} defs  ({path})")
    return cells


def _cell_stats(V: np.ndarray):
    """centroid (unit), standard error of the centroid, mean cosine spread."""
    mean = V.mean(0)
    norm = float(np.linalg.norm(mean))
    c = mean / norm
    var = float(np.mean(np.sum((V - mean) ** 2, axis=1)))
    se = np.sqrt(var / len(V)) / norm
    spread = float(1.0 - (_l2(V) @ c).mean())
    return c, se, spread


def _run_transition(cells, membership, src, dst, rng):
    """One subsample draw for one transition. Returns list of row dicts."""
    words = sorted(
        w for (w, e) in cells if e == src
        and (w, dst) in cells and len(cells[(w, src)]) >= K and len(cells[(w, dst)]) >= K
    )
    if len(words) < MIN_CONTROLS:
        return [], words
    X, Y, se_x, se_y, spread = [], [], [], [], []
    for w in words:
        a = cells[(w, src)]
        b = cells[(w, dst)]
        a = a[rng.choice(len(a), K, replace=False)]
        b = b[rng.choice(len(b), K, replace=False)]
        cx, sx, px = _cell_stats(a)
        cy, sy, py = _cell_stats(b)
        X.append(cx); Y.append(cy); se_x.append(sx); se_y.append(sy)
        spread.append(0.5 * (px + py))
    X, Y = np.stack(X), np.stack(Y)
    se_x, se_y, spread = map(np.asarray, (se_x, se_y, spread))
    N = len(words)
    lists = np.asarray([membership[w] for w in words])

    r = np.empty(N)
    z = np.empty(N)
    idx = np.arange(N)
    for i in range(N):
        m = idx != i
        alpha, mu_X, mu_Y = _fit_iso(X[m], Y[m])
        yhat = mu_Y + alpha * (X[i] - mu_X)
        r[i] = np.linalg.norm(Y[i] - yhat)
        z[i] = r[i] / np.sqrt(alpha ** 2 * se_x[i] ** 2 + se_y[i] ** 2)

    rows = []
    for i, w in enumerate(words):
        others = idx != i
        own = others & (lists == lists[i])
        floor_r = float(np.percentile(r[others], PERCENTILE))
        floor_z = float(np.percentile(z[others], PERCENTILE))
        own_ok = own.sum() >= MIN_CONTROLS - 1
        floor_r_own = float(np.percentile(r[own], PERCENTILE)) if own_ok else np.nan
        floor_z_own = float(np.percentile(z[own], PERCENTILE)) if own_ok else np.nan
        rows.append({
            "word": w, "list": lists[i], "src": src, "dst": dst,
            "spread": float(spread[i]), "se_src": float(se_x[i]), "se_dst": float(se_y[i]),
            "resid_raw": float(r[i]), "floor_raw_pooled": floor_r,
            "flag_raw_pooled": bool(r[i] > floor_r),
            "floor_raw_own": floor_r_own,
            "flag_raw_own": bool(r[i] > floor_r_own) if own_ok else np.nan,
            "resid_z": float(z[i]), "floor_z_pooled": floor_z,
            "flag_z_pooled": bool(z[i] > floor_z),
            "floor_z_own": floor_z_own,
            "flag_z_own": bool(z[i] > floor_z_own) if own_ok else np.nan,
        })
    return rows, words


def main():
    print(f"K-matched placebo: dir={DATA_DIR} K={K} seeds={SEEDS} "
          f"tag='{TAG}' theo-tag='{THEO_TAG}' lists={LISTS}")
    cells, membership = {}, {}
    for name in LISTS:
        c = _load_cells(name)
        for (w, e), v in c.items():
            if w in membership and membership[w] != name:
                continue  # a word present in both lists keeps its first list
            membership[w] = name
            cells[(w, e)] = v
    if not cells:
        sys.exit("no control embeddings found")

    epochs = sorted({e for (_, e) in cells})
    transitions = list(zip(epochs[:-1], epochs[1:]))
    print(f"  epochs: {epochs}")

    all_rows = []
    for seed in range(SEEDS):
        rng = np.random.default_rng(seed)
        for src, dst in transitions:
            rows, words = _run_transition(cells, membership, src, dst, rng)
            if not rows:
                if seed == 0:
                    print(f"  {src} -> {dst}: only {len(words)} words at K={K} — skipped")
                continue
            for row in rows:
                row["seed"] = seed
            all_rows.extend(rows)
    df = pd.DataFrame(all_rows)
    if df.empty:
        sys.exit("nothing scored")
    df.to_csv(OUT_CSV, index=False)

    flag_cols = ["flag_raw_pooled", "flag_raw_own", "flag_z_pooled", "flag_z_own"]
    agg = (df.groupby(["word", "list", "src", "dst"])
             .agg(n_seeds=("seed", "nunique"), spread=("spread", "mean"),
                  resid_raw=("resid_raw", "mean"), floor_raw_pooled=("floor_raw_pooled", "mean"),
                  resid_z=("resid_z", "mean"), floor_z_pooled=("floor_z_pooled", "mean"),
                  **{c: (c, "mean") for c in flag_cols})
             .reset_index())

    print("\n=== flag rates by list (mean over seeds; expect ~5%) ===")
    summary = {}
    for (src, dst), g in agg.groupby(["src", "dst"]):
        line = f"  {src} -> {dst}:"
        for lst, gg in g.groupby("list"):
            rates = {c: float(gg[c].mean()) for c in flag_cols}
            summary[f"{src}->{dst}|{lst}"] = {"n_words": int(gg.word.nunique()), **rates}
            line += (f"  {lst} n={gg.word.nunique():3d} raw/pooled {rates['flag_raw_pooled']:.1%} "
                     f"raw/own {rates['flag_raw_own']:.1%} | z/pooled {rates['flag_z_pooled']:.1%} "
                     f"z/own {rates['flag_z_own']:.1%}")
        print(line)

    print("\n=== does paraphrase spread predict the residual? (pooled, per transition) ===")
    conf = {}
    for (src, dst), g in agg.groupby(["src", "dst"]):
        rr = spearmanr(g.spread, g.resid_raw).statistic
        rz = spearmanr(g.spread, g.resid_z).statistic
        conf[f"{src}->{dst}"] = {"spearman_spread_raw": float(rr), "spearman_spread_z": float(rz)}
        print(f"  {src} -> {dst}: Spearman(spread, raw) = {rr:+.2f}   Spearman(spread, z) = {rz:+.2f}")

    words = (agg.groupby(["word", "list"])
                .agg(n_transitions=("src", "count"), spread=("spread", "mean"),
                     **{c: (c, "mean") for c in flag_cols},
                     max_flag_raw_pooled=("flag_raw_pooled", "max"),
                     max_flag_z_pooled=("flag_z_pooled", "max"))
                .reset_index()
                .sort_values(["list", "flag_z_pooled"], ascending=[True, False]))
    words.to_csv(WORDS_CSV, index=False)

    if "theo" in set(words["list"]):
        print("\n=== theological words: flag frequency over seeds "
              "(mean across transitions / worst transition) ===")
        t = words[words["list"] == "theo"]
        print(f"  {'word':14s} {'spread':>6s}  {'raw pooled':>10s}  {'z pooled':>8s}  "
              f"{'worst raw':>9s}  {'worst z':>7s}  verdict")
        for a in t.itertuples():
            # z alone over-corrects for low-spread words (it divides a small
            # residual by a tiny standard error), so a z-only flag is not
            # evidence of referent change; it needs the raw flag as well.
            if a.max_flag_raw_pooled >= 0.5 and a.max_flag_z_pooled >= 0.5:
                verdict = "referent change"
            elif a.max_flag_raw_pooled >= 0.5:
                verdict = "raw only (noise-scale; check K)"
            elif a.max_flag_z_pooled >= 0.5:
                verdict = "z only (low spread; not a change)"
            else:
                verdict = "pass"
            print(f"  {a.word:14s} {a.spread:6.3f}  {a.flag_raw_pooled:10.1%}  {a.flag_z_pooled:8.1%}  "
                  f"{a.max_flag_raw_pooled:9.0%}  {a.max_flag_z_pooled:7.0%}  {verdict}")

    repeat = agg[agg.flag_z_pooled >= 0.5].groupby("word").size().sort_values(ascending=False)
    repeat = repeat[repeat >= 2]
    print("\nRepeat offenders on the standardised statistic (>=50% of seeds, >=2 transitions):")
    print("    " + (", ".join(f"{w} ({k})" for w, k in repeat.items()) if len(repeat) else "none"))

    with open(RUN_LOG, "w") as f:
        json.dump({
            "timestamp": datetime.datetime.now().isoformat(),
            "data_dir": DATA_DIR, "K": K, "seeds": SEEDS, "tag": TAG, "theo_tag": THEO_TAG,
            "percentile": PERCENTILE, "lists": LISTS, "exclude": sorted(EXCLUDE),
            "epochs": epochs, "flag_rates": summary, "spread_confound": conf,
            "repeat_offenders_z": {w: int(k) for w, k in repeat.items()},
            "output_csv": OUT_CSV, "words_csv": WORDS_CSV,
        }, f, indent=2, default=float)
    print(f"\nWrote {OUT_CSV}\n      {WORDS_CSV}\nRun log -> {RUN_LOG}")


if __name__ == "__main__":
    main()
