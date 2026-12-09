"""
Track A / LaBSE paragraph-retrieval feasibility pilot.
======================================================

Question: within a document that exists in IT and another language, can
LaBSE retrieve the corresponding paragraph across languages?

Design
------
- Alignment at document level comes from the language-neutral `uri` key
  in the 2026 parquets (no external table needed).
- Ground truth without human labels: restrict to doc pairs with EQUAL
  paragraph counts (very likely 1:1 parallel), where the diagonal of the
  similarity matrix is the expected match. Paragraph order within a doc
  is preserved by the parser (stable multi-key lexsort).
- For each sampled pair: encode all paragraphs of both versions with
  LaBSE, L2-normalise, cosine matrix, and score
      top-1 accuracy   = fraction of IT paragraphs whose argmax is the
                         diagonal position
      margin           = cos(diagonal) - cos(best off-diagonal)
- Sampled across IT-FR / IT-ES / IT-PT and epochs (1959+ where coverage
  exists), mixed genres.

Output: track_a/labse_feasibility_results.csv + stdout summary.
Usage:  python track_a/labse_feasibility.py [--per-pair 12]
"""

import os
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
os.environ.setdefault("OMP_NUM_THREADS", "8")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd

from config import EPOCHS

PER_PAIR = 12
for a in sys.argv[1:]:
    if a.startswith("--per-pair"):
        PER_PAIR = int(a.split("=", 1)[1] if "=" in a else sys.argv[sys.argv.index(a) + 1])

LANGS = {"it": "italian", "fr": "french", "es": "spanish", "pt": "portuguese"}
DATA = os.path.join(os.path.dirname(__file__), "..", "data")
MIN_PARAS, MAX_PARAS = 8, 120
SEED = 42


def epoch_of(y: int) -> str:
    for name, (a, b) in EPOCHS.items():
        if a <= y <= b:
            return name
    return "2025_26" if y > 2024 else "pre"


def load_docs(code: str) -> dict[str, pd.DataFrame]:
    df = pd.read_parquet(
        os.path.join(DATA, f"vatican_{LANGS[code]}_corpus_2026.parquet"),
        columns=["uri", "year", "doc_class", "text"],
    )
    return dict(tuple(df.groupby("uri", sort=False)))


def main():
    print("1. Loading corpora & building document alignment…", flush=True)
    it_docs = load_docs("it")
    rng = np.random.default_rng(SEED)

    from sentence_transformers import SentenceTransformer
    print("2. Loading LaBSE…", flush=True)
    model = SentenceTransformer("sentence-transformers/LaBSE")

    rows = []
    for other in ["fr", "es", "pt"]:
        o_docs = load_docs(other)
        # candidates: same uri, equal paragraph counts within [MIN, MAX]
        cands = []
        for uri, it_df in it_docs.items():
            if uri not in o_docs:
                continue
            n_it, n_o = len(it_df), len(o_docs[uri])
            if n_it != n_o or not (MIN_PARAS <= n_it <= MAX_PARAS):
                continue
            cands.append((uri, int(it_df["year"].iloc[0]),
                          str(it_df["doc_class"].iloc[0]), n_it))
        cdf = pd.DataFrame(cands, columns=["uri", "year", "class", "n"])
        cdf["epoch"] = cdf["year"].apply(epoch_of)
        print(f"\n   IT-{other.upper()}: {len(cdf)} equal-count aligned docs "
              f"({MIN_PARAS}–{MAX_PARAS} paras)", flush=True)

        # stratified sample: spread over epochs, then classes
        sample = (cdf.groupby("epoch", group_keys=False)
                     .apply(lambda g: g.sample(min(len(g), max(1, PER_PAIR // cdf['epoch'].nunique() + 1)),
                                               random_state=SEED))
                     .head(PER_PAIR))
        for _, r in sample.iterrows():
            it_texts = it_docs[r["uri"]]["text"].tolist()
            o_texts = o_docs[r["uri"]]["text"].tolist()
            E1 = model.encode(it_texts, normalize_embeddings=True,
                              show_progress_bar=False)
            E2 = model.encode(o_texts, normalize_embeddings=True,
                              show_progress_bar=False)
            S = E1 @ E2.T                      # (n, n) cosine matrix
            n = S.shape[0]
            argmax = S.argmax(axis=1)
            acc = float((argmax == np.arange(n)).mean())
            diag = np.diag(S).copy()
            off = S.copy()
            np.fill_diagonal(off, -np.inf)
            margin = float((diag - off.max(axis=1)).mean())
            rows.append({
                "pair": f"it-{other}", "uri": r["uri"], "year": r["year"],
                "epoch": r["epoch"], "class": r["class"], "n_paras": n,
                "top1_acc": acc, "mean_margin": margin,
                "mean_diag_cos": float(diag.mean()),
                "mean_off_cos": float(off[np.isfinite(off)].mean()),
            })
            print(f"      {r['epoch']}  {r['class']:<10s} n={n:3d}  "
                  f"top1={acc:5.1%}  margin={margin:+.3f}", flush=True)

    out = pd.DataFrame(rows)
    out_path = os.path.join(os.path.dirname(__file__), "labse_feasibility_results.csv")
    out.to_csv(out_path, index=False)

    print("\n== SUMMARY ==")
    print(out.groupby("pair")[["top1_acc", "mean_margin", "mean_diag_cos",
                               "mean_off_cos"]].mean().round(3).to_string())
    print(f"\noverall top-1 accuracy: {out['top1_acc'].mean():.1%} "
          f"across {len(out)} docs, {int(out['n_paras'].sum())} paragraphs")
    print(f"docs with top1 < 80%: {int((out['top1_acc'] < .8).sum())}")
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
