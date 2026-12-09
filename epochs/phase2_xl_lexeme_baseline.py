"""
epochs / XL-LEXEME baseline — token embeddings instead of definitions
=====================================================================
Answers the question "why definitions rather than contextual
word embeddings?" empirically: same phase-1 mined contexts, same
downstream geometry, but the definition-generation + definition-embedding
steps are replaced by XL-LEXEME (pierluigic/xl-lexeme), a bi-encoder that
embeds the TARGET OCCURRENCE in its context (target span marked with
special tokens).

Units of context (--unit):
    window   (default)  embed the mined context as-is
    sentence            LEGACY heuristic: carve a sentence out of a
                        truncated ±35-token window. Prefer remine instead:
                            phase1_mine_contexts_v2.py --window-unit sentence
                        then encode with --unit window --tag xl-lexeme-sent
                        on that output dir (honest SemEval-style sentences).

Pipeline position:
    phase1 v2 contexts CSV  ──►  THIS SCRIPT  ──►  def_embeddings-schema
    (word, epoch, context,       (locate target,    parquet, directly
     matched_form)                embed occurrence)  comparable to the
                                                     definition pipeline

Output schema is IDENTICAL to export_def_embeddings.py
    word | epoch | uid | n_defs_in_cell | embedding (list[float], 1024-d, L2)
so aggregate_def_embeddings_to_centroids.py / alpha_ablation.py /
affine_drift.py / apd_baseline.py run on it unchanged.

Tags:
    --unit window   →  __xl-lexeme        (or --tag to override)
    --unit sentence →  __xl-lexeme-sent   (legacy heuristic only)

Requires (once per machine):
    pip install --no-build-isolation git+https://github.com/pierluigic/xl-lexeme.git

Usage (cluster) — honest sentence baseline (preferred):
    # 1) remine full sentences (separate dir; keeps ±35 windows intact)
    python epochs/phase1_mine_contexts_v2.py --window-unit sentence \\
        --corpus /data/sdutoi/vatican_data/vatican_italian_corpus_2026.parquet \\
        --output-dir /data/sdutoi/vatican_data/epochs_v2/newcorpus_sent
    python epochs/phase1_mine_contexts_v2.py --window-unit sentence --controls \\
        --corpus ... --output-dir .../newcorpus_sent
    python epochs/phase1_mine_contexts_v2.py --window-unit sentence --controls-theo \\
        --corpus ... --output-dir .../newcorpus_sent

    # 2) encode those sentences with XL-LEXEME (context already = sentence)
    python epochs/phase2_xl_lexeme_baseline.py --unit window --tag xl-lexeme-sent \\
        --contexts-dir .../newcorpus_sent --output-dir .../newcorpus_sent
    # (+ --controls / --controls-theo)

Usage (cluster) — window baseline:
    python epochs/phase2_xl_lexeme_baseline.py \\
        --contexts-dir epochs_v2/newcorpus --output-dir epochs_v2/newcorpus
"""

import argparse
import datetime
import hashlib
import json
import os
import re
import sys

os.environ.setdefault("OMP_NUM_THREADS", "8")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd

from config import set_all_seeds, EPOCHS, MASTER_SEED, EPOCHS_OUTPUT_DIR

parser = argparse.ArgumentParser()
parser.add_argument("--controls", action="store_true")
parser.add_argument("--controls-theo", action="store_true")
parser.add_argument("--contexts-dir", default=EPOCHS_OUTPUT_DIR)
parser.add_argument("--output-dir", default="")
parser.add_argument("--unit", choices=["window", "sentence"], default="window",
                    help="embed full mined window, or the sentence inside it "
                         "that contains the target (default: window)")
parser.add_argument("--tag", default="",
                    help="override output tag (default: xl-lexeme or "
                         "xl-lexeme-sent from --unit)")
parser.add_argument("--contexts-file", default="",
                    help="explicit contexts CSV (overrides --contexts-dir naming); "
                         "e.g. track_a per-pope files contexts_popes_aligned.csv")
parser.add_argument("--cells", choices=["epoch", "pope"], default="epoch",
                    help="pope = keep all cell names as-is (no config.EPOCHS filter); "
                         "output is named def_embeddings_popes*.parquet")
parser.add_argument("--limit", type=int, default=0)
parser.add_argument("--batch-size", type=int, default=32)
args = parser.parse_args()

_SUFFIX = ("_controls_theo" if args.controls_theo
           else "_controls" if args.controls else "")
_TAG = args.tag.strip() or (
    "xl-lexeme-sent" if args.unit == "sentence" else "xl-lexeme")
OUT_DIR = args.output_dir or args.contexts_dir
_CELL_TAG = "popes" if args.cells == "pope" else "epochs"
INPUT_CSV = args.contexts_file or os.path.join(
    args.contexts_dir, f"contexts_{_CELL_TAG}{_SUFFIX}.csv")
OUTPUT_PARQUET = os.path.join(
    OUT_DIR, f"def_embeddings_{_CELL_TAG}{_SUFFIX}__{_TAG}.parquet")
RUN_LOG = os.path.join(
    OUT_DIR, f"xl_lexeme_baseline_run_log_{_CELL_TAG}{_SUFFIX}__{_TAG}.json")

set_all_seeds()

_SENT_SPLIT = re.compile(r"(?<=[.!?…])\s+")


def _l2(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.where(n < 1e-12, 1.0, n)


def _find_span(context: str, form: str) -> tuple[int, int] | None:
    """Char span of the first word-boundary occurrence of `form` (any case)."""
    m = re.search(r"\b" + re.escape(form) + r"\b", context, re.IGNORECASE)
    return (m.start(), m.end()) if m else None


def _sentence_unit(context: str, span: tuple[int, int]
                   ) -> tuple[str, tuple[int, int], dict]:
    """Return (sentence_text, span_in_sentence, meta) for the sentence
    containing `span` inside `context`. Falls back to the full window."""
    start, end = span
    parts = _SENT_SPLIT.split(context.strip())
    if len(parts) <= 1:
        return context, span, {
            "n_sents_in_window": 1,
            "truncated_edge": context.lstrip().startswith(("…", "..."))
            or context.rstrip().endswith(("…", "...")),
            "fallback_full_window": False,
        }

    # rebuild absolute offsets of each sentence fragment
    cursor = 0
    chosen = None
    for sent in parts:
        # locate this fragment in the remaining context (handles lost whitespace)
        idx = context.find(sent, cursor)
        if idx < 0:
            idx = cursor
        s0, s1 = idx, idx + len(sent)
        if s0 <= start < s1:
            chosen = (sent, start - s0, end - s0)
            break
        cursor = s1
    if chosen is None:
        return context, span, {
            "n_sents_in_window": len(parts),
            "truncated_edge": True,
            "fallback_full_window": True,
        }
    sent, rel_s, rel_e = chosen
    return sent, (rel_s, rel_e), {
        "n_sents_in_window": len(parts),
        "truncated_edge": sent.lstrip().startswith(("…", "..."))
        or sent.rstrip().endswith(("…", "..."))
        or context.lstrip().startswith(("…", "...")),
        "fallback_full_window": False,
    }


def main():
    if not os.path.exists(INPUT_CSV):
        print(f"❌  {INPUT_CSV} not found. Run phase1 v2 first.")
        sys.exit(1)

    print(f"1. Loading contexts from {INPUT_CSV} …")
    df = pd.read_csv(INPUT_CSV)
    if args.cells == "epoch":
        df = df[df["epoch"].isin(EPOCHS.keys())].reset_index(drop=True)
    if args.limit:
        df = df.head(args.limit)
    print(f"   {len(df)} contexts, {df['word'].nunique()} words")

    # locate the target occurrence; optionally reduce to its sentence
    texts, spans, keep = [], [], []
    n_fallback = 0
    n_sent_fallback = 0
    n_truncated = 0
    for i, row in df.iterrows():
        form = str(row.get("matched_form", "") or row["word"])
        ctx = str(row["context"])
        span = _find_span(ctx, form)
        if span is None:                       # v1 CSVs have no matched_form
            span = _find_span(ctx, str(row["word"]))
            n_fallback += 1
        if span is None:
            continue
        text, span, meta = (
            _sentence_unit(ctx, span) if args.unit == "sentence"
            else (ctx, span, {"truncated_edge": False,
                              "fallback_full_window": False,
                              "n_sents_in_window": 1})
        )
        if meta.get("fallback_full_window"):
            n_sent_fallback += 1
        if meta.get("truncated_edge"):
            n_truncated += 1
        texts.append(text)
        spans.append(span)
        keep.append(i)

    dropped = len(df) - len(keep)
    df = df.loc[keep].reset_index(drop=True)
    print(f"   target located in {len(df)} windows "
          f"({dropped} dropped, {n_fallback} needed word-level fallback)")
    if args.unit == "sentence":
        print(f"   sentence unit: truncated_edge={n_truncated}, "
              f"fallback_to_window={n_sent_fallback}")

    print("2. Booting XL-LEXEME …")
    import torch

    # WordTransformer targets old huggingface_hub / sentence-transformers /
    # transformers APIs. The missing names are only touched by its unused
    # push-to-hub and training helpers, so stub them instead of downgrading
    # shared dependencies.
    import huggingface_hub as _hh
    import sentence_transformers.util as _stu
    import transformers as _tr
    if not hasattr(_hh, "HfFolder"):
        _hh.HfFolder = type("HfFolder", (), {"get_token": staticmethod(lambda: None)})
    if not hasattr(_hh, "Repository"):
        _hh.Repository = object
    if not hasattr(_hh, "hf_hub_url"):
        _hh.hf_hub_url = None
    if not hasattr(_stu, "snapshot_download"):
        _stu.snapshot_download = _hh.snapshot_download
    if not hasattr(_tr, "AdamW"):
        _tr.AdamW = torch.optim.AdamW

    try:
        from WordTransformer import WordTransformer, InputExample
    except ImportError:
        print("❌  WordTransformer not installed. Run:\n"
              "    pip install --no-build-isolation "
              "git+https://github.com/pierluigic/xl-lexeme.git")
        sys.exit(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = WordTransformer("pierluigic/xl-lexeme", device=device)
    print(f"   device={device}")

    print(f"3. Embedding {len(df)} target occurrences "
          f"(unit={args.unit}, batch={args.batch_size}) …")
    examples = [InputExample(texts=t, positions=list(s))
                for t, s in zip(texts, spans)]
    vecs = model.encode(examples, batch_size=args.batch_size,
                        show_progress_bar=True, convert_to_numpy=True)
    vecs = _l2(np.asarray(vecs, dtype=np.float32))
    print(f"   embeddings shape: {vecs.shape}")

    uid = [hashlib.sha1(f"{w}|{e}|{c}".encode()).hexdigest()[:16]
           for w, e, c in zip(df["word"], df["epoch"], texts)]
    n_in_cell = df.groupby(["word", "epoch"])["context"].transform("count")

    out = pd.DataFrame({
        "word": df["word"].values,
        "epoch": df["epoch"].values,
        "uid": uid,
        "n_defs_in_cell": n_in_cell.astype(int).values,
        "embedding": [v.tolist() for v in vecs],
    })
    os.makedirs(OUT_DIR, exist_ok=True)
    out.to_parquet(OUTPUT_PARQUET, index=False)

    meta = {
        "timestamp": datetime.datetime.now().isoformat(),
        "seed": MASTER_SEED,
        "model": "pierluigic/xl-lexeme",
        "unit": args.unit,
        "tag": _TAG,
        "input_csv": INPUT_CSV,
        "output_parquet": OUTPUT_PARQUET,
        "n_contexts_in": int(len(keep) + dropped),
        "n_embedded": int(len(out)),
        "n_dropped_no_span": int(dropped),
        "n_word_fallback": int(n_fallback),
        "n_sentence_fallback_to_window": int(n_sent_fallback),
        "n_truncated_edge": int(n_truncated),
        "n_words": int(out["word"].nunique()),
        "n_cells": int(out.groupby(["word", "epoch"]).ngroups),
        "embedding_dim": int(vecs.shape[1]),
        "l2_normalised": True,
        "device": device,
    }
    with open(RUN_LOG, "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\nXL-LEXEME embeddings → {OUTPUT_PARQUET}")
    print(f"  rows: {len(out)}  words: {out['word'].nunique()}  "
          f"cells: {meta['n_cells']}  dim: {meta['embedding_dim']}")
    print(f"Run log → {RUN_LOG}")


if __name__ == "__main__":
    main()
