"""
epochs / Phase 1 v2 — Context Mining with explicit surface-form lists
=====================================================================
Successor to phase1_mine_contexts.py with these changes:

  1. SURFACE-FORM MATCHING: tokens are matched against the curated per-word
     surface-form lists (word_lists/surface_forms_<lang>.json) on the RAW
     text, lowercased. The spaCy lemmatizer is no longer trusted at match
     time (it silently hid 58 IT words + plurals like salari/vangeli).
  2. IN-CONTEXT POS GUARD: for non-verb targets, a matched token tagged
     VERB/AUX is rejected (recovers precision lost by pure string matching,
     e.g. "paga" the verb vs. "paga" the wage).
  3. NO 400-PARAGRAPH CAP by default (--max-paragraphs 0). Pass
     --max-paragraphs 400 to reproduce the v1 sampling behaviour.

Word categories come from the JSON itself:
    (default)         -> category "target"          -> contexts_epochs.csv
    --controls        -> category "control_concrete"-> contexts_epochs_controls.csv
    --controls-theo   -> category "control_theo"    -> contexts_epochs_controls_theo.csv
Output format is identical to v1 (word, epoch, context) plus a matched_form
column, so phase2 runs unchanged.

Cell assignment (--cells):
    epoch (default)  year-range bins from config.EPOCHS. Epoch 6 (2025_2026,
                     Leo XIV) is restricted via config.EPOCH_AUTHOR_FILTER
                     because 2025 mixes two pontificates; epochs 1-5 are
                     byte-identical to earlier runs.
    pope             one cell per pontificate from the corpus `author`
                     column, gated by epochs/pope_reigns.py (misdated
                     biography pages excluded). Cell names carry the reign
                     start year so they sort chronologically, e.g.
                     1939_pius_xii, 1978_john_paul_ii, 2025_leo_xiv.
                     Requires a corpus with author/doc_class columns
                     (the 2026 scrape parquet).

Usage (cluster):
    python epochs/phase1_mine_contexts_v2.py [--controls|--controls-theo]
        [--lang it] [--output-dir DIR] [--max-paragraphs N]
        [--window-unit tokens|sentence] [--cells epoch|pope]

    # Honest sentence contexts for XL-LEXEME / APD (do NOT overwrite token windows):
    python epochs/phase1_mine_contexts_v2.py --window-unit sentence \\
        --corpus /data/sdutoi/vatican_data/vatican_italian_corpus_2026.parquet \\
        --output-dir /data/sdutoi/vatican_data/epochs_v2/newcorpus_sent

    # Per-pope cells (separate output dir so nothing collides):
    python epochs/phase1_mine_contexts_v2.py --cells pope \\
        --corpus /data/sdutoi/vatican_data/vatican_italian_corpus_2026.parquet \\
        --output-dir /data/sdutoi/vatican_data/epochs_v2/popes
"""

import argparse
import datetime
import gc
import json
import os
import re
import sys
import unicodedata

# Cap BLAS threading BEFORE numpy/sklearn load: tars has more cores than the
# bundled OpenBLAS supports (128), which segfaults large KMeans fits.
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
           "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "8")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sentence_transformers import SentenceTransformer
import spacy

from config import (
    set_all_seeds, load_corpus,
    EPOCHS, EPOCH_AUTHOR_FILTER,
    EMBEDDER_MODEL, SPACY_MODEL,
    CONTEXT_WINDOW_RADIUS, SAMPLES_PER_EPOCH, MIN_SAMPLES_PER_EPOCH,
    MASTER_SEED, EPOCHS_OUTPUT_DIR,
)

VERB_ENDINGS = {
    "it": ("are", "ere", "ire", "rre", "arsi", "ersi", "irsi"),
    "fr": ("er", "ir", "re", "oir"),
    "es": ("ar", "er", "ir", "arse", "erse", "irse"),
    "pt": ("ar", "er", "ir", "or"),
}

# ── CLI ───────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--controls", action="store_true")
parser.add_argument("--controls-theo", action="store_true")
parser.add_argument("--lang", default="it")
parser.add_argument("--output-dir", default=EPOCHS_OUTPUT_DIR)
parser.add_argument("--max-paragraphs", type=int, default=0,
                    help="cap candidate paragraphs per (word, epoch); "
                         "0 = no cap (default). Use 400 to "
                         "reproduce v1 sampling.")
parser.add_argument("--only", default="",
                    help="comma-separated subset of words (smoke tests)")
parser.add_argument("--forms-file", default="",
                    help="path to an alternative surface-forms JSON "
                         "(e.g. the concept-level lists); defaults to "
                         "word_lists/surface_forms_<lang>.json")
parser.add_argument("--no-pos-guard", action="store_true",
                    help="disable the VERB/AUX rejection for non-verb rows. "
                         "REQUIRED for concept-level rows, which mix POS "
                         "by design.")
parser.add_argument("--corpus", default="",
                    help="path to an alternative corpus parquet (needs "
                         "year/doc_id/text columns), e.g. the 2026 scrape. "
                         "Defaults to config.load_corpus().")
parser.add_argument("--samples-per-epoch", type=int, default=0,
                    help="override config.SAMPLES_PER_EPOCH (windows kept "
                         "per cell), e.g. 100 for the K-ablation mining run. "
                         "0 = use config value.")
parser.add_argument("--window-unit", choices=["tokens", "sentence"],
                    default="tokens",
                    help="tokens = ±CONTEXT_WINDOW_RADIUS spaCy tokens "
                         "(definition pipeline default). sentence = full "
                         "spaCy sentence containing the target (honest "
                         "XL-LEXEME / SemEval-style LSC baseline).")
parser.add_argument("--cells", choices=["epoch", "pope"], default="epoch",
                    help="epoch = year-range bins from config.EPOCHS "
                         "(default). pope = one cell per pontificate from "
                         "the corpus author column (reign-gated); use a "
                         "dedicated --output-dir.")
args = parser.parse_args()

if args.samples_per_epoch:
    SAMPLES_PER_EPOCH = args.samples_per_epoch

if args.controls_theo:
    CATEGORY, _SUFFIX = "control_theo", "_controls_theo"
elif args.controls:
    CATEGORY, _SUFFIX = "control_concrete", "_controls"
else:
    CATEGORY, _SUFFIX = "target", ""

OUTPUT_DIR = args.output_dir
OUTPUT_CSV = os.path.join(OUTPUT_DIR, f"contexts_epochs{_SUFFIX}.csv")
RUN_LOG    = os.path.join(OUTPUT_DIR, f"phase1_run_log{_SUFFIX}.json")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── word list from the curated surface-form JSON ──────────
SF_PATH = args.forms_file or os.path.join(
    os.path.dirname(__file__), "..",
    "word_lists", f"surface_forms_{args.lang}.json")
# encoding MUST be explicit: cluster locale is not UTF-8, and locale-decoded
# accented forms (autorità -> mojibake) silently match zero paragraphs.
with open(SF_PATH, encoding="utf-8") as f:
    _sf = json.load(f)["words"]


def _nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


WORDS: dict[str, dict] = {}
for w, v in _sf.items():
    if v["category"] != CATEGORY:
        continue
    forms = ({_nfc(f) for f in v["forms"]} | {_nfc(f) for f in v["manual_add"]}) \
        - {_nfc(f) for f in v["manual_block"]}
    WORDS[w] = {
        "forms": {f.lower() for f in forms},
        "is_verb": v["lemma"].endswith(VERB_ENDINGS[args.lang]),
    }

if args.only:
    keep = {w.strip() for w in args.only.split(",")}
    WORDS = {w: v for w, v in WORDS.items() if w in keep}

print(f"Loaded {len(WORDS)} '{CATEGORY}' words "
      f"({sum(len(v['forms']) for v in WORDS.values())} surface forms) "
      f"from {os.path.relpath(SF_PATH)}", flush=True)

# ── reproducibility & models ──────────────────────────────
set_all_seeds()

print("1. Loading corpus (deterministic order)…", flush=True)
if args.corpus:
    master_df = pd.read_parquet(args.corpus)
    master_df = master_df.sort_values(["year", "doc_id", "text"]).reset_index(drop=True)
    print(f"   using alternative corpus: {args.corpus} "
          f"({len(master_df)} paragraphs)", flush=True)
else:
    master_df = load_corpus(lemmatized=True)   # only the raw `text` column is
                                               # matched; lemma_text is unused.

# ── cell assignment (year-range epochs or pontificates) ────
# Biography pages carry the subject pope as `author` but are modern prose
# ABOUT him (the reign-gate violations found in the 2026 corpus audit).
_BIO_CLASSES = {"biography", "biografia"}


def _assign_cells(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], dict]:
    """Add a `_cell` column; return (df, ordered cell names, cells meta)."""
    if args.cells == "pope":
        from pope_reigns import REIGNS, reign_ok
        if "author" not in df.columns:
            raise SystemExit("--cells pope requires an `author` column — "
                             "pass --corpus with the 2026 scrape parquet.")
        if "doc_class" in df.columns:
            df = df[~df["doc_class"].isin(_BIO_CLASSES)]
        ok = pd.Series(
            [reign_ok(a, y) for a, y in zip(df["author"], df["year"])],
            index=df.index,
        )
        n_bad = int((~ok).sum())
        df = df[ok].copy()
        df["_cell"] = [f"{REIGNS[a][0]}_{a.lower().replace(' ', '_')}"
                       for a in df["author"]]
        cells = sorted(df["_cell"].unique())
        meta = df["_cell"].value_counts().to_dict()
        print(f"   pope cells: {len(cells)} "
              f"(reign gate dropped {n_bad} misdated paragraphs)", flush=True)
        for c in cells:
            print(f"      {c:<22} {meta[c]:>7,} paragraphs", flush=True)
        return df, cells, {c: int(meta[c]) for c in cells}

    df = df.copy()
    df["_cell"] = None
    for ep, (y0, y1) in EPOCHS.items():
        m = (df["year"] >= y0) & (df["year"] <= y1)
        allowed = EPOCH_AUTHOR_FILTER.get(ep)
        if allowed:
            if "author" not in df.columns:
                print(f"   ⚠  {ep} requires author filter {sorted(allowed)} "
                      f"but corpus has no author column — epoch EXCLUDED "
                      f"from this run", flush=True)
                continue
            m &= df["author"].isin(allowed)
            if "doc_class" in df.columns:
                m &= ~df["doc_class"].isin(_BIO_CLASSES)
            print(f"   {ep}: author-filtered to {sorted(allowed)} "
                  f"({int(m.sum()):,} paragraphs)", flush=True)
        df.loc[m, "_cell"] = ep
    return df, list(EPOCHS.keys()), {k: list(v) for k, v in EPOCHS.items()}


master_df, CELL_NAMES, CELLS_META = _assign_cells(master_df)
raw_series = master_df["text"]

print("2. Booting embedder & spaCy…", flush=True)
device = "cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") else (
    "cuda:0" if __import__("torch").cuda.is_available() else "cpu"
)
embedder = SentenceTransformer(EMBEDDER_MODEL, trust_remote_code=True, device=device)
# POS tags needed for the guard; lemmatizer/ner not needed.
# Parser left off: token windows don't need it; sentence mode uses sentencizer.
nlp = spacy.load(SPACY_MODEL, disable=["parser", "ner", "lemmatizer"])
if args.window_unit == "sentence":
    # Rule-based sentence boundaries (no dependency parse). Matches the
    # standard LSC setup: embed the full orthographic sentence containing
    # the target, not a truncated ±R token slice.
    if "sentencizer" not in nlp.pipe_names:
        nlp.add_pipe("sentencizer")


# ── window extractor ──────────────────────────────────────
def _extract_windows(texts: list[str], forms: set[str], is_verb: bool,
                     num_samples: int) -> tuple[list[str], list[str]]:
    """One context per paragraph around the first surface-form match
    (with POS guard), then diversity-sample.

    --window-unit tokens:    ±CONTEXT_WINDOW_RADIUS spaCy tokens (may add …)
    --window-unit sentence:  full spaCy sentence containing the target
    """
    if args.max_paragraphs and len(texts) > args.max_paragraphs:
        texts = sorted(texts)
        rng = np.random.RandomState(MASTER_SEED)
        idx = rng.choice(len(texts), args.max_paragraphs, replace=False)
        texts = [texts[i] for i in sorted(idx)]

    windows: list[str] = []
    matched: list[str] = []
    for doc in nlp.pipe(texts, batch_size=64):
        target_idx = -1
        for i, tok in enumerate(doc):
            if tok.text.lower() in forms:
                if (not args.no_pos_guard and not is_verb
                        and tok.pos_ in ("VERB", "AUX")):
                    continue    # POS guard: verb reading of a non-verb target
                target_idx = i
                break
        if target_idx == -1:
            continue

        if args.window_unit == "sentence":
            sent = doc[target_idx].sent
            win = sent.text.strip()
            if not win:
                continue
        else:
            start = max(0, target_idx - CONTEXT_WINDOW_RADIUS)
            end   = min(len(doc), target_idx + CONTEXT_WINDOW_RADIUS + 1)
            win = " ".join(t.text for t in doc[start:end])
            win = re.sub(r"\s+([.,;:?!])", r"\1", win)
            if start > 0:
                win = "… " + win
            if end < len(doc):
                win = win + " …"

        windows.append(win)
        matched.append(doc[target_idx].text.lower())

    if len(windows) <= num_samples:
        return windows, matched

    embs = embedder.encode(windows, show_progress_bar=False, batch_size=32)
    km = KMeans(n_clusters=min(len(embs), num_samples),
                random_state=MASTER_SEED, n_init=10)
    km.fit(embs)
    dists = cdist(km.cluster_centers_, embs, metric="euclidean")
    keep = list(np.argmin(dists, axis=1))
    return [windows[i] for i in keep], [matched[i] for i in keep]


# ── candidate-paragraph prefilter (regex over raw text) ───
# NOTE: deliberately uses Python's `re`, NOT pandas .str.contains. On newer
# pandas, Arrow-backed string columns dispatch regex to RE2, whose \b is
# ASCII-only — words ending in accented chars (autorità) silently match
# nothing. Python re's \b is unicode-aware and identical on every machine.
def _candidate_mask(forms: set[str]) -> pd.Series:
    alt = "|".join(sorted(re.escape(f) for f in forms))
    pat = re.compile(r"\b(?:" + alt + r")\b", re.IGNORECASE)
    return raw_series.map(lambda s: isinstance(s, str) and pat.search(s) is not None)


# ── main loop ─────────────────────────────────────────────
epoch_names = CELL_NAMES

print(f"\n{'='*60}")
print(f"PHASE 1 v2 — Mining {len(WORDS)} words × {len(CELL_NAMES)} "
      f"{args.cells} cells (window_unit={args.window_unit}, "
      f"cap={'none' if not args.max_paragraphs else args.max_paragraphs})")
print(f"{'='*60}\n", flush=True)

results: list[dict] = []
run_meta: dict = {
    "timestamp": datetime.datetime.now().isoformat(),
    "seed": MASTER_SEED,
    "miner": "phase1_mine_contexts_v2 (surface-form matching"
             + (", POS guard OFF" if args.no_pos_guard else " + POS guard") + ")",
    "surface_forms_file": os.path.relpath(SF_PATH),
    "corpus": args.corpus or "config.load_corpus(lemmatized=True)",
    "category": CATEGORY,
    "cells": args.cells,
    "epochs": CELLS_META,
    "epoch_author_filter": ({k: sorted(v) for k, v in
                             EPOCH_AUTHOR_FILTER.items()}
                            if args.cells == "epoch" else None),
    "window_unit": args.window_unit,
    "window_radius": (None if args.window_unit == "sentence"
                      else CONTEXT_WINDOW_RADIUS),
    "samples_per_epoch": SAMPLES_PER_EPOCH,
    "min_samples_per_epoch": MIN_SAMPLES_PER_EPOCH,
    "max_paragraphs": args.max_paragraphs,
    "words_processed": [],
    "words_skipped": [],
}

for idx, (surface, spec) in enumerate(sorted(WORDS.items()), 1):
    print(f"[{idx:>3}/{len(WORDS)}]  {surface.upper():<22} "
          f"({len(spec['forms'])} forms)", flush=True)

    word_df = master_df[_candidate_mask(spec["forms"])]

    epoch_windows: dict[str, tuple[list[str], list[str]]] = {}
    word_info: dict = {"word": surface, "epochs": {}, "candidates": {}}
    usable_epochs = 0

    for ep_name in epoch_names:
        ep_df = word_df[word_df["_cell"] == ep_name]
        word_info["candidates"][ep_name] = len(ep_df)

        if len(ep_df) < MIN_SAMPLES_PER_EPOCH:
            print(f"   ⚠  {ep_name}: {len(ep_df)} paragraphs — below minimum")
            word_info["epochs"][ep_name] = 0
            continue

        wins, matched = _extract_windows(
            ep_df["text"].tolist(), spec["forms"], spec["is_verb"],
            SAMPLES_PER_EPOCH)
        if len(wins) < MIN_SAMPLES_PER_EPOCH:
            print(f"   ⚠  {ep_name}: {len(wins)} windows after extraction — below minimum")
            word_info["epochs"][ep_name] = 0
            continue

        epoch_windows[ep_name] = (wins, matched)
        word_info["epochs"][ep_name] = len(wins)
        usable_epochs += 1
        print(f"   ✓  {ep_name}: {len(wins)} windows "
              f"(from {len(ep_df)} candidate paragraphs)", flush=True)

    if usable_epochs < 2:
        print(f"   ⚠  Only {usable_epochs} usable epochs — skipping word.")
        run_meta["words_skipped"].append(
            {"word": surface, "reason": f"only {usable_epochs} usable epochs"}
        )
        continue

    for ep_name, (wins, matched) in epoch_windows.items():
        for ctx, mf in zip(wins, matched):
            results.append({"word": surface, "epoch": ep_name,
                            "context": ctx, "matched_form": mf})

    run_meta["words_processed"].append(word_info)

    del word_df, epoch_windows
    gc.collect()

# ── save ──────────────────────────────────────────────────
pd.DataFrame(results).to_csv(OUTPUT_CSV, index=False)
with open(RUN_LOG, "w") as f:
    json.dump(run_meta, f, indent=2)

n_ok = len(run_meta["words_processed"])
n_skip = len(run_meta["words_skipped"])
print(f"\n{'='*60}")
print(f"PHASE 1 v2 COMPLETE — {n_ok} words extracted, {n_skip} skipped")
print(f"Contexts → {OUTPUT_CSV}")
print(f"Run log  → {RUN_LOG}")
print(f"{'='*60}")
