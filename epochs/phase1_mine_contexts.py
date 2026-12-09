"""
epochs / Phase 1 — Context Mining (Multi-Epoch)
================================================
For every target word, extract SAMPLES_PER_EPOCH semantically diverse
35-word-radius windows from each of the 5 historical epochs.

Input  : lemmatized parquet corpus  (config.CORPUS_LEMMATIZED_PARQUET)
Output : <OUTPUT_DIR>/contexts_epochs.csv
         <OUTPUT_DIR>/phase1_run_log.json
"""

import os, sys, json, re, datetime, gc

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sentence_transformers import SentenceTransformer
import spacy

from config import (
    set_all_seeds, load_corpus,
    EPOCHS,
    EMBEDDER_MODEL, SPACY_MODEL,
    CONTEXT_WINDOW_RADIUS, SAMPLES_PER_EPOCH, MIN_SAMPLES_PER_EPOCH,
    MASTER_SEED, EPOCHS_OUTPUT_DIR,
)
# ── word list selector (targets vs controls) ─────────────
# Pass --controls       on the CLI to mine the *concrete-noun* control list
# (lemma_dict_controls_it.py).  Outputs are suffixed with "_controls".
# Pass --controls-theo  on the CLI to mine the *theological-invariant*
# control list (lemma_dict_controls_theo_it.py).  Outputs are suffixed with "_controls_theo".
# Otherwise the curated target list is used (lemma_dict_it.py).
if "--controls-theo" in sys.argv:
    from lemma_dict_controls_theo_it import LEMMA_DICT, CONTROL_WORDS as TARGET_WORDS
    _SUFFIX = "_controls_theo"
elif "--controls" in sys.argv:
    from lemma_dict_controls_it import LEMMA_DICT, CONTROL_WORDS as TARGET_WORDS
    _SUFFIX = "_controls"
else:
    from lemma_dict_it import LEMMA_DICT, TARGET_WORDS
    _SUFFIX = ""

# ── output ────────────────────────────────────────────────
OUTPUT_DIR = EPOCHS_OUTPUT_DIR
OUTPUT_CSV = os.path.join(OUTPUT_DIR, f"contexts_epochs{_SUFFIX}.csv")
RUN_LOG    = os.path.join(OUTPUT_DIR, f"phase1_run_log{_SUFFIX}.json")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── reproducibility ───────────────────────────────────────
set_all_seeds()

# ── boot models ───────────────────────────────────────────
print("1. Loading corpus (deterministic order)…")
master_df = load_corpus(lemmatized=True)

print("2. Booting embedder & spaCy…")
device = "cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") else (
    "cuda:0" if __import__("torch").cuda.is_available() else "cpu"
)
embedder = SentenceTransformer(EMBEDDER_MODEL, trust_remote_code=True, device=device)
nlp = spacy.load(SPACY_MODEL, disable=["ner"])

# ── 35-word window extractor ──────────────────────────────
def _extract_windows(texts: list[str], search_lemma: str,
                     num_samples: int) -> list[str]:
    """Extract strict 35-word-radius windows, then diversity-sample."""
    if len(texts) > 400:
        texts = sorted(texts)
        rng = np.random.RandomState(MASTER_SEED)
        idx = rng.choice(len(texts), 400, replace=False)
        texts = [texts[i] for i in sorted(idx)]

    windows: list[str] = []
    for text in texts:
        doc = nlp(text)
        target_idx = -1
        for i, tok in enumerate(doc):
            if tok.lemma_.lower() == search_lemma:
                target_idx = i
                break
        if target_idx == -1:
            continue
        start = max(0, target_idx - CONTEXT_WINDOW_RADIUS)
        end   = min(len(doc), target_idx + CONTEXT_WINDOW_RADIUS + 1)
        win = " ".join(t.text for t in doc[start:end])
        win = re.sub(r"\s+([.,;:?!])", r"\1", win)
        if start > 0:
            win = "… " + win
        if end < len(doc):
            win = win + " …"
        windows.append(win)

    if len(windows) <= num_samples:
        return windows

    embs = embedder.encode(windows, show_progress_bar=False, batch_size=32)
    km = KMeans(n_clusters=min(len(embs), num_samples),
                random_state=MASTER_SEED, n_init=10)
    km.fit(embs)
    dists = cdist(km.cluster_centers_, embs, metric="euclidean")
    return [windows[i] for i in np.argmin(dists, axis=1)]


# ── main loop ─────────────────────────────────────────────
epoch_names = list(EPOCHS.keys())

print(f"\n{'='*60}")
print(f"PHASE 1 — Mining {len(TARGET_WORDS)} words × {len(EPOCHS)} epochs")
print(f"{'='*60}\n")

results: list[dict] = []
run_meta: dict = {
    "timestamp": datetime.datetime.now().isoformat(),
    "seed": MASTER_SEED,
    "epochs": {k: list(v) for k, v in EPOCHS.items()},
    "window_radius": CONTEXT_WINDOW_RADIUS,
    "samples_per_epoch": SAMPLES_PER_EPOCH,
    "min_samples_per_epoch": MIN_SAMPLES_PER_EPOCH,
    "words_processed": [],
    "words_skipped": [],
}

for idx, surface in enumerate(TARGET_WORDS, 1):
    lemma = LEMMA_DICT[surface]
    print(f"[{idx:>3}/{len(TARGET_WORDS)}]  {surface.upper():<20} (lemma: {lemma})")

    if " " in lemma:
        pat = re.escape(lemma)
    else:
        pat = r"(?:^|\s)" + re.escape(lemma) + r"(?:\s|$)"

    word_df = master_df[
        master_df["lemma_text"].str.contains(pat, regex=True, na=False)
    ]

    # count how many epochs have enough data
    epoch_windows: dict[str, list[str]] = {}
    word_info: dict = {"word": surface, "epochs": {}}
    usable_epochs = 0

    for ep_name in epoch_names:
        y0, y1 = EPOCHS[ep_name]
        ep_df = word_df[(word_df["year"] >= y0) & (word_df["year"] <= y1)]

        if len(ep_df) < MIN_SAMPLES_PER_EPOCH:
            print(f"   ⚠  {ep_name}: {len(ep_df)} docs — below minimum")
            word_info["epochs"][ep_name] = 0
            continue

        wins = _extract_windows(ep_df["text"].tolist(), lemma, SAMPLES_PER_EPOCH)
        if len(wins) < MIN_SAMPLES_PER_EPOCH:
            print(f"   ⚠  {ep_name}: {len(wins)} windows after extraction — below minimum")
            word_info["epochs"][ep_name] = 0
            continue

        epoch_windows[ep_name] = wins
        word_info["epochs"][ep_name] = len(wins)
        usable_epochs += 1
        print(f"   ✓  {ep_name}: {len(wins)} windows")

    # Need at least 2 epochs to compute any trajectory
    if usable_epochs < 2:
        print(f"   ⚠  Only {usable_epochs} usable epochs — skipping word.")
        run_meta["words_skipped"].append(
            {"word": surface, "reason": f"only {usable_epochs} usable epochs"}
        )
        continue

    for ep_name, wins in epoch_windows.items():
        for ctx in wins:
            results.append({"word": surface, "epoch": ep_name, "context": ctx})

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
print(f"PHASE 1 COMPLETE — {n_ok} words extracted, {n_skip} skipped")
print(f"Contexts → {OUTPUT_CSV}")
print(f"Run log  → {RUN_LOG}")
print(f"{'='*60}")
