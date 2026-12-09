"""
French target-word lemma dictionary  (Phase 0 — viability test).

Source of truth: ``VatPub/target_lists/fr.txt`` (one surface form per line,
machine-translated from the Italian target list).

On first import this module lemmatizes every surface form with spaCy
``fr_core_news_lg`` (falling back to ``fr_core_news_sm``) and caches the
result to ``VatPub/target_lists/fr_lemmas.json``.  Subsequent imports
just read the cache — no spaCy load cost.

Public API mirrors ``lemma_dict_it``::

    from lemma_dict_fr import LEMMA_DICT, TARGET_WORDS
    search_lemma = LEMMA_DICT[surface_form]
"""
from __future__ import annotations

import json
import os
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent
_TARGET_TXT  = _REPO_ROOT / "VatPub" / "target_lists" / "fr.txt"
_LEMMA_CACHE = _REPO_ROOT / "VatPub" / "target_lists" / "fr_lemmas.json"

# Manual overrides for confirmed fr_core_news_lg lemmatizer quirks — the
# auto-lemmatizer silently produces a lemma that never appears in the
# corpus (trailing letter dropped), so the word was NOT_MINED despite being
# common. See docs/investigated_results.md, "Finding 2" (2026-07-28).
OVERRIDES: dict[str, str] = {
    "multitude": "multitude",  # auto-lemma was "multitud" (722 raw occurrences, all 5 epochs)
    "épargne":   "épargne",    # auto-lemma was "épargn" (4 usable epochs once fixed)
    "paradis":   "paradis",    # auto-lemma was "paradi" (4 usable epochs once fixed)
}


def _read_surface_forms(path: Path) -> list[str]:
    seen: dict[str, None] = {}  # preserves insertion order, dedups
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            w = line.strip().lower()
            if w:
                seen.setdefault(w, None)
    return list(seen.keys())


def _build_lemma_dict(surfaces: list[str]) -> dict[str, str]:
    """Lemmatize each surface form with spaCy fr.  Multiword entries are
    looked up by joining all token lemmas with a single space."""
    import spacy  # local import so importing this module is cheap when cached

    try:
        nlp = spacy.load("fr_core_news_lg", disable=["parser", "ner"])
    except OSError:
        nlp = spacy.load("fr_core_news_sm", disable=["parser", "ner"])

    out: dict[str, str] = {}
    for surface in surfaces:
        doc = nlp(surface)
        lemmas = [t.lemma_.lower() for t in doc if not t.is_punct and not t.is_space]
        out[surface] = " ".join(lemmas) if lemmas else surface
    return out


def _load_or_build() -> dict[str, str]:
    if not _TARGET_TXT.exists():
        raise FileNotFoundError(
            f"FR target list not found at {_TARGET_TXT}. "
            "Add the translated list first."
        )

    surfaces = _read_surface_forms(_TARGET_TXT)

    if _LEMMA_CACHE.exists():
        with open(_LEMMA_CACHE, "r", encoding="utf-8") as f:
            cached = json.load(f)
        if set(cached.keys()) == set(surfaces):
            return {s: cached[s] for s in surfaces}

    print(f"[lemma_dict_fr] Building lemma cache for {len(surfaces)} FR targets "
          f"(spaCy fr_core_news_lg)…")
    mapping = _build_lemma_dict(surfaces)
    os.makedirs(_LEMMA_CACHE.parent, exist_ok=True)
    with open(_LEMMA_CACHE, "w", encoding="utf-8") as f:
        json.dump(mapping, f, ensure_ascii=False, indent=2)
    print(f"[lemma_dict_fr] Cached → {_LEMMA_CACHE}")
    return mapping


LEMMA_DICT: dict[str, str] = _load_or_build()
LEMMA_DICT.update({k: v for k, v in OVERRIDES.items() if k in LEMMA_DICT})
TARGET_WORDS: list[str] = list(LEMMA_DICT.keys())
