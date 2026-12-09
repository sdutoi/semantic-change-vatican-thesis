"""
Portuguese target-word lemma dictionary  (PT pipeline).

Source of truth: ``VatPub/target_lists/pt.txt`` (one surface form per line,
translated from the Italian target list).

On first import this module lemmatizes every surface form with spaCy
``pt_core_news_lg`` (falling back to ``pt_core_news_sm``) and caches the
result to ``VatPub/target_lists/pt_lemmas.json``.  Subsequent imports
just read the cache — no spaCy load cost.

Public API mirrors ``lemma_dict_es``::

    from lemma_dict_pt import LEMMA_DICT, TARGET_WORDS
    search_lemma = LEMMA_DICT[surface_form]
"""
from __future__ import annotations

import json
import os
from pathlib import Path


def _find_repo_root(start: Path) -> Path:
    """Walk up from `start` until a directory containing VatPub/target_lists
    is found. Makes this module resilient to being uploaded/moved into a
    subdirectory (e.g. accidentally placed inside pt_pipeline/ on the
    cluster) instead of assuming it always lives at the repo root."""
    cur = start
    for _ in range(6):
        if (cur / "VatPub" / "target_lists").is_dir():
            return cur
        if cur.parent == cur:
            break
        cur = cur.parent
    raise FileNotFoundError(
        f"Could not find VatPub/target_lists/ walking up from {start}. "
        "Make sure VatPub/target_lists/ has been uploaded to this machine."
    )


_REPO_ROOT   = _find_repo_root(Path(__file__).resolve().parent)
_TARGET_TXT  = _REPO_ROOT / "VatPub" / "target_lists" / "pt.txt"
_LEMMA_CACHE = _REPO_ROOT / "VatPub" / "target_lists" / "pt_lemmas.json"

# Manual override for a confirmed pt_core_news_lg lemmatizer quirk — the
# auto-lemmatizer produced "marer" (not even a real word) for "marido",
# so the word was NOT_MINED despite being common (3 usable epochs once
# fixed). See docs/investigated_results.md, "Finding 2" (2026-07-28).
OVERRIDES: dict[str, str] = {
    "marido": "marido",
}


def _read_surface_forms(path: Path) -> list[str]:
    seen: dict[str, None] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            w = line.strip().lower()
            if w:
                seen.setdefault(w, None)
    return list(seen.keys())


def _build_lemma_dict(surfaces: list[str]) -> dict[str, str]:
    """Lemmatize each surface form with spaCy pt.  Multiword entries are
    joined by a single space across all token lemmas."""
    import spacy

    try:
        nlp = spacy.load("pt_core_news_lg", disable=["parser", "ner"])
    except OSError:
        nlp = spacy.load("pt_core_news_sm", disable=["parser", "ner"])

    out: dict[str, str] = {}
    for surface in surfaces:
        doc = nlp(surface)
        lemmas = [t.lemma_.lower() for t in doc if not t.is_punct and not t.is_space]
        out[surface] = " ".join(lemmas) if lemmas else surface
    return out


def _load_or_build() -> dict[str, str]:
    if not _TARGET_TXT.exists():
        raise FileNotFoundError(
            f"PT target list not found at {_TARGET_TXT}."
        )

    surfaces = _read_surface_forms(_TARGET_TXT)

    if _LEMMA_CACHE.exists():
        with open(_LEMMA_CACHE, "r", encoding="utf-8") as f:
            cached = json.load(f)
        if set(cached.keys()) == set(surfaces):
            return {s: cached[s] for s in surfaces}

    print(f"[lemma_dict_pt] Building lemma cache for {len(surfaces)} PT targets "
          f"(spaCy pt_core_news_lg)…")
    mapping = _build_lemma_dict(surfaces)
    os.makedirs(_LEMMA_CACHE.parent, exist_ok=True)
    with open(_LEMMA_CACHE, "w", encoding="utf-8") as f:
        json.dump(mapping, f, ensure_ascii=False, indent=2)
    print(f"[lemma_dict_pt] Cached → {_LEMMA_CACHE}")
    return mapping


LEMMA_DICT: dict[str, str]  = _load_or_build()
LEMMA_DICT.update({k: v for k, v in OVERRIDES.items() if k in LEMMA_DICT})
TARGET_WORDS: list[str]     = list(LEMMA_DICT.keys())
