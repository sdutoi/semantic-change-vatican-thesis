"""
Spanish CONCRETE CONTROL-word lemma dictionary.

Mirrors ``lemma_dict_controls_fr`` — 45 concrete Spanish nouns (e.g.
muro→muro, puerta→puerta) that serve as the negative baseline for the
M_iso noise floor.

Source of truth: ``VatPub/target_lists/es_controls.txt``
Cached lemmas  : ``VatPub/target_lists/es_controls_lemmas.json``

TODO: create es_controls.txt by translating the 45 Italian concrete
nouns from ``VatPub/target_lists/fr_controls.txt`` (already done for FR).

Public API::

    from lemma_dict_controls_es import LEMMA_DICT, TARGET_WORDS, CONTROL_WORDS
"""
from __future__ import annotations

import json
import os
from pathlib import Path

_REPO_ROOT   = Path(__file__).resolve().parent
_TARGET_TXT  = _REPO_ROOT / "VatPub" / "target_lists" / "es_controls.txt"
_LEMMA_CACHE = _REPO_ROOT / "VatPub" / "target_lists" / "es_controls_lemmas.json"


def _read_surface_forms(path: Path) -> list[str]:
    seen: dict[str, None] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            w = line.strip().lower()
            if w:
                seen.setdefault(w, None)
    return list(seen.keys())


def _build_lemma_dict(surfaces: list[str]) -> dict[str, str]:
    import spacy
    try:
        nlp = spacy.load("es_core_news_lg", disable=["parser", "ner"])
    except OSError:
        nlp = spacy.load("es_core_news_sm", disable=["parser", "ner"])
    out: dict[str, str] = {}
    for surface in surfaces:
        doc = nlp(surface)
        lemmas = [t.lemma_.lower() for t in doc if not t.is_punct and not t.is_space]
        out[surface] = " ".join(lemmas) if lemmas else surface
    return out


def _load_or_build() -> dict[str, str]:
    if not _TARGET_TXT.exists():
        raise FileNotFoundError(
            f"ES concrete controls list not found at {_TARGET_TXT}.\n"
            "Create it by translating the 45 Italian concrete nouns from\n"
            "VatPub/target_lists/fr_controls.txt into Spanish."
        )
    surfaces = _read_surface_forms(_TARGET_TXT)
    if _LEMMA_CACHE.exists():
        with open(_LEMMA_CACHE, "r", encoding="utf-8") as f:
            cached = json.load(f)
        if set(cached.keys()) == set(surfaces):
            return {s: cached[s] for s in surfaces}
    print(f"[lemma_dict_controls_es] Building lemma cache for {len(surfaces)} "
          "ES concrete controls…")
    mapping = _build_lemma_dict(surfaces)
    os.makedirs(_LEMMA_CACHE.parent, exist_ok=True)
    with open(_LEMMA_CACHE, "w", encoding="utf-8") as f:
        json.dump(mapping, f, ensure_ascii=False, indent=2)
    print(f"[lemma_dict_controls_es] Cached → {_LEMMA_CACHE}")
    return mapping


LEMMA_DICT:   dict[str, str] = _load_or_build()
TARGET_WORDS: list[str]      = list(LEMMA_DICT.keys())
CONTROL_WORDS: list[str]     = TARGET_WORDS
