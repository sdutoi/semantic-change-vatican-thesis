"""
French theological-invariant control lemma dictionary.

Mirrors ``lemma_dict_controls_theo_it`` — 27 register-matched controls
whose referents are dogmatically fixed across 1800–2024 (Persons of
the Trinity, sacraments, scriptural figures, eschatology).  Pruning
rule and rationale are documented in the IT counterpart; this is the
direct FR translation of the retained 27.

Source of truth: ``VatPub/target_lists/fr_controls_theo.txt``.
Cached lemmas:   ``VatPub/target_lists/fr_controls_theo_lemmas.json``.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent
_TARGET_TXT  = _REPO_ROOT / "VatPub" / "target_lists" / "fr_controls_theo.txt"
_LEMMA_CACHE = _REPO_ROOT / "VatPub" / "target_lists" / "fr_controls_theo_lemmas.json"

# spaCy fr_core_news_lg mis-lemmatises a few proper nouns / latinate forms.
# Override those manually so the corpus lookup matches what
# parse_and_lemmatize_fr produced.
_LEMMA_OVERRIDES: dict[str, str] = {
    "marie":   "marie",    # else lemmatised as the verb "marier"
    "paradis": "paradis",  # else wrongly de-pluralised to "paradi"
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
    import spacy
    try:
        nlp = spacy.load("fr_core_news_lg", disable=["parser", "ner"])
    except OSError:
        nlp = spacy.load("fr_core_news_sm", disable=["parser", "ner"])
    out: dict[str, str] = {}
    for surface in surfaces:
        if surface in _LEMMA_OVERRIDES:
            out[surface] = _LEMMA_OVERRIDES[surface]
            continue
        doc = nlp(surface)
        lemmas = [t.lemma_.lower() for t in doc if not t.is_punct and not t.is_space]
        out[surface] = " ".join(lemmas) if lemmas else surface
    return out


def _load_or_build() -> dict[str, str]:
    if not _TARGET_TXT.exists():
        raise FileNotFoundError(f"FR theo-controls list not found at {_TARGET_TXT}.")
    surfaces = _read_surface_forms(_TARGET_TXT)
    if _LEMMA_CACHE.exists():
        with open(_LEMMA_CACHE, "r", encoding="utf-8") as f:
            cached = json.load(f)
        if set(cached.keys()) == set(surfaces):
            return {s: cached[s] for s in surfaces}
    print(f"[lemma_dict_controls_theo_fr] Building lemma cache for "
          f"{len(surfaces)} FR theo-control words (spaCy fr_core_news_lg)…")
    mapping = _build_lemma_dict(surfaces)
    os.makedirs(_LEMMA_CACHE.parent, exist_ok=True)
    with open(_LEMMA_CACHE, "w", encoding="utf-8") as f:
        json.dump(mapping, f, ensure_ascii=False, indent=2)
    print(f"[lemma_dict_controls_theo_fr] Cached → {_LEMMA_CACHE}")
    return mapping


LEMMA_DICT: dict[str, str] = _load_or_build()
TARGET_WORDS: list[str] = list(LEMMA_DICT.keys())
CONTROL_WORDS: list[str] = TARGET_WORDS
