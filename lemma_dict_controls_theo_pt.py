"""
Portuguese THEOLOGICAL INVARIANT-word lemma dictionary.

Mirrors ``lemma_dict_controls_theo_es`` — 27 theological Portuguese terms
(e.g. trindade, sacramento) that are doctrinally stable across all eras
and serve as the theological half of the M_iso control pool.

Source of truth: ``VatPub/target_lists/pt_controls_theo.txt``
Cached lemmas  : ``VatPub/target_lists/pt_controls_theo_lemmas.json``

Public API::

    from lemma_dict_controls_theo_pt import LEMMA_DICT, TARGET_WORDS, CONTROL_WORDS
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
_TARGET_TXT  = _REPO_ROOT / "VatPub" / "target_lists" / "pt_controls_theo.txt"
_LEMMA_CACHE = _REPO_ROOT / "VatPub" / "target_lists" / "pt_controls_theo_lemmas.json"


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
            f"PT theological controls list not found at {_TARGET_TXT}.\n"
            "Create it by translating the 27 Italian theological invariants from\n"
            "VatPub/target_lists/fr_controls_theo.txt into Portuguese."
        )
    surfaces = _read_surface_forms(_TARGET_TXT)
    if _LEMMA_CACHE.exists():
        with open(_LEMMA_CACHE, "r", encoding="utf-8") as f:
            cached = json.load(f)
        if set(cached.keys()) == set(surfaces):
            return {s: cached[s] for s in surfaces}
    print(f"[lemma_dict_controls_theo_pt] Building lemma cache for {len(surfaces)} "
          "PT theological controls…")
    mapping = _build_lemma_dict(surfaces)
    os.makedirs(_LEMMA_CACHE.parent, exist_ok=True)
    with open(_LEMMA_CACHE, "w", encoding="utf-8") as f:
        json.dump(mapping, f, ensure_ascii=False, indent=2)
    print(f"[lemma_dict_controls_theo_pt] Cached → {_LEMMA_CACHE}")
    return mapping


LEMMA_DICT:    dict[str, str] = _load_or_build()
TARGET_WORDS:  list[str]      = list(LEMMA_DICT.keys())
CONTROL_WORDS: list[str]      = TARGET_WORDS
