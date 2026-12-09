"""Load 2026 paragraph corpora and build URI-aligned document groups."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from typing import Iterator

import pandas as pd

from config import EPOCHS

LANG_CODES = ("it", "fr", "es", "pt")
LANG_NAMES = {
    "it": "italian",
    "fr": "french",
    "es": "spanish",
    "pt": "portuguese",
}

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Prefer config.DATA_DIR on cluster (/data/sdutoi/vatican_data); fall back to
# local repo data/ when the 2026 parquet is not yet staged under DATA_DIR.
try:
    from config import DATA_DIR as _CONFIG_DATA_DIR
except ImportError:
    _CONFIG_DATA_DIR = os.path.join(REPO, "data")


def corpus_path(lang: str) -> str:
    if lang not in LANG_NAMES:
        raise ValueError(f"unknown lang {lang!r}")
    name = f"vatican_{LANG_NAMES[lang]}_corpus_2026.parquet"
    for root in (_CONFIG_DATA_DIR, os.path.join(REPO, "data")):
        path = os.path.join(root, name)
        if os.path.isfile(path):
            return path
    return os.path.join(_CONFIG_DATA_DIR, name)


@lru_cache(maxsize=4)
def load_paragraphs(lang: str) -> pd.DataFrame:
    """Paragraph-level rows for one language, stable sort order."""
    df = pd.read_parquet(
        corpus_path(lang),
        columns=["doc_id", "year", "text", "url", "uri", "doc_class", "author"],
    )
    return df.sort_values(["year", "doc_id"]).reset_index(drop=True)


def epoch_of(year: int) -> str:
    for name, (y0, y1) in EPOCHS.items():
        if y0 <= year <= y1:
            return name
    return "2025_26" if year > 2024 else "pre"


@dataclass(frozen=True)
class AlignedDoc:
    uri: str
    year: int
    doc_class: str
    paragraphs: dict[str, list[str]]  # lang -> ordered paragraph texts


def iter_aligned_docs(
    langs: tuple[str, ...] = LANG_CODES,
    min_langs: int | None = None,
    year_min: int | None = None,
    year_max: int | None = None,
) -> Iterator[AlignedDoc]:
    """Yield documents whose URI appears in at least min_langs corpora."""
    min_langs = min_langs or len(langs)
    by_uri: dict[str, dict[str, pd.DataFrame]] = {lang: {} for lang in langs}
    uri_sets: dict[str, set[str]] = {}

    for lang in langs:
        df = load_paragraphs(lang)
        if year_min is not None:
            df = df[df["year"] >= year_min]
        if year_max is not None:
            df = df[df["year"] <= year_max]
        for uri, grp in df.groupby("uri", sort=False):
            by_uri[lang][uri] = grp
        uri_sets[lang] = set(by_uri[lang])

    eligible: set[str] = set()
    for combo in combinations(langs, min_langs):
        eligible |= set.intersection(*[uri_sets[c] for c in combo])

    for uri in sorted(eligible):
        present = [lang for lang in langs if uri in by_uri[lang]]
        if len(present) < min_langs:
            continue
        frames = {lang: by_uri[lang][uri] for lang in present}
        year = int(next(iter(frames.values()))["year"].iloc[0])
        doc_class = str(next(iter(frames.values()))["doc_class"].iloc[0])
        paragraphs = {lang: grp["text"].astype(str).tolist() for lang, grp in frames.items()}
        yield AlignedDoc(uri=uri, year=year, doc_class=doc_class, paragraphs=paragraphs)


def alignment_counts(
    langs: tuple[str, ...] = LANG_CODES,
    year_min: int | None = None,
    year_max: int | None = None,
) -> dict[str, int]:
    """URI counts for each language and n-way intersections."""
    uri_sets = {}
    for lang in langs:
        df = load_paragraphs(lang)
        if year_min is not None:
            df = df[df["year"] >= year_min]
        if year_max is not None:
            df = df[df["year"] <= year_max]
        uri_sets[lang] = set(df["uri"].unique())

    out = {lang: len(s) for lang, s in uri_sets.items()}
    for n in range(2, len(langs) + 1):
        for combo in combinations(langs, n):
            key = "&".join(combo)
            out[key] = len(set.intersection(*[uri_sets[c] for c in combo]))
    return out
