"""
Track A retrieval dry run.
==========================

Sample Italian target hits from aligned documents, retrieve parallel passages
in FR/ES/PT with LaBSE + target-presence gating, and write a diagnostics CSV.

Usage:
    python track_a/dry_run_retrieval.py [--words democrazia,mercato] [--hits 40] [--year-min 1979]
"""

from __future__ import annotations

import argparse
import os
import random
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd
import spacy

from config import CONTEXT_WINDOW_RADIUS, set_all_seeds

SPACY_MODEL = "it_core_news_sm"
from track_a.corpus import LANG_CODES, iter_aligned_docs
from track_a.crosswalk import crosswalk_coverage, load_crosswalk, mapped_word
from track_a.forms import compile_target_pattern, load_word_specs, word_forms, load_surface_forms
from track_a.retrieval import PassageRetriever


def _extract_it_hit(nlp, text: str, forms: set[str]) -> tuple[str, int, str] | None:
    doc = nlp(text)
    pat = compile_target_pattern(forms)
    target_idx = -1
    matched = None
    for i, tok in enumerate(doc):
        if pat.search(tok.text):
            target_idx = i
            matched = tok.text.lower()
            break
    if target_idx == -1:
        return None
    start = max(0, target_idx - CONTEXT_WINDOW_RADIUS)
    end = min(len(doc), target_idx + CONTEXT_WINDOW_RADIUS + 1)
    window = " ".join(t.text for t in doc[start:end])
    window = re.sub(r"\s+([.,;:?!])", r"\1", window)
    return window, target_idx, matched


def _target_forms_for_lang(it_word: str, lang: str) -> set[str]:
    mapped = mapped_word(it_word, lang)
    if not mapped:
        return set()
    sf = load_surface_forms(lang)
    if mapped not in sf:
        # Fall back to the canonical aligned-list token itself.
        return {mapped.lower()}
    return word_forms(sf[mapped])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--words", default="", help="comma-separated IT words")
    parser.add_argument("--hits", type=int, default=40, help="max sampled hits total")
    parser.add_argument("--year-min", type=int, default=1979)
    parser.add_argument("--min-langs", type=int, default=4)
    parser.add_argument("--sim-threshold", type=float, default=0.55)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="track_a/dry_run_retrieval.csv")
    args = parser.parse_args()

    it_specs = load_word_specs("it", category="target")
    if args.words.strip():
        keep = {w.strip() for w in args.words.split(",")}
        it_specs = {k: v for k, v in it_specs.items() if k in keep}

    cov = crosswalk_coverage(list(it_specs))
    print(f"Crosswalk: {cov['mapped']}/{cov['it_targets']} IT targets mapped")

    nlp = spacy.load(SPACY_MODEL, disable=["parser", "ner", "lemmatizer"])
    retriever = PassageRetriever(sim_threshold=args.sim_threshold)
    rng = random.Random(args.seed)

    # Collect candidate hits.
    candidates = []
    for doc in iter_aligned_docs(min_langs=args.min_langs, year_min=args.year_min):
        it_paras = doc.paragraphs["it"]
        for it_word, spec in it_specs.items():
            if mapped_word(it_word, "fr") is None:
                continue
            pat = compile_target_pattern(spec["forms"])
            for para_idx, text in enumerate(it_paras):
                if pat.search(text):
                    candidates.append((it_word, doc, para_idx, text))
                    break

    rng.shuffle(candidates)
    candidates = candidates[: args.hits]
    print(f"Sampled {len(candidates)} IT hits from aligned docs (year>={args.year_min})")

    rows = []
    for it_word, doc, para_idx, it_para in candidates:
        hit = _extract_it_hit(nlp, it_para, it_specs[it_word]["forms"])
        if hit is None:
            continue
        it_window, _, it_mf = hit
        equal = len({len(doc.paragraphs[l]) for l in doc.paragraphs}) == 1
        base = {
            "uri": doc.uri,
            "year": doc.year,
            "doc_class": doc.doc_class,
            "it_word": it_word,
            "it_para_idx": para_idx,
            "it_matched_form": it_mf,
            "equal_para_counts": equal,
        }
        for lang in ("fr", "es", "pt"):
            forms = _target_forms_for_lang(it_word, lang)
            if not forms:
                rows.append(
                    {
                        **base,
                        "lang": lang,
                        "kept": False,
                        "reason": "unmapped",
                        "similarity": None,
                        "method": None,
                        "target_para_idx": None,
                        "target_matched_form": None,
                    }
                )
                continue
            result = retriever.retrieve(
                source_text=it_window,
                source_para_idx=para_idx,
                target_paragraphs=doc.paragraphs[lang],
                target_forms=forms,
                equal_counts=equal,
            )
            rows.append(
                {
                    **base,
                    "lang": lang,
                    "kept": result.kept,
                    "reason": result.reason,
                    "similarity": round(result.similarity, 4),
                    "method": result.method,
                    "target_para_idx": result.target_para_idx,
                    "target_matched_form": result.matched_form,
                }
            )

    out = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    out.to_csv(args.out, index=False)

    if len(out):
        print("\n== Keep rates by language ==")
        summary = out.groupby("lang")["kept"].mean()
        print(summary.to_string())
        print("\n== Drop reasons ==")
        print(out.groupby(["lang", "reason"]).size().to_string())
    print(f"\nWrote {args.out}")
