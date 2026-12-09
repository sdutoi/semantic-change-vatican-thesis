"""Best-effort IT lexeme -> {fr, es, pt, en} canonical word mapping."""

from __future__ import annotations

import csv
import json
import os
import unicodedata
from difflib import SequenceMatcher
from functools import lru_cache

from track_a.forms import load_surface_forms, word_forms

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TARGET_DIR = os.path.join(REPO, "VatPub", "target_lists")
CROSSWALK_PATH = os.path.join(os.path.dirname(__file__), "concept_crosswalk.json")
OVERRIDES_PATH = os.path.join(os.path.dirname(__file__), "crosswalk_overrides.json")
FUZZY_THRESHOLD = 0.78  # raised: weaker hits must go through overrides


def _nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def _strip_acc(s: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn"
    ).lower()


def _similar(a: str, b: str) -> float:
    return SequenceMatcher(None, _strip_acc(a), _strip_acc(b)).ratio()


def _read_lines(name: str) -> list[str]:
    with open(os.path.join(TARGET_DIR, name), encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def _aligned_quadruples() -> list[dict[str, str]]:
    en = _read_lines("en.txt")
    fr = _read_lines("fr.txt")
    es = _read_lines("es.txt")
    pt = _read_lines("pt.txt")
    pt = pt[:86] + ["máquinas"] + pt[86:]
    n = min(len(en), len(fr), len(es), len(pt))
    return [
        {"en": en[i], "fr": fr[i], "es": es[i], "pt": pt[i]}
        for i in range(n)
    ]


def _list_concepts() -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    path = os.path.join(REPO, "word_lists", "it_targets_concepts_clean.csv")
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            forms = {_nfc(x.strip()).lower() for x in row["word_list"].split(",") if x.strip()}
            out[_nfc(row["concept"])] = forms
    return out


def _best_bundle(it_word: str, bundles: list[dict[str, str]]) -> dict[str, str] | None:
    best_score = 0.0
    best_bundle = None
    for bundle in bundles:
        score = max(_similar(it_word, bundle[lang]) for lang in ("fr", "es", "pt"))
        if score > best_score:
            best_score = score
            best_bundle = bundle
    if best_score >= FUZZY_THRESHOLD:
        return best_bundle
    return None


def build_crosswalk() -> dict[str, dict[str, str]]:
    """Map IT surface_forms keys to line-aligned en/fr/es/pt glosses."""
    bundles = _aligned_quadruples()
    it_words = {
        k: v
        for k, v in load_surface_forms("it").items()
        if v["category"] == "target"
    }
    concepts = _list_concepts()

    bundle_by_token: dict[str, dict[str, str]] = {}
    for bundle in bundles:
        for word in bundle.values():
            bundle_by_token[_nfc(word).lower()] = bundle

    crosswalk: dict[str, dict[str, str]] = {}

    def _assign(it_word: str, bundle: dict[str, str]) -> None:
        crosswalk[it_word] = {
            "en": bundle["en"],
            "fr": bundle["fr"],
            "es": bundle["es"],
            "pt": bundle["pt"],
        }

    for it_word in sorted(it_words):
        wl = _nfc(it_word).lower()
        if wl in bundle_by_token:
            _assign(it_word, bundle_by_token[wl])
            continue

        concept_forms = concepts.get(it_word, {wl})
        hit = concept_forms & set(bundle_by_token)
        if hit:
            _assign(it_word, bundle_by_token[next(iter(hit))])
            continue

        for concept, forms in concepts.items():
            if wl in forms or forms & word_forms(it_words[it_word]):
                overlap = forms & set(bundle_by_token)
                if overlap:
                    _assign(it_word, bundle_by_token[next(iter(overlap))])
                    break
        if it_word in crosswalk:
            continue

        # Fuzzy cognate match against aligned FR/ES/PT list tokens.
        bundle = _best_bundle(it_word, bundles)
        if bundle is not None:
            _assign(it_word, bundle)
            continue

        # Try concept names of the list too (may differ from lexeme key).
        for concept, forms in concepts.items():
            if wl not in forms and not (forms & word_forms(it_words[it_word])):
                continue
            bundle = _best_bundle(concept, bundles)
            if bundle is not None:
                _assign(it_word, bundle)
                break

    return _apply_overrides(crosswalk)


def _load_overrides() -> dict:
    if not os.path.isfile(OVERRIDES_PATH):
        return {"force": {}, "drop": []}
    with open(OVERRIDES_PATH, encoding="utf-8") as f:
        return json.load(f)


def _apply_overrides(crosswalk: dict[str, dict[str, str]]) -> dict[str, dict[str, str]]:
    """Force manual mappings and remove dropped words."""
    ov = _load_overrides()
    out = dict(crosswalk)
    for it_word, bundle in ov.get("force", {}).items():
        out[it_word] = {
            "en": bundle["en"],
            "fr": bundle["fr"],
            "es": bundle["es"],
            "pt": bundle["pt"],
        }
    for it_word in ov.get("drop", []):
        out.pop(it_word, None)
    return out


def override_status(it_word: str) -> str:
    ov = _load_overrides()
    if it_word in ov.get("force", {}):
        return "force"
    if it_word in ov.get("drop", []):
        return "drop"
    return "auto"


@lru_cache(maxsize=1)
def load_crosswalk() -> dict[str, dict[str, str]]:
    if os.path.isfile(CROSSWALK_PATH):
        with open(CROSSWALK_PATH, encoding="utf-8") as f:
            return json.load(f)
    cw = build_crosswalk()
    with open(CROSSWALK_PATH, "w", encoding="utf-8") as f:
        json.dump(cw, f, ensure_ascii=False, indent=2, sort_keys=True)
    return cw


def mapped_word(it_word: str, lang: str) -> str | None:
    entry = load_crosswalk().get(it_word)
    if not entry:
        return None
    return entry.get(lang)


def crosswalk_coverage(it_words: list[str]) -> dict[str, int]:
    cw = load_crosswalk()
    mapped = sum(1 for w in it_words if w in cw)
    return {"it_targets": len(it_words), "mapped": mapped, "unmapped": len(it_words) - mapped}
