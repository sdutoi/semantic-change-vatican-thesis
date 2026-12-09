"""Surface-form lists and target-presence checks (mirrors phase1 v2)."""

from __future__ import annotations

import json
import os
import re
import unicodedata
from functools import lru_cache

VERB_ENDINGS = {
    "it": ("are", "ere", "ire", "rre", "arsi", "ersi", "irsi"),
    "fr": ("er", "ir", "re", "oir"),
    "es": ("ar", "er", "ir", "arse", "erse", "irse"),
    "pt": ("ar", "er", "ir", "or"),
}


def _nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


@lru_cache(maxsize=8)
def load_surface_forms(lang: str) -> dict[str, dict]:
    path = os.path.join(
        os.path.dirname(os.path.dirname(__file__)),
        "word_lists",
        f"surface_forms_{lang}.json",
    )
    with open(path, encoding="utf-8") as f:
        return json.load(f)["words"]


def word_forms(spec: dict) -> set[str]:
    forms = ({_nfc(f) for f in spec["forms"]} | {_nfc(f) for f in spec["manual_add"]}) - {
        _nfc(f) for f in spec["manual_block"]
    }
    return {f.lower() for f in forms}


def load_word_specs(lang: str, category: str = "target") -> dict[str, dict]:
    """Return {canonical_word: {forms, is_verb}} for one category."""
    raw = load_surface_forms(lang)
    out: dict[str, dict] = {}
    for word, spec in raw.items():
        if spec["category"] != category:
            continue
        out[word] = {
            "forms": word_forms(spec),
            "is_verb": spec["lemma"].endswith(VERB_ENDINGS[lang]),
        }
    return out


def compile_target_pattern(forms: set[str]) -> re.Pattern[str]:
    alt = "|".join(sorted(re.escape(f) for f in forms))
    return re.compile(r"\b(?:" + alt + r")\b", re.IGNORECASE)


def contains_target(text: str, forms: set[str]) -> tuple[bool, str | None]:
    if not text or not forms:
        return False, None
    pat = compile_target_pattern(forms)
    m = pat.search(text)
    if not m:
        return False, None
    return True, m.group(0).lower()
