"""
Parse the fresh 2026-08 VatPub scrape into per-language paragraph parquets.

No lemmatization: the v2 pipeline (surface-form matching, XL-LEXEME, LaBSE)
works on raw text only. Schema is a superset of the old parquets:
    doc_id, year, text            (identical to old — miners work unchanged)
  + url, uri, doc_class, author   (needed for Track A document alignment)

Usage:  python parse_corpus_2026.py [it fr es pt]
Input:  ~/vatpub/datasets/scrape_2026-08/<lang>/*.json
Output: data/vatican_<lang>_corpus_2026.parquet
"""

import json
import re
import sys
from pathlib import Path

import pandas as pd

SCRAPE = Path.home() / "vatpub/datasets/scrape_2026-08"
OUT = Path(__file__).resolve().parent / "data"
OUT.mkdir(exist_ok=True)

LANG_NAMES = {"it": "italian", "fr": "french", "es": "spanish", "pt": "portuguese"}

for lang in (sys.argv[1:] or ["it", "fr", "es", "pt"]):
    files = sorted((SCRAPE / lang).glob("*.json"))
    print(f"[{lang}] {len(files)} documents …", flush=True)
    rows, skipped = [], 0
    for fp in files:
        try:
            doc = json.loads(fp.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            skipped += 1
            continue
        year = None
        if doc.get("date"):
            try:
                year = int(str(doc["date"]).split("-")[0])
            except ValueError:
                pass
        if year is None:
            # fallback chain: vatican.va filenames embed _yyyymmdd_; some
            # paths have a /yyyy/ segment; historical docs (esp. pre-1900,
            # date field = "unknown") spell the year in the URL slug
            # (…-30-novembre-1839.html) or in the title.
            url = doc.get("url", "")
            m = (re.search(r"_((?:18|19|20)\d{2})\d{4}_", url)
                 or re.search(r"/((?:18|19|20)\d{2})/", url)
                 or re.search(r"[-_.]((?:18|19|20)\d{2})(?:[-_.]|\.html?$)",
                              url.rsplit("/", 1)[-1])
                 or re.search(r"\b((?:18|19|20)\d{2})\b",
                              str(doc.get("title", ""))))
            if m:
                year = int(m.group(1))
        if year is None or not 1800 <= year <= 2030:
            skipped += 1
            continue
        # language-neutral URI = join key for cross-language document alignment
        uri = (doc.get("url") or "").replace(f"/{lang}/", "/<lang>/")
        for p in doc.get("paragraphs", []):
            text = (p.get("text") or "").strip()
            if not text:
                continue
            rows.append({
                "doc_id": doc.get("id", fp.stem),
                "year": year,
                "text": text,
                "url": doc.get("url", ""),
                "uri": uri,
                "doc_class": doc.get("class", ""),
                "author": doc.get("author", ""),
            })
    df = (pd.DataFrame(rows).sort_values(["year", "doc_id"])
          .reset_index(drop=True))
    out = OUT / f"vatican_{LANG_NAMES[lang]}_corpus_2026.parquet"
    df.to_parquet(out, index=False)
    print(f"[{lang}] {len(df)} paragraphs, years {df.year.min()}–{df.year.max()}, "
          f"{skipped} docs skipped (bad JSON / no date) → {out.name}", flush=True)
