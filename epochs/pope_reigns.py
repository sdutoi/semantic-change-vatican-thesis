"""
Pope reign windows + author-year consistency gate (per-pope split, check 1).

The 2026 corpus attributes some paragraphs to popes with years far outside
their pontificate (e.g. Pius XII docs dated 2007) — commemorations,
republications, or scrape-date artifacts. Any per-pope cell must exclude
those rows, so this module is the single source of truth for reign windows
and provides the gate used by the context→pope mapping.

Keys match the corpus `author` column verbatim (note "Gregorius XVI").
Windows are year-granular and inclusive; transition years are shared by
both popes (e.g. 1978 is valid for Paul VI, John Paul I and John Paul II).

Run directly for a corpus audit:
    python epochs/pope_reigns.py
"""

import os
import sys

# (start_year, end_year) inclusive; 9999 = current pontificate
REIGNS: dict[str, tuple[int, int]] = {
    "Pius VII":      (1800, 1823),
    "Leo XII":       (1823, 1829),
    "Pius VIII":     (1829, 1830),
    "Gregorius XVI": (1831, 1846),
    "Pius IX":       (1846, 1878),
    "Leo XIII":      (1878, 1903),
    "Pius X":        (1903, 1914),
    "Benedict XV":   (1914, 1922),
    "Pius XI":       (1922, 1939),
    "Pius XII":      (1939, 1958),
    "John XXIII":    (1958, 1963),
    "Paul VI":       (1963, 1978),
    "John Paul I":   (1978, 1978),
    "John Paul II":  (1978, 2005),
    "Benedict XVI":  (2005, 2013),
    "Francis":       (2013, 2025),
    "Leo XIV":       (2025, 9999),
}


def reign_ok(author: str, year: int) -> bool:
    """True iff `year` falls inside the author's pontificate window.

    Unknown authors fail closed: they are never valid pope cells.
    """
    win = REIGNS.get(author)
    return win is not None and win[0] <= year <= win[1]


def _audit() -> None:
    import pandas as pd

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from config import CORPUS_PARQUET  # noqa: E402

    corpus_path = CORPUS_PARQUET
    if not os.path.exists(corpus_path):
        alt = corpus_path.replace(".parquet", "_2026.parquet")
        if os.path.exists(alt):
            corpus_path = alt
    df = pd.read_parquet(
        corpus_path, columns=["author", "year", "doc_class", "url"]
    )
    unknown = sorted(set(df["author"]) - set(REIGNS))
    if unknown:
        print(f"⚠  authors missing from REIGNS: {unknown}")

    df["ok"] = [reign_ok(a, y) for a, y in zip(df["author"], df["year"])]
    bad = df[~df["ok"]]

    print(f"corpus paragraphs: {len(df):,}")
    print(f"pass reign gate:   {df['ok'].sum():,} ({df['ok'].mean():.1%})")
    print(f"violations:        {len(bad):,}\n")

    if len(bad):
        summary = (
            bad.groupby("author")
            .agg(paras=("year", "size"), y_min=("year", "min"),
                 y_max=("year", "max"))
            .sort_values("paras", ascending=False)
        )
        print("violations by author:")
        print(summary.to_string(), "\n")
        print("violating doc_class counts:",
              bad["doc_class"].value_counts().to_dict(), "\n")
        print("sample violating docs (one per author):")
        for author, grp in bad.groupby("author"):
            r = grp.iloc[0]
            print(f"  {author:<14} year={r['year']}  {r['doc_class']:<12} "
                  f"{r['url']}")


if __name__ == "__main__":
    _audit()
