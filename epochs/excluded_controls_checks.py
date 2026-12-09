"""Keyword counts quoted for the controls removed by the vetting rule (app:excluded-controls).

The definitions of the sixteen removed concrete controls were read by a language model
(Claude Fable 5.2, one pass, 5 Dec).  The grouping in the appendix is that reading.  Only the
counts below are quoted as numbers, and they are keyword counts on definition_clean,
not an annotation.

Usage:
    python epochs/excluded_controls_checks.py            # print the counts per epoch
    python epochs/excluded_controls_checks.py --show     # also list the matching definitions
"""
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
K50 = os.path.join(HERE, "..", "epochs_v2", "k50")
EPOCHS = ["1800_1890", "1891_1958", "1959_1978", "1979_2012", "2013_2024", "2025_2026"]

# (word, what is counted, pattern on the lower-cased definition)
CHECKS = [
    ("cavallo", "a cavallo tra: between two periods",
     r"^(?:tra|fra)\b|cavallo (?:tra|fra)\b|compreso tra|passaggio tra|posizione di passaggio"
     r"|periodo di (?:passaggio|transizione)|al confine tra|a metà tra"),
    ("terzo", "terzo millennio", r"millenni|mille anni"),
    ("mille", "grazie mille: thanks", r"grazie|ringrazi|gratitudine"),
    ("mille", "a thousand years, a millennium", r"millenni|mille anni|\banni\b"),
]


def main():
    d = pd.read_csv(os.path.join(K50, "definitions_epochs_controls.csv"))
    show = "--show" in sys.argv[1:]
    for word, what, pat in CHECKS:
        cells = []
        for e in EPOCHS:
            g = d[(d.word == word) & (d.epoch == e)]
            hit = g.definition_clean.str.lower().str.contains(pat, regex=True)
            cells.append(f"{e} {int(hit.sum())}/{len(g)}")
            if show:
                for x in g[hit].definition_clean:
                    print(f"    [{word} {e}] {x}")
        print(f"{word}: {what}: " + "; ".join(cells))


if __name__ == "__main__":
    main()
