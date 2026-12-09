"""Regenerate track_a/concept_crosswalk.json (auto + manual overrides)."""

from __future__ import annotations

import csv
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from track_a.crosswalk import (
    CROSSWALK_PATH,
    OVERRIDES_PATH,
    build_crosswalk,
    crosswalk_coverage,
    override_status,
)
from track_a.forms import load_word_specs


def main() -> None:
    # Bust any in-process cache by rebuilding from scratch.
    cw = build_crosswalk()
    with open(CROSSWALK_PATH, "w", encoding="utf-8") as f:
        json.dump(cw, f, ensure_ascii=False, indent=2, sort_keys=True)

    specs = load_word_specs("it", category="target")
    targets = list(specs)
    cov = crosswalk_coverage(targets)
    print(f"Wrote {CROSSWALK_PATH}")
    print(
        f"Mapped {cov['mapped']}/{cov['it_targets']} IT targets "
        f"({cov['unmapped']} unmapped)"
    )

    ov = json.load(open(OVERRIDES_PATH, encoding="utf-8")) if os.path.isfile(OVERRIDES_PATH) else {}
    n_force = len(ov.get("force", {}))
    n_drop = len(ov.get("drop", []))
    print(f"Overrides: {n_force} force, {n_drop} drop")

    # Status table for review.
    out_csv = os.path.join(os.path.dirname(__file__), "crosswalk_status.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        wri = csv.DictWriter(
            f, fieldnames=["it", "status", "en", "fr", "es", "pt"]
        )
        wri.writeheader()
        for w in sorted(targets):
            st = override_status(w)
            entry = cw.get(w)
            if entry is None and st != "drop":
                st = "unmapped"
            wri.writerow(
                {
                    "it": w,
                    "status": st if entry or st == "drop" else "unmapped",
                    "en": entry["en"] if entry else "",
                    "fr": entry["fr"] if entry else "",
                    "es": entry["es"] if entry else "",
                    "pt": entry["pt"] if entry else "",
                }
            )
    print(f"Wrote {out_csv}")

    remaining = [w for w in targets if w not in cw and override_status(w) != "drop"]
    if remaining:
        print(f"Still unmapped (not dropped): {', '.join(remaining)}")


if __name__ == "__main__":
    main()
