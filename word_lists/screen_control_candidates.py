"""
Screen control-candidate lemmas for epoch coverage in the 2026 IT corpus.

For each candidate (word_lists/control_candidates_it.py) count, per epoch,
the paragraphs containing any naive inflection of the lemma (whole-token
match). Mining keeps SAMPLES_PER_EPOCH=50 diverse contexts per cell and its
keep-rate is < 1, so a candidate needs comfortably more than 50 raw hits in
its *thinnest* epoch (1800–1890 is usually binding).

Naive inflections (nouns/adjs): -o -> -i | -a -> -e/-i | -e -> -i, plus
c/g-insertion handled by build_surface_forms.py later — undercounting here is
conservative, never inflating. Verbs are counted by infinitive + common stem
endings, which badly undercounts; verbs that fail the screen are re-checkable
at mining time.

Output: word_lists/control_candidates_screen_it.csv
        + a ready-to-paste LEMMA_DICT snippet for the survivors.

Run:  ~/anaconda3/envs/vatpub/bin/python word_lists/screen_control_candidates.py
"""

import json
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

import config
from control_candidates_it import CANDIDATES, LEMMA_OVERRIDES

# Tiering (calibrated against the incumbent 70 controls, whose *median*
# 1800-1890 count is 25 — all-epoch abundance is not the incumbent standard,
# and affine_drift fits per transition on words with BOTH cells, so a control
# contributes wherever it has coverage):
#   all_epochs : min count over all 5 epochs >= 60  (stronger than incumbents)
#   modern     : min count over 1959+ epochs >= 100 (floor power where the
#                scaled rerun / Track A live; early cells are a free bonus)
MIN_ALL_EPOCHS = 60
MIN_MODERN = 100
MODERN_EPOCHS = ["1959_1978", "1979_2012", "2013_2024"]

TOKEN_RE = re.compile(r"[a-zà-öø-ÿœ]+", re.IGNORECASE)

VERB_ENDINGS = ("are", "ere", "ire")


def _nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def naive_forms(lemma: str, cat: str) -> set[str]:
    lemma = _nfc(lemma.lower())
    forms = {lemma}
    if cat == "verb" or lemma.endswith(VERB_ENDINGS) and cat == "verb":
        stem = lemma[:-3]
        # very partial: present 3sg/3pl + past participle m/f — screen-only
        if lemma.endswith("are"):
            forms |= {stem + s for s in ("a", "ano", "ato", "ata", "ati", "ate")}
        elif lemma.endswith("ere"):
            forms |= {stem + s for s in ("e", "ono", "uto", "uta", "uti", "ute")}
        else:
            forms |= {stem + s for s in ("e", "ono", "ito", "ita", "iti", "ite")}
        return forms
    if cat == "adj":
        if lemma.endswith("o"):
            forms |= {lemma[:-1] + s for s in ("a", "i", "e")}
        elif lemma.endswith("e"):
            forms.add(lemma[:-1] + "i")
        return forms
    # nouns
    if lemma.endswith("o"):
        forms.add(lemma[:-1] + "i")
    elif lemma.endswith("a"):
        forms |= {lemma[:-1] + "e", lemma[:-1] + "i"}
    elif lemma.endswith("e"):
        forms.add(lemma[:-1] + "i")
    return forms


def main() -> None:
    # exclusions: everything already in the curated surface-form list
    with open(HERE / "surface_forms_it.json", encoding="utf-8") as f:
        existing = set(json.load(f)["words"])

    words = {}
    dropped = []
    for key, cat in CANDIDATES.items():
        lemma = LEMMA_OVERRIDES.get(key, key)
        if lemma in existing or key in existing:
            dropped.append(lemma)
            continue
        words[key] = (lemma, cat, naive_forms(lemma, cat))
    if dropped:
        print(f"excluded {len(dropped)} candidates already in "
              f"surface_forms_it.json: {', '.join(sorted(dropped))}")
    print(f"screening {len(words)} candidates")

    form2words = defaultdict(list)
    for key, (_, _, forms) in words.items():
        for fm in forms:
            form2words[fm].append(key)

    df = pd.read_parquet(REPO / "data" / "vatican_italian_corpus_2026.parquet",
                         columns=["year", "text"])
    epochs = list(config.EPOCHS.items())

    def epoch_of(year: int) -> str | None:
        for name, (lo, hi) in epochs:
            if lo <= year <= hi:
                return name
        return None

    counts = {key: defaultdict(int) for key in words}
    for year, text in zip(df.year.to_numpy(), df.text.to_numpy()):
        ep = epoch_of(int(year))
        if ep is None:
            continue
        toks = set(TOKEN_RE.findall(_nfc(str(text).lower())))
        hit = set()
        for t in toks:
            if t in form2words:
                hit.update(form2words[t])
        for key in hit:
            counts[key][ep] += 1

    epoch_names = [e for e, _ in epochs]
    rows = []
    for key, (lemma, cat, forms) in words.items():
        c = [counts[key][e] for e in epoch_names]
        rows.append({"key": key, "lemma": lemma, "category": cat,
                     **dict(zip(epoch_names, c)),
                     "min_epoch": min(c), "min_epoch_name":
                         epoch_names[int(pd.Series(c).idxmin())],
                     "n_forms_screened": len(forms)})
    out = pd.DataFrame(rows).sort_values("min_epoch", ascending=False)
    out["min_modern"] = out[MODERN_EPOCHS].min(axis=1)
    out["tier"] = "fail"
    out.loc[out.min_modern >= MIN_MODERN, "tier"] = "modern"
    out.loc[out.min_epoch >= MIN_ALL_EPOCHS, "tier"] = "all_epochs"
    out = out.sort_values(["tier", "min_modern"], ascending=[True, False])
    csv_path = HERE / "control_candidates_screen_it.csv"
    out.to_csv(csv_path, index=False)

    print(f"\nall_epochs (min over 5 epochs >= {MIN_ALL_EPOCHS}): "
          f"{(out.tier == 'all_epochs').sum()}")
    print(f"modern (min over 1959+ >= {MIN_MODERN}): "
          f"{(out.tier == 'modern').sum()}")
    print(f"fail: {(out.tier == 'fail').sum()}")
    print(f"→ {csv_path}")

    keep = out[out.tier != "fail"]
    snippet = HERE / "control_expansion_snippet_it.py"
    with open(snippet, "w", encoding="utf-8") as f:
        f.write("# Auto-generated by screen_control_candidates.py — paste into\n"
                "# lemma_dict_controls_it.py after review.\n"
                f"# all_epochs: min over 5 epochs >= {MIN_ALL_EPOCHS}; "
                f"modern: min over 1959+ >= {MIN_MODERN}.\n\n")
        f.write("LEMMA_DICT_EXPANSION: dict[str, str] = {\n")
        for tier in ("all_epochs", "modern"):
            f.write(f"    # ════ tier: {tier} ════\n")
            sub = keep[keep.tier == tier]
            for cat in sub.category.unique():
                f.write(f"    # ── {cat} ──\n")
                for _, r in sub[sub.category == cat].iterrows():
                    f.write(f'    "{r.lemma}": "{r.lemma}",'
                            f'  # min_all {r.min_epoch}, min_modern '
                            f'{r.min_modern}\n')
        f.write("}\n")
    print(f"→ {snippet}  ({len(keep)} words)")


if __name__ == "__main__":
    main()
