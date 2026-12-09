"""
epochs / Checks behind the draft of chapter 1 (3 Dec 2026).
===========================================================

Read-only on the run files.  Prints four blocks and writes one small CSV.

1. The words of the worked example on the K = 50 production run: residual,
   floor, thinner cell, matched floor and tier for every transition.
2. The first pipeline (SAMD, Welch mask, permutation, BH-FDR) recounted
   from its row files.  `calibration_summary.txt` divides by rows, and some
   rows are empty: the word has no definitions in that epoch, so no test
   was run.  This block counts the tests that were run.
3. Keyword sense counts for `novità`, a word the production run does not
   flag.  The senses and patterns were written by a language model (Claude
   Fable 5.2, as a coding assistant) after reading all six cells, in one
   pass, and were not checked by the author.  Same counting rule as
   `definition_senses.py`.  Keyword counts, not an annotation, and a cell
   is a diversity sample, not a sense share.
4. The two archived files that bear on the early rankings.

Usage:
    python epochs/intro_checks.py                 # all four blocks
    python epochs/intro_checks.py --show-novita   # every definition with its assigned sense

Writes epochs_v2/k50/definition_sense_counts_novita.csv
"""

import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import definition_senses as ds  # noqa: E402

ROOT = ds.ROOT
K50 = ds.K50
CO = os.path.join(ROOT, "epochs", "output")
ARCH = os.path.join(ROOT, "archive", "it_pipeline_2")
OUT_NOVITA = os.path.join(K50, "definition_sense_counts_novita.csv")

EXAMPLE_WORDS = ["operai", "giustizia", "carità", "novità"]

# Tried in this order (first match wins).
NOVITA_SENSES = {
    "novità": [
        ("innovation in doctrine, discipline or order, rejected or suspected",
         r"dottrin|pericolos|sviarsi|sospett|profan|contrari|sovversi|devia|error|erron|riprov|empia|mostruos|"
         r"arbitrari|sconvenient|malsan|turba|scandalo|minacci|destabilizz|novatori|respingere|seducent|ingannevol|"
         r"non approvat|dividono|prive di discernimento|allontanano|degenera|ostinazione|inappropriat|incoerent|"
         r"fine a se stess"),
        ("the newness of Christ, the Gospel or the Spirit; renewal",
         r"cristo|cristian|gesù|vangelo|evangel|spirito|risurrezion|risort|battesim|grazia|rinnov|rinat|rinasc|"
         r"rigener|vita nuova|nuova vita|\bdio\b|divin|signore|\bfede\b|salv|pasqua|alleanza|creatura nuova|"
         r"uomini nuovi|rivelazione|regno di dio|epifania"),
        ("a change or a new thing, no judgement in the definition",
         r"cambiament|innovazion|innovativ|nuov[oaei]|inedit|svilupp|recent|evento|riforma|sorpresa|originalità|"
         r"inaspettat|eccezionalità"),
    ],
}
NOVITA_PRIORITY = {"novità"}


def block_example():
    r = pd.read_csv(os.path.join(K50, "timeline_residual_epochs.csv"))
    k = pd.read_csv(os.path.join(K50, "stress_kfloor.csv"))
    m = r.merge(k[["word", "src", "dst", "k_eff", "floor_matched", "sig_full_floor", "sig_matched_floor"]],
                on=["word", "src", "dst"], how="left")
    m = m[m.word.isin(EXAMPLE_WORDS)]
    print("== 1. Worked-example words, K = 50 production run ==")
    print("   residual and floor from timeline_residual_epochs.csv (the fit decides the flag);")
    print("   thinner cell and matched floor from stress_kfloor.csv\n")
    print(f"   {'word':10s} {'transition':22s} {'resid':>6s} {'floor':>6s} {'k_min':>5s} {'matched':>7s}  tier")
    for w in EXAMPLE_WORDS:
        for x in m[m.word == w].itertuples():
            flag = bool(x.sig_M_iso)
            sup = flag and bool(x.sig_matched_floor)
            tier = "supported flag" if sup else ("flag" if flag else "-")
            print(f"   {w:10s} {x.src}->{x.dst}  {x.resid_M_iso:6.3f} {x.ctrl_q95_M_iso:6.3f} {int(x.k_eff):5d} "
                  f"{x.floor_matched:7.3f}  {tier}")
        print()
    d = pd.read_csv(os.path.join(K50, "definitions_epochs.csv"))
    for w in EXAMPLE_WORDS:
        n = d[d.word == w].groupby("epoch").size().reindex(ds.EPOCHS).fillna(0).astype(int).tolist()
        print(f"   cell sizes {w:10s} {n}")
    n_ctrl = r.drop_duplicates(["src", "dst"]).set_index("src").n_controls.to_dict()
    print(f"   controls per transition: {n_ctrl}\n")


def _recount(rows, label):
    run = rows[rows.samd.notna()]
    n_rows, n_run, n_sig = len(rows), len(run), int(run.significant.sum())
    print(f"   {label}: {rows.word.nunique()} words, {n_rows} rows, {n_rows - n_run} empty, {n_run} tests run, "
          f"{n_sig} flagged = {100 * n_sig / n_run:.1f}% of tests run ({100 * n_sig / n_rows:.1f}% of rows); "
          f"mean SAMD {run.samd.mean():.3f}")
    for e, g in rows.groupby("epoch"):
        gr = g[g.samd.notna()]
        if len(gr):
            print(f"      {e}: {int(gr.significant.sum())} / {len(gr)} = {100 * gr.significant.mean():.1f}%"
                  f"   ({len(g) - len(gr)} empty rows)")
        else:
            print(f"      {e}: no test ({len(g)} empty rows)")
    return run


def block_first_pipeline():
    print("== 2. First pipeline recounted (tests run, not rows) ==")
    t = pd.read_csv(os.path.join(CO, "co_shift", "targets_vs_control_null.csv"))
    _recount(t, "targets ")
    c = pd.read_csv(os.path.join(CO, "timeline_samd_epochs_controls.csv"))
    c_nb = c[c.epoch != c.baseline]
    _recount(c_nb, "controls")
    print("   baseline epoch (the word's earliest epoch with definitions), by word:")
    full = pd.read_csv(os.path.join(CO, "timeline_samd_epochs.csv"))
    tb = full[full.word.isin(set(t.word))].drop_duplicates("word").baseline.value_counts().to_dict()
    same = t.merge(full, on=["word", "epoch"], suffixes=("_a", "_b"))
    ok = int(((same.samd_a - same.samd_b).abs() < 1e-4).sum())
    print(f"      targets  {tb}   (from timeline_samd_epochs.csv; its SAMD equals the calibration file on "
          f"{ok} of {int(same.samd_a.notna().sum())} tests)")
    print(f"      controls {c.drop_duplicates('word').baseline.value_counts().to_dict()}\n")


def novita_counts():
    d = pd.read_csv(os.path.join(K50, "definitions_epochs.csv"))
    d = d[d.word == "novità"].copy()
    d["sense"] = d.definition_clean.map(lambda x: ds.classify("novità", x, NOVITA_SENSES, NOVITA_PRIORITY))
    rows = []
    for e in ds.EPOCHS:
        g = d[d.epoch == e]
        for label in [s for s, _ in NOVITA_SENSES["novità"]] + ["other"]:
            rows.append(dict(set="unflagged target", word="novità", epoch=e, n=len(g), sense=label,
                             count=int((g.sense == label).sum())))
    return d, pd.DataFrame(rows)


def block_novita(show=False):
    d, c = novita_counts()
    c.to_csv(OUT_NOVITA, index=False)
    print("== 3. novità: keyword sense counts on the production cells (model-written senses, one pass) ==")
    print(f"   wrote {os.path.relpath(OUT_NOVITA, ROOT)}")
    for e, g in c.groupby("epoch", sort=False):
        print(f"   {e}  n={g.n.iloc[0]:2d}  " + "; ".join(f"{r['count']} {r.sense.split(',')[0].split(';')[0]}"
                                                           for _, r in g.iterrows()))
    print()
    if show:
        for e in ds.EPOCHS:
            g = d[d.epoch == e]
            print(f"## novità {e} n={len(g)}")
            for x in g.itertuples():
                print(f"  [{x.sense[:10]:10s}] {str(x.definition_clean)[:100]}")


def block_archive():
    print("== 4. Archived files on the early rankings ==")
    p = pd.read_csv(os.path.join(ARCH, "prompt_evaluation_results.csv"))
    print("   archive/it_pipeline_2/prompt_evaluation_results.csv (separation of movers from anchors, by prompt):")
    for x in p.sort_values("delta", ascending=False).itertuples():
        print(f"      {x.prompt_type:18s} movers {x.avg_amd_movers:.3f}  anchors {x.avg_amd_anchors:.3f}  gap {x.delta:.3f}")
    r = pd.read_csv(os.path.join(ARCH, "italian_ranking_gpt5.4.csv")).reset_index(drop=True)
    r["rank"] = r.index + 1
    words = ["remunerazione", "concorrenza", "occupazione", "castità", "mercato", "dipendere", "novità",
             "operai", "capitale"]
    print(f"   archive/it_pipeline_2/italian_ranking_gpt5.4.csv ({len(r)} words, two eras, most moved first):")
    print("      " + ", ".join(f"{w} {int(r[r.word == w]['rank'].iloc[0])}" for w in words if (r.word == w).any()))
    print()


def main():
    args = sys.argv[1:]
    if "--show-novita" in args:
        block_novita(show=True)
        return
    block_example()
    block_first_pipeline()
    block_novita()
    block_archive()


if __name__ == "__main__":
    main()
