# Word lists, scripts and run files of a master's thesis on semantic change in Vatican publications

This repository belongs to the master's thesis

> Stefan du Toit, *VatPub: Investigating Chronological Semantic Shift in Religious Documents using Large Language Models*, Department of Computational Linguistics, University of Zurich, 2026.

The thesis asks which of about 190 Italian words of social and economic vocabulary change their use in the documents on vatican.va between 1800 and 2026. For every occurrence of a word a language model writes a short definition of the word in its context. The definitions of a word in one period are embedded and averaged. A word is flagged on a transition between two periods if it moves further than 95% of a list of control words do, also when the control words are cut down to the word's own number of definitions.

## What is here

| | |
|---|---|
| `word_lists/surface_forms_{it,fr,es,pt}.json` | The target words, the concrete control words and the theological control words, each with its inflected forms, in the four languages. |
| `track_a/concept_crosswalk.json`, `crosswalk_overrides.json`, `crosswalk_status.csv`, `controls_crosswalk.json` | The crosswalk from each Italian word to its French, Spanish and Portuguese counterpart, with the corrections made by hand. |
| `epochs_v2/k50/` | The production run: Italian, six periods from 1800 to 2026, at most 50 definitions for a word in a period. |
| `epochs_v2/popes/` | The run by reign: Pius XII to Leo XIV, at most 25 definitions for a word in a reign. |
| `track_a/defs_{it,fr,es,pt}*/` | The aligned slice: documents that exist in all four languages, 1979–2012 against 2013–2024. |
| `epochs/`, `track_a/`, `word_lists/`, `co_shift/`, and the Python files at the top | The scripts. |

Each run folder holds

- `definitions_epochs.csv`, `definitions_epochs_controls.csv`, `definitions_epochs_controls_theo.csv`: one generated definition per row for the targets, the concrete controls and the theological controls. Columns: `word`, `epoch`, `raw_definition`, `definition_clean`, `uid` (and `it_word` in the other languages). The production run has 40,897 definitions of targets, 81,889 of concrete controls and 7,016 of theological controls.
- `centroids_epochs*.parquet`: the mean embedding of the definitions of a word in a period.
- `timeline_residual_epochs.csv` and `affine_drift_run_log.json`: the residual of every word on every transition under the four maps, and the floors from the control words.
- `stress_*.csv` and their logs: the checks (control words left out one at a time, floors at smaller cell sizes, the shuffle test, injected change, the audit at matched sizes), and `floor_precision_*.csv`.
- `definition_sense_counts*.csv`: the keyword counts behind the tables of readings.
- `phase1_run_log*.json`, `phase2_run_log*.json`: the settings of mining and of generation, with the prompt.

Files without a suffix belong to the run with both control lists together. Files ending in `_concrete` or `_theo` are comparison runs with one list.

## What is not here

- **The corpus.** The texts were scraped from vatican.va and are not part of this repository.
- **The context windows.** The mined windows (`contexts_epochs*.csv`) and the `context` column of the definition files are text from vatican.va and were taken out. A definition is still tied to its window by `uid`, a hash of word, period and window.
- **The embeddings of the single definitions** (`def_embeddings_epochs*.parquet`, over 1 GB). They can be computed again from the definitions (see below).
- **The two samples scored with XL-LEXEME by reign**, in the cross-lingual chapter. They were worked out together with co-authors, and their scripts and scores are not released here.
- Earlier runs (at most 15 definitions per cell, the first pipeline, the swaps of embedder and generator). The scripts for them are here, the run files are not.

A few definitions continue the context window for some words where the model did not give a definition. The thesis says so in its chapter on the method.

## Setting up

Python 3.10 or later.

```bash
pip install -r requirements.txt
```

The XL-LEXEME comparison also needs `pip install --no-build-isolation git+https://github.com/pierluigic/xl-lexeme.git`. Mining needs the spaCy model of the language (`python -m spacy download it_core_news_sm`).

All commands are run from the top folder of the repository.

## Running the detector and its checks on the released files

These steps need no corpus, no GPU and no API key.

```bash
EX=cavallo,colore,distribuire,finestra,fiume,inferno,letto,mille,montagna,neve,onda,pagina,pioggia,poesia,televisione,tenda,terzo

# fit the four maps and the floors on the production run (writes timeline_residual_epochs.csv)
python epochs/affine_drift.py --dir=epochs_v2/k50 --controls=pooled --exclude=$EX

# control words left out one at a time, and how precisely the floor is known
python epochs/stress_placebo_controls.py --dir=epochs_v2/k50 --controls=pooled --exclude=$EX
python epochs/floor_precision.py         --dir=epochs_v2/k50 --controls=pooled

# what control words give under the same rule, and the counts of flags and candidates
python epochs/supported_placebo.py
python epochs/supported_placebo.py epochs_v2/popes 25
python epochs/one_tier_checks.py

# keyword counts of senses for the flagged words
python epochs/definition_senses.py
python epochs/definition_senses.py --show usura

# the tables of the thesis, as LaTeX fragments in docs/tables/
python epochs/make_thesis_assets.py tables
```

`$EX` lists the seventeen control words that the vetting rule removed (they are also in `affine_drift_run_log.json` under `excluded_controls`). The fit gives the same residuals and floors as the files in the folder. `make_thesis_assets.py` skips a table when one of its inputs is not released and says which file is missing.

## Running the checks that need the embeddings of the definitions

The checks that resample definitions (`stress_kfloor.py`, `stress_permutation_null.py`, `stress_injection_power.py`, `stress_placebo_matched.py`) and the sense lineage figures (`plot_def_sankey.py`) read `def_embeddings_epochs*.parquet`. Compute them from the released definitions with Qwen3-Embedding-0.6B:

```bash
python epochs/export_def_embeddings.py --dir=epochs_v2/k50
python epochs/export_def_embeddings.py --dir=epochs_v2/k50 --controls
python epochs/export_def_embeddings.py --dir=epochs_v2/k50 --controls-theo

python epochs/stress_kfloor.py           --dir=epochs_v2/k50 --controls=pooled --exclude=$EX
python epochs/stress_permutation_null.py --dir=epochs_v2/k50 --controls=pooled --exclude=$EX
python epochs/stress_injection_power.py  --dir=epochs_v2/k50 --controls=pooled --exclude=$EX
python epochs/plot_def_sankey.py --word usura --dir epochs_v2/k50
```

Embedding on another machine can differ in the last decimals, so a residual that sits on a floor can change sides.

## Running the whole pipeline on a corpus

This needs the corpus as one parquet file per language, `data/vatican_<language>_corpus_2026.parquet`, with one paragraph per row and the columns `doc_id, year, text, url, uri, doc_class, author`. `parse_corpus_2026.py` builds these files from a scrape of vatican.va with one JSON file per document. Generation needs a key for an OpenAI-compatible API in `~/.api_keys/openai` (see `config.py`).

| step | script |
|---|---|
| Inflected forms of the words | `word_lists/build_surface_forms.py` |
| Candidates for the concrete control list | `word_lists/control_candidates_it.py`, `screen_control_candidates.py`, `control_expansion_selection_it.py`, `finalize_control_expansion.py` |
| Mine the context windows | `epochs/phase1_mine_contexts_v2.py` (`--controls`, `--controls-theo`, `--cells pope` for the reigns) |
| Generate the definitions | `epochs/phase2_generate_defs.py` |
| Embed the definitions and average them | `epochs/export_def_embeddings.py`, `epochs/export_centroids.py` |
| Fit the maps and the floors | `epochs/affine_drift.py` |
| Checks | `epochs/stress_placebo_controls.py`, `stress_placebo_matched.py`, `stress_kfloor.py`, `stress_permutation_null.py`, `stress_injection_power.py`, `floor_precision.py`, `supported_placebo.py`, `one_tier_checks.py`, `alpha_ablation.py` |
| Keyword counts of senses, lineage figures | `epochs/definition_senses.py`, `epochs/plot_def_sankey.py` |
| Tables and figures | `epochs/make_thesis_assets.py`, `epochs/make_pope_figures.py` |
| Aligned slice in four languages | `track_a/build_crosswalk.py`, `export_gated_contexts.py`, `phase2_generate_defs_lang.py`, `baseline_defs_apd.py`, `summarize_grid.py`, `miso_lang_agreement.py`, `crosswalk_sensitivity.py` |
| APD and PRT on XL-LEXEME | `epochs/phase2_xl_lexeme_baseline.py`, `epochs/apd_baseline.py`, `epochs/xl_grid_checks.py` |
| The first pipeline (appendix on development) | `epochs/phase1_mine_contexts.py`, `phase3_tstat_timeline.py`, `phase3_samd.py`, `phase3_amd_pca.py`, `phase3_mmd_tstat.py`, `co_shift/`, `samd_metrics.py` |

Every script describes its inputs, outputs and options in the text at its top. The scripts were written over a year, and some of these texts still name earlier settings (72 control words, 15 definitions per cell). The settings of the thesis are the ones in the run logs.

## Names in the files

Some names in the files are older than the wording of the thesis.

- `sig_full_floor` is a residual above the floor of the transition. `sig_matched_floor` is a residual above the floor rebuilt at the word's own cell size. A **flag** in the thesis is both. "Supported" in file and function names means the same as a flag, and "survivor" means a word above the first floor.
- `M0`, `M1`, `M_iso` and `M2` are the four maps. The thesis decides on `M_iso`.
- `track_a` is the cross-lingual part. `popes` is the run by reign.

## Who read the definitions

The sense inventories and keyword patterns in `epochs/definition_senses.py` were produced by a language model (Claude, run as a coding assistant) that read every cell. The author read samples of the cells afterwards. They are keyword counts from one reading and follow the flag. The appendix of the thesis on the use of AI tools describes this.

## Licence

The code is under the MIT licence (`LICENSE`). The word lists, the crosswalk, the definitions and the run files are under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Please cite the thesis if you use them.
