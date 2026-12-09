"""
Build explicit surface-form lists for the target and control words
(all four languages).

WHY: mining currently trusts the spaCy lemmatizer at
match time (`tok.lemma_ == search_lemma`). Systematic lemmatizer errors made
words invisible to mining (58-word IT lemma-dict drift, compensi->compenso,
FR multitude/epargne/paradis, ...). Decision: matching moves to explicit
per-word surface-form lists; the lemmatizer becomes a bootstrapping tool,
not a runtime dependency.

Two candidate sources per word, both grounded in the corpus:

  A. lemmatizer-attested: sample paragraphs whose lemma_text matches the
     word's lemma, re-run spaCy on the raw text, and harvest the surfaces of
     exactly the tokens the lemmatizer mapped to that lemma. High recall on
     real usage (including verb conjugations), inherits lemmatizer blind
     spots.

  B. rule-generated nominal/adjectival inflections (language-specific rules
     below), kept only if the form occurs in the corpus's raw vocabulary.
     Over-generation is harmless (corpus validation filters it); this source
     catches forms the lemmatizer gets WRONG, since those never surface
     through A. Verbs get no rule expansion (conjugation too irregular to
     generate safely) -- source A plus manual_add covers them.

Output: word_lists/surface_forms_<lang>.json, keyed by the same word
identifiers as the lemma_dict_* modules. Schema per word:

    lemma / category / forms {form: corpus count} /
    rule_only  (forms found only by B -- review: blind spot vs false friend)
    manual_add, manual_block  (curation hooks, PRESERVED across rebuilds)

The miner should match raw lowercased tokens against
set(forms) | set(manual_add) - set(manual_block), and confirm the matched
token's in-context POS/lemma for noun/verb-ambiguous forms (paga-type).

Run:  ~/anaconda3/envs/vatpub/bin/python word_lists/build_surface_forms.py <it|fr|es|pt>
"""

import gc
import importlib
import json
import pickle
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import pandas as pd
import spacy

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))

SAMPLE_PARAGRAPHS_PER_WORD = 250   # source-A sample cap (seeded)
SEED = 42

TOKEN_RE = re.compile(r"[a-zà-öø-ÿœ]+", re.IGNORECASE)


# ── language-specific inflection rules (deliberately over-generating; every
#    candidate is validated against the corpus vocabulary) ─────────────────

def _candidates_it(base: str) -> set[str]:
    out: set[str] = set()
    if len(base) < 3:
        return out
    stem = base[:-1]
    if base.endswith("co"):
        out |= {stem[:-1] + s for s in ("chi", "ci", "ca", "che")}
    if base.endswith("go"):
        out |= {stem[:-1] + s for s in ("ghi", "gi", "ga", "ghe")}
    if base.endswith("ca"):
        out |= {stem[:-1] + s for s in ("che", "chi", "co")}
    if base.endswith("ga"):
        out |= {stem[:-1] + s for s in ("ghe", "ghi", "go")}
    if base.endswith(("cia", "gia")):
        out |= {base[:-1] + "e", base[:-2] + "e"}
    if base.endswith("io"):
        out |= {base[:-2] + "i", base[:-2] + "ii"}
    if base.endswith("o"):
        out |= {stem + "i", stem + "a", stem + "e"}
    elif base.endswith("a"):
        out |= {stem + "e", stem + "i", stem + "o"}
    elif base.endswith("e"):
        out |= {stem + "i"}
    out.discard(base)
    return out


def _candidates_fr(base: str) -> set[str]:
    out: set[str] = set()
    if len(base) < 3:
        return out
    out.add(base + "s")
    if base.endswith(("eau", "eu", "ou")):
        out.add(base + "x")
    if base.endswith("al"):
        out.add(base[:-2] + "aux")
    if base.endswith("ail"):
        out.add(base[:-3] + "aux")
    if base.endswith("eur"):
        out |= {base[:-3] + "euse", base[:-3] + "euses",
                base[:-3] + "rice", base[:-3] + "rices"}
    if not base.endswith(("e", "s", "x")):          # feminine of adjectives
        out |= {base + "e", base + "es"}
    if base.endswith("if"):
        out |= {base[:-1] + "ve", base[:-1] + "ves"}
    out.discard(base)
    return out


def _candidates_es(base: str) -> set[str]:
    out: set[str] = set()
    if len(base) < 3:
        return out
    if base.endswith(tuple("aeiou")):
        out.add(base + "s")
    else:
        out.add(base + "es")
    if base.endswith("z"):
        out |= {base[:-1] + "ces"}
    if base.endswith("ión"):
        out.add(base[:-3] + "iones")
    if base.endswith("o"):                          # adjective/noun feminine
        out |= {base[:-1] + "a", base[:-1] + "as", base[:-1] + "os"}
    elif base.endswith("a"):
        out |= {base[:-1] + "o", base[:-1] + "os", base[:-1] + "as"}
    out.discard(base)
    return out


def _candidates_pt(base: str) -> set[str]:
    out: set[str] = set()
    if len(base) < 3:
        return out
    if base.endswith("ão"):
        out |= {base[:-2] + "ões", base[:-2] + "ães", base[:-2] + "ãos"}
    elif base.endswith("m"):
        out.add(base[:-1] + "ns")
    elif base.endswith(("al", "ol", "ul")):
        out.add(base[:-1] + "is")
    elif base.endswith("el"):
        out |= {base[:-2] + "éis", base[:-2] + "eis"}
    elif base.endswith("il"):
        out |= {base[:-2] + "is", base[:-2] + "eis"}
    elif base.endswith(("r", "z", "s")):
        out.add(base + "es")
    elif base.endswith(tuple("aeiouáéíóúâêô")):
        out.add(base + "s")
    if base.endswith("o"):                          # adjective/noun feminine
        out |= {base[:-1] + "a", base[:-1] + "as", base[:-1] + "os"}
    elif base.endswith("a"):
        out |= {base[:-1] + "o", base[:-1] + "os", base[:-1] + "as"}
    out.discard(base)
    return out


LANGS = {
    "it": {
        "parquet": "archive/it_pipeline_2/vatican_italian_corpus_lemmatized.parquet",
        "spacy": "it_core_news_sm",
        "dicts": [("lemma_dict_it", "target"),
                  ("lemma_dict_controls_it", "control_concrete"),
                  ("lemma_dict_controls_theo_it", "control_theo")],
        "rules": _candidates_it,
        "verb_endings": ("are", "ere", "ire", "rre", "arsi", "ersi", "irsi"),
    },
    "fr": {
        "parquet": "fr_pipeline/data/vatican_french_corpus_lemmatized.parquet",
        "spacy": "fr_core_news_lg",
        "dicts": [("lemma_dict_fr", "target"),
                  ("lemma_dict_controls_fr", "control_concrete"),
                  ("lemma_dict_controls_theo_fr", "control_theo")],
        "rules": _candidates_fr,
        "verb_endings": ("er", "ir", "re", "oir"),
    },
    "es": {
        "parquet": "es_pipeline/data/vatican_spanish_corpus_lemmatized.parquet",
        "spacy": "es_core_news_lg",
        "dicts": [("lemma_dict_es", "target"),
                  ("lemma_dict_controls_es", "control_concrete"),
                  ("lemma_dict_controls_theo_es", "control_theo")],
        "rules": _candidates_es,
        "verb_endings": ("ar", "er", "ir", "arse", "erse", "irse"),
    },
    "pt": {
        "parquet": "pt_pipeline/data/vatican_portuguese_corpus_lemmatized.parquet",
        "spacy": "pt_core_news_lg",
        "dicts": [("lemma_dict_pt", "target"),
                  ("lemma_dict_controls_pt", "control_concrete"),
                  ("lemma_dict_controls_theo_pt", "control_theo")],
        "rules": _candidates_pt,
        "verb_endings": ("ar", "er", "ir", "or"),
    },
}


def corpus_vocab(df: pd.DataFrame) -> Counter:
    """Lowercased token counts over the raw text, in large chunks."""
    vocab: Counter = Counter()
    texts = df["text"].tolist()
    chunk = 20_000
    for i in range(0, len(texts), chunk):
        blob = "\n".join(texts[i:i + chunk]).lower()
        vocab.update(TOKEN_RE.findall(blob))
        print(f"  vocab pass: {min(i + chunk, len(texts))}/{len(texts)}",
              flush=True)
    return vocab


def main(lang: str) -> None:
    cfg = LANGS[lang]
    parquet = REPO / cfg["parquet"]
    out_json = HERE / f"surface_forms_{lang}.json"
    ckpt_path = HERE / f".checkpoint_{lang}.jsonl"

    # preserve curation from a previous build
    prev_add: dict[str, list] = {}
    prev_block: dict[str, list] = {}
    if out_json.exists():
        prev = json.loads(out_json.read_text())["words"]
        prev_add = {w: v.get("manual_add", []) for w, v in prev.items()}
        prev_block = {w: v.get("manual_block", []) for w, v in prev.items()}
        print(f"Preserving curation for {sum(bool(v) for v in prev_block.values())} "
              f"blocked / {sum(bool(v) for v in prev_add.values())} added words")

    # resume support: per-word results already computed by a killed run
    done: dict[str, dict] = {}
    if ckpt_path.exists():
        for line in ckpt_path.read_text().splitlines():
            rec = json.loads(line)
            done[rec.pop("word")] = rec
        print(f"Resuming: {len(done)} words already in checkpoint", flush=True)

    words: dict[str, tuple[str, str]] = {}
    for module_name, category in cfg["dicts"]:
        mod = importlib.import_module(module_name)
        for surface, lemma in mod.LEMMA_DICT.items():
            words.setdefault(surface, (lemma.lower(), category))
    todo = {w: v for w, v in sorted(words.items()) if w not in done}
    print(f"{len(words)} words total, {len(todo)} to do "
          f"({sum(1 for _, c in words.values() if c == 'target')} targets)",
          flush=True)

    vocab: Counter = Counter()
    hit_texts: dict[str, list[str]] = {}
    phase1_cache = HERE / f".phase1_{lang}.pkl"

    if todo:
        # ---- phase 1: everything that needs the corpus dataframe. Collect
        # the per-word paragraph samples up front, then free the dataframe
        # BEFORE the (large) spaCy model loads. Cached to disk so a killed
        # run resumes straight into the checkpointed spaCy phase.
        if phase1_cache.exists():
            print(f"Loading phase-1 cache {phase1_cache}", flush=True)
            vocab, hit_texts = pickle.loads(phase1_cache.read_bytes())
        missing = [w for w in todo if w not in hit_texts]
        if missing:
            print(f"Loading corpus: {parquet}", flush=True)
            df = pd.read_parquet(parquet)
            print(f"  {len(df)} paragraphs", flush=True)

            if not vocab:
                print("Building raw-text vocabulary...", flush=True)
                vocab = corpus_vocab(df)
                print(f"  {len(vocab)} token types", flush=True)
                phase1_cache.write_bytes(pickle.dumps((vocab, hit_texts)))
                print("  vocab cached", flush=True)

            lemma_series = df["lemma_text"]
            for i, surface in enumerate(missing, 1):
                lemma = todo[surface][0]
                pat = r"(?:^|\s)" + re.escape(lemma) + r"(?:\s|$)"  # as phase1
                hits = df[lemma_series.str.contains(pat, regex=True, na=False)]
                if len(hits) > SAMPLE_PARAGRAPHS_PER_WORD:
                    hits = hits.sample(SAMPLE_PARAGRAPHS_PER_WORD,
                                       random_state=SEED)
                hit_texts[surface] = hits["text"].tolist()
                if i % 25 == 0 or i == len(missing):
                    print(f"  hit collection: {i}/{len(missing)}", flush=True)

            del df, lemma_series
            gc.collect()
            phase1_cache.write_bytes(pickle.dumps((vocab, hit_texts)))
            print(f"Phase-1 cache written ({phase1_cache.stat().st_size >> 20} MB)",
                  flush=True)

        print(f"Loading spaCy ({cfg['spacy']})...", flush=True)
        nlp = spacy.load(cfg["spacy"], disable=["parser", "ner"])

        # ---- phase 2: spaCy harvest + rules, checkpointed per word
        with open(ckpt_path, "a") as ckpt:
            for i, (surface, (lemma, category)) in enumerate(todo.items(), 1):
                attested: set[str] = set()
                for doc in nlp.pipe(hit_texts[surface], batch_size=64):
                    for tok in doc:
                        if tok.is_alpha and tok.lemma_.lower() == lemma:
                            attested.add(tok.text.lower())

                rule_forms: set[str] = set()
                if not lemma.endswith(cfg["verb_endings"]):
                    cands = cfg["rules"](lemma) | cfg["rules"](surface)
                    rule_forms = {c for c in cands if vocab.get(c, 0) > 0}

                forms = attested | rule_forms | {surface, lemma}
                rec = {
                    "word": surface,
                    "lemma": lemma,
                    "category": category,
                    "forms": {f: vocab.get(f, 0)
                              for f in sorted(forms,
                                              key=lambda f: -vocab.get(f, 0))},
                    "rule_only": sorted(rule_forms - attested),
                }
                ckpt.write(json.dumps(rec, ensure_ascii=False) + "\n")
                ckpt.flush()
                done[surface] = {k: v for k, v in rec.items() if k != "word"}
                flag = f"  rule-only: {rec['rule_only']}" \
                    if rec["rule_only"] else ""
                print(f"[{i:>3}/{len(todo)}] {surface:<24} "
                      f"{len(forms):>2} forms "
                      f"({len(hit_texts[surface])} paras){flag}", flush=True)

    result = {}
    for surface in sorted(words):
        rec = done[surface]
        result[surface] = {
            "lemma": rec["lemma"],
            "category": rec["category"],
            "forms": rec["forms"],
            "rule_only": rec["rule_only"],
            "manual_add": prev_add.get(surface, []),
            "manual_block": prev_block.get(surface, []),
        }

    payload = {
        "_meta": {
            "language": lang,
            "built": datetime.now().isoformat(timespec="seconds"),
            "corpus": cfg["parquet"],
            "spacy_model": cfg["spacy"],
            "sample_paragraphs_per_word": SAMPLE_PARAGRAPHS_PER_WORD,
            "seed": SEED,
            "note": ("Miner should match raw lowercased tokens against "
                     "set(forms) | set(manual_add) - set(manual_block), "
                     "confirming in-context POS/lemma for noun/verb-ambiguous "
                     "forms. Counts are corpus-wide raw-token frequencies. "
                     "'rule_only' = never produced by the lemmatizer for this "
                     "lemma: keep (blind spot) or block (false friend). "
                     "manual_add/manual_block survive rebuilds."),
        },
        "words": result,
    }
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    ckpt_path.unlink(missing_ok=True)
    phase1_cache.unlink(missing_ok=True)
    print(f"\nWrote {out_json}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in LANGS:
        sys.exit(f"usage: {sys.argv[0]} <{'|'.join(LANGS)}>")
    main(sys.argv[1])
