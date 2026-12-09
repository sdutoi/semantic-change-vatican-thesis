"""
Track A / Phase 2 — definition generation for FR/ES/PT gated contexts.
======================================================================

Reads <dir>/contexts_epochs.csv (from export_gated_contexts.py) and writes
definitions_epochs.csv. Uses language-specific prompts; OpenRouter-aware
via config.make_llm_client().

Usage:
    PYTHONUNBUFFERED=1 python track_a/phase2_generate_defs_lang.py \\
        --lang fr --dir track_a/defs_fr
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import hashlib
import json
import os
import re
import sys
import threading

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd
import openai

from config import (
    LLM_MAX_TOKENS,
    LLM_MAX_WORKERS,
    LLM_TEMPERATURE,
    make_llm_client,
    resolve_llm_model,
)

PROMPTS = {
    "fr": {
        "system": (
            "En te basant uniquement sur ce texte historique, complète la phrase "
            "suivante en 15 mots maximum. Écris UNIQUEMENT le complément."
        ),
        "user": "Texte: {ctx}\n\nDans le contexte fourni, le mot '{word}' signifie",
        "strip": r"^[Dd]ans le contexte (fourni,?\s*)?signifie:?\s*",
    },
    "es": {
        "system": (
            "Basándote solo en este texto histórico, completa la siguiente frase "
            "en un máximo de 15 palabras. Escribe SOLO el complemento."
        ),
        "user": "Texto: {ctx}\n\nEn el contexto proporcionado, la palabra '{word}' significa",
        "strip": r"^[Ee]n el contexto (proporcionado,?\s*)?significa:?\s*",
    },
    "pt": {
        "system": (
            "Com base apenas neste texto histórico, completa a seguinte frase "
            "em no máximo 15 palavras. Escreve APENAS o complemento."
        ),
        "user": "Texto: {ctx}\n\nNo contexto fornecido, a palavra '{word}' significa",
        "strip": r"^[Nn]o contexto (fornecido,?\s*)?significa:?\s*",
    },
}


def _row_hash(word, epoch, ctx) -> str:
    raw = f"{word}|{epoch}|{ctx}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lang", required=True, choices=["fr", "es", "pt"])
    parser.add_argument("--dir", required=True, help="directory with contexts_epochs.csv")
    args = parser.parse_args()

    prompts = PROMPTS[args.lang]
    output_dir = args.dir
    input_csv = os.path.join(output_dir, "contexts_epochs.csv")
    output_csv = os.path.join(output_dir, "definitions_epochs.csv")
    run_log = os.path.join(output_dir, "phase2_run_log.json")
    os.makedirs(output_dir, exist_ok=True)

    model = resolve_llm_model()
    print("1. Initialising LLM client…")
    client = make_llm_client()
    print(f"   model={model} lang={args.lang}")

    print("2. Loading contexts…")
    if not os.path.exists(input_csv):
        print(f"ERROR: {input_csv} not found")
        sys.exit(1)
    df_all = pd.read_csv(input_csv)
    df_all["uid"] = df_all.apply(
        lambda r: _row_hash(r["word"], r["epoch"], r["context"]), axis=1
    )

    done_uids: set[str] = set()
    if os.path.exists(output_csv):
        df_done = pd.read_csv(output_csv)
        if "uid" in df_done.columns:
            done_uids = set(df_done["uid"])
        print(f"   Resuming — {len(done_uids)} already generated.")
    else:
        pd.DataFrame(
            columns=[
                "word",
                "it_word",
                "epoch",
                "context",
                "raw_definition",
                "definition_clean",
                "uid",
            ]
        ).to_csv(output_csv, index=False)

    df_todo = df_all[~df_all["uid"].isin(done_uids)].copy()
    total = len(df_todo)
    if total == 0:
        print("All definitions already generated.")
        sys.exit(0)
    print(f"   {total} definitions to generate…\n")

    write_lock = threading.Lock()
    progress = 0
    errors = 0
    has_it = "it_word" in df_todo.columns

    def _generate(row):
        nonlocal progress, errors
        word, epoch, ctx, uid = row.word, row.epoch, row.context, row.uid
        it_word = getattr(row, "it_word", "") if has_it else ""
        retries = 3
        while retries > 0:
            try:
                resp = client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": prompts["system"]},
                        {
                            "role": "user",
                            "content": prompts["user"].format(ctx=ctx, word=word),
                        },
                    ],
                    max_completion_tokens=LLM_MAX_TOKENS,
                    temperature=LLM_TEMPERATURE,
                )
                raw_def = resp.choices[0].message.content.strip()
                clean = re.sub(prompts["strip"], "", raw_def).strip().capitalize()
                with write_lock:
                    pd.DataFrame(
                        [
                            {
                                "word": word,
                                "it_word": it_word,
                                "epoch": epoch,
                                "context": ctx,
                                "raw_definition": raw_def,
                                "definition_clean": clean,
                                "uid": uid,
                            }
                        ]
                    ).to_csv(output_csv, mode="a", header=False, index=False)
                    progress += 1
                    if progress % 50 == 0 or progress == total:
                        print(f"   {progress}/{total} definitions…")
                return
            except openai.RateLimitError:
                retries -= 1
                import time

                time.sleep(10)
            except Exception as e:
                retries -= 1
                if retries == 0:
                    with write_lock:
                        errors += 1
                    print(f"   FAILED {word}/{epoch}: {e}")
                import time

                time.sleep(5)

    print(f"3. Generating ({LLM_MAX_WORKERS} workers)…")
    with concurrent.futures.ThreadPoolExecutor(max_workers=LLM_MAX_WORKERS) as ex:
        futures = [ex.submit(_generate, row) for row in df_todo.itertuples()]
        concurrent.futures.wait(futures)

    run_meta = {
        "timestamp": datetime.datetime.now().isoformat(),
        "model": model,
        "lang": args.lang,
        "temperature": LLM_TEMPERATURE,
        "max_tokens": LLM_MAX_TOKENS,
        "total_generated": progress,
        "total_errors": errors,
        "dir": output_dir,
    }
    with open(run_log, "w") as f:
        json.dump(run_meta, f, indent=2)

    print(f"\nPHASE 2 COMPLETE — {progress} defs, {errors} errors")
    print(f"Definitions → {output_csv}")


if __name__ == "__main__":
    main()
