"""
epochs / Phase 2 — Definition Generation (Multi-Epoch)
======================================================
Generate one short dictionary definition per context window using an
LLM API.  Identical prompt strategy to binary but reads from
the epochs context file.

Input  : <OUTPUT_DIR>/contexts_epochs.csv   (from Phase 1)
Output : <OUTPUT_DIR>/definitions_epochs.csv
         <OUTPUT_DIR>/phase2_run_log.json
"""

import os, sys, json, re, datetime, hashlib
import concurrent.futures, threading

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd
import openai

from config import (
    make_llm_client, resolve_llm_model,
    LLM_API_MODEL, LLM_TEMPERATURE, LLM_MAX_TOKENS, LLM_MAX_WORKERS,
    EPOCHS_OUTPUT_DIR,
)

# ── paths (targets vs controls) ──────────────────────────
if "--controls-theo" in sys.argv:
    _SUFFIX = "_controls_theo"
elif "--controls" in sys.argv:
    _SUFFIX = "_controls"
else:
    _SUFFIX = ""
# --dir=<path> overrides the input/output directory (e.g. the new-corpus
# mining folder) — defaults to config.EPOCHS_OUTPUT_DIR.
OUTPUT_DIR = next(
    (a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--dir=")),
    EPOCHS_OUTPUT_DIR,
)
# --model=<slug> overrides config.LLM_API_MODEL (def-generator ablations,
# e.g. --model=deepseek/deepseek-v3.2). ALWAYS use a dedicated --dir so
# def models never mix within one calibration set.
_MODEL_FLAG = next(
    (a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--model=")),
    "",
).strip()
INPUT_CSV   = os.path.join(OUTPUT_DIR, f"contexts_epochs{_SUFFIX}.csv")
OUTPUT_CSV  = os.path.join(OUTPUT_DIR, f"definitions_epochs{_SUFFIX}.csv")
RUN_LOG     = os.path.join(OUTPUT_DIR, f"phase2_run_log{_SUFFIX}.json")

# ── prompt (same strategy as binary) ──────────────────────
SYSTEM_PROMPT = (
    "Basandoti solo su questo testo storico, completa la seguente frase "
    "in massimo 15 parole. Scrivi SOLO il completamento."
)
USER_TEMPLATE = "Testo: {ctx}\n\nNel contesto fornito, la parola '{word}' significa"

# ── boot ──────────────────────────────────────────────────
MODEL = resolve_llm_model(_MODEL_FLAG or LLM_API_MODEL)
# DeepSeek models expose optional reasoning; disable it explicitly so no
# reasoning tokens are billed or leak into the 60-token completion budget.
_EXTRA_BODY = ({"reasoning": {"enabled": False}}
               if "deepseek" in MODEL.lower() else None)
print("1. Initialising LLM client…")
client = make_llm_client()
print(f"   model={MODEL}"
      + (" (reasoning disabled)" if _EXTRA_BODY else ""))

print("2. Loading contexts…")
if not os.path.exists(INPUT_CSV):
    print(f"❌  {INPUT_CSV} not found. Run phase1 first.")
    sys.exit(1)
df_all = pd.read_csv(INPUT_CSV)

# ── crash recovery ────────────────────────────────────────
def _row_hash(word, epoch, ctx):
    raw = f"{word}|{epoch}|{ctx}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]

df_all["uid"] = df_all.apply(
    lambda r: _row_hash(r["word"], r["epoch"], r["context"]), axis=1
)

done_uids: set[str] = set()
if os.path.exists(OUTPUT_CSV):
    df_done = pd.read_csv(OUTPUT_CSV)
    if "uid" in df_done.columns:
        done_uids = set(df_done["uid"])
    print(f"   ⏩  Resuming — {len(done_uids)} already generated.")
else:
    pd.DataFrame(
        columns=["word", "epoch", "context", "raw_definition",
                 "definition_clean", "uid"]
    ).to_csv(OUTPUT_CSV, index=False)

df_todo = df_all[~df_all["uid"].isin(done_uids)].copy()
total = len(df_todo)
if total == 0:
    print("✅  All definitions already generated.")
    sys.exit(0)

print(f"   {total} definitions to generate with {MODEL}…\n")

# ── worker ────────────────────────────────────────────────
write_lock = threading.Lock()
progress = 0
errors = 0

def _generate(row):
    global progress, errors
    word, epoch, ctx, uid = row.word, row.epoch, row.context, row.uid

    retries = 3
    while retries > 0:
        try:
            resp = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user",
                     "content": USER_TEMPLATE.format(ctx=ctx, word=word)},
                ],
                max_completion_tokens=LLM_MAX_TOKENS,
                temperature=LLM_TEMPERATURE,
                **({"extra_body": _EXTRA_BODY} if _EXTRA_BODY else {}),
            )
            raw_def = resp.choices[0].message.content.strip()
            clean = re.sub(
                r"^[Nn]el contesto (fornito,?\s*)?significa:?\s*",
                "", raw_def
            ).strip().capitalize()

            with write_lock:
                pd.DataFrame([{
                    "word": word, "epoch": epoch, "context": ctx,
                    "raw_definition": raw_def,
                    "definition_clean": clean,
                    "uid": uid,
                }]).to_csv(OUTPUT_CSV, mode="a", header=False, index=False)
                progress += 1
                if progress % 50 == 0 or progress == total:
                    print(f"   ⚡ {progress}/{total} definitions…")
            return

        except openai.RateLimitError:
            retries -= 1
            import time; time.sleep(10)
        except Exception as e:
            retries -= 1
            if retries == 0:
                with write_lock:
                    errors += 1
                print(f"   ⚠  FAILED {word}/{epoch}: {e}")
            import time; time.sleep(5)

# ── execute ───────────────────────────────────────────────
print(f"3. Generating definitions ({LLM_MAX_WORKERS} workers)…")
with concurrent.futures.ThreadPoolExecutor(max_workers=LLM_MAX_WORKERS) as ex:
    futures = [ex.submit(_generate, row) for row in df_todo.itertuples()]
    concurrent.futures.wait(futures)

# ── run log ───────────────────────────────────────────────
run_meta = {
    "timestamp": datetime.datetime.now().isoformat(),
    "model": MODEL,
    "temperature": LLM_TEMPERATURE,
    "max_tokens": LLM_MAX_TOKENS,
    "system_prompt": SYSTEM_PROMPT,
    "user_template": USER_TEMPLATE,
    "total_generated": progress,
    "total_errors": errors,
}
with open(RUN_LOG, "w") as f:
    json.dump(run_meta, f, indent=2)

print(f"\n{'='*60}")
print(f"PHASE 2 COMPLETE — {progress} definitions, {errors} errors")
print(f"Definitions → {OUTPUT_CSV}")
print(f"Run log     → {RUN_LOG}")
print(f"{'='*60}")
