"""
epochs / Seed a definitions CSV from earlier runs before phase2.
=================================================================

phase2_generate_defs.py resumes on uid = sha256(word|epoch|context)[:16].
The definition prompt never sees the cell label, so a definition generated
for (word, context) in one run is valid for the same (word, context) in any
other partition (calendar epoch, pontificate, aligned slice). This script
pre-fills <dir>/definitions_epochs<suffix>.csv with every context that
already has a definition in one of the pool CSVs, rewriting epoch and uid
to the new cells. phase2 then only pays for what is genuinely new.

This is the step that was run inline (heredoc) for the K=50 and per-Pope
runs; it is a script now so the theological-control reruns are reproducible.

Usage:
    python epochs/seed_definitions_from_pools.py \
        --dir=epochs_v2/k50 --suffix=_controls_theo \
        --pools="epochs/output/definitions_epochs_controls_theo.csv,\
epochs_v2/kablation/definitions_epochs_controls_theo.csv,\
epochs_v2/newcorpus/definitions_epochs_controls_theo.csv"

    # per-Pope: keep only the production cells first
    python epochs/seed_definitions_from_pools.py \
        --dir=epochs_v2/popes --suffix=_controls_theo \
        --pools="epochs_v2/k50/definitions_epochs_controls_theo.csv" \
        --keep-epochs=1939_pius_xii,1958_john_xxiii,1963_paul_vi,\
1978_john_paul_ii,2005_benedict_xvi,2013_francis,2025_leo_xiv

Flags:
    --dir=<path>           run directory holding contexts_epochs<suffix>.csv
    --suffix=<str>         '', _controls, or _controls_theo
    --pools=<csv globs>    comma-separated paths/globs of definitions CSVs
    --keep-epochs=<csv>    if given, filter contexts to these cells and
                           rewrite contexts_epochs<suffix>.csv in place
    --force                overwrite an existing definitions CSV
"""

import glob
import hashlib
import os
import sys

import pandas as pd


def _argval(prefix, default=""):
    for a in sys.argv[1:]:
        if a.startswith(prefix):
            return a.split("=", 1)[1]
    return default


DIR = _argval("--dir=").strip()
SUFFIX = _argval("--suffix=").strip()
POOLS = [p for p in _argval("--pools=").split(",") if p.strip()]
KEEP = {e.strip() for e in _argval("--keep-epochs=").split(",") if e.strip()}
FORCE = "--force" in sys.argv

if not DIR or not POOLS:
    sys.exit("need --dir=<path> and --pools=<csv1,csv2,...>")

ctx_path = os.path.join(DIR, f"contexts_epochs{SUFFIX}.csv")
out_path = os.path.join(DIR, f"definitions_epochs{SUFFIX}.csv")
if os.path.exists(out_path) and not FORCE:
    sys.exit(f"{out_path} exists — pass --force to overwrite (phase2 would resume on it)")


def uid(word, epoch, ctx):
    return hashlib.sha256(f"{word}|{epoch}|{ctx}".encode()).hexdigest()[:16]


ctx = pd.read_csv(ctx_path)
n0 = len(ctx)
if KEEP:
    ctx = ctx[ctx["epoch"].isin(KEEP)].copy()
    ctx.to_csv(ctx_path, index=False)
    print(f"contexts: kept {len(ctx)}/{n0} rows in cells {sorted(KEEP)} -> rewrote {ctx_path}")
else:
    print(f"contexts: {n0} rows, cells {sorted(ctx['epoch'].unique())}")

files = sorted({f for pat in POOLS for f in glob.glob(pat.strip()) if os.path.isfile(f)})
if not files:
    sys.exit("no pool files matched")
pool = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
pool = pool.dropna(subset=["definition_clean"]).drop_duplicates(["word", "context"])
print(f"pool: {len(pool)} unique (word, context) definitions from {len(files)} files")

merged = ctx.merge(pool[["word", "context", "raw_definition", "definition_clean"]],
                   on=["word", "context"], how="inner")
merged["uid"] = [uid(w, e, c) for w, e, c in zip(merged["word"], merged["epoch"], merged["context"])]
merged = merged.drop_duplicates("uid")
seed = merged[["word", "epoch", "context", "raw_definition", "definition_clean", "uid"]]
seed.to_csv(out_path, index=False)

print(f"seeded {len(seed)}/{len(ctx)} contexts ({len(seed) / max(len(ctx), 1):.1%}); "
      f"{len(ctx) - len(seed)} left for phase2 -> {out_path}")
per_cell = seed.groupby("epoch").size().reindex(sorted(ctx["epoch"].unique()), fill_value=0)
need = ctx.groupby("epoch").size()
for e in need.index:
    print(f"   {e}: {per_cell[e]}/{need[e]} reused")
