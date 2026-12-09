"""
Unified configuration for all LSC pipelines.
Every script imports from here — no hardcoded paths or magic numbers.
"""
import os
import random
import numpy as np

# ─────────────────────────────────────────────
# 1. PATHS
# ─────────────────────────────────────────────
# Detect environment: cluster vs local
_ON_CLUSTER = os.path.exists("/data/sdutoi")

DATA_DIR = "/data/sdutoi/vatican_data" if _ON_CLUSTER else os.path.join(
    os.path.dirname(__file__), "data"
)

CORPUS_PARQUET = os.path.join(DATA_DIR, "vatican_italian_corpus.parquet")
CORPUS_LEMMATIZED_PARQUET = os.path.join(DATA_DIR, "vatican_italian_corpus_lemmatized.parquet")

# Pipeline output directories — on cluster go to persistent /data, locally stay in repo
_REPO_DIR = os.path.dirname(os.path.abspath(__file__))

BINARY_OUTPUT_DIR = (os.path.join(DATA_DIR, "binary", "output") if _ON_CLUSTER
                     else os.path.join(_REPO_DIR, "binary", "output"))
BINARY_MMD_OUTPUT_DIR = (os.path.join(DATA_DIR, "binary_mmd", "output") if _ON_CLUSTER
                         else os.path.join(_REPO_DIR, "binary_mmd", "output"))
EPOCHS_OUTPUT_DIR = (os.path.join(DATA_DIR, "epochs", "output") if _ON_CLUSTER
                     else os.path.join(_REPO_DIR, "epochs", "output"))
EPOCHS_MMD_OUTPUT_DIR = (os.path.join(DATA_DIR, "epochs_mmd", "output") if _ON_CLUSTER
                         else os.path.join(_REPO_DIR, "epochs_mmd", "output"))

# API key — single source of truth
# Supports OpenAI keys (sk-...) and OpenRouter keys (sk-or-v1-...) in the
# same file; OpenRouter is auto-detected from the key prefix.
API_KEY_PATH = os.path.expanduser("~/.api_keys/openai")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


def load_api_key() -> str:
    """Read LLM API key from the standard location."""
    with open(API_KEY_PATH, "r") as f:
        return f.read().strip()


def using_openrouter(api_key: str | None = None) -> bool:
    key = api_key if api_key is not None else load_api_key()
    return key.startswith("sk-or-")


def resolve_llm_model(model: str | None = None) -> str:
    """Map bare OpenAI model ids to OpenRouter slugs when needed."""
    name = model or LLM_API_MODEL
    if using_openrouter() and "/" not in name:
        return f"openai/{name}"
    return name


def make_llm_client():
    """OpenAI-compatible client; routes to OpenRouter when key is sk-or-…."""
    import openai

    key = load_api_key()
    if using_openrouter(key):
        return openai.OpenAI(api_key=key, base_url=OPENROUTER_BASE_URL)
    return openai.OpenAI(api_key=key)

# ─────────────────────────────────────────────
# 2. ERAS
# ─────────────────────────────────────────────
# Binary split with 20-year Vatican II buffer zone (1949–1968 excluded)
BINARY_ERA_1 = (1800, 1948)   # Pre-Vatican II
BINARY_ERA_2 = (1969, 2025)   # Post-Vatican II

# Multi-epoch split (for the epochs pipeline)
EPOCHS = {
    "1800_1890": (1800, 1890),
    "1891_1958": (1891, 1958),
    "1959_1978": (1959, 1978),
    "1979_2012": (1979, 2012),
    "2013_2024": (2013, 2024),   # Francis era (2024 = last full Francis year)
    "2025_2026": (2025, 2026),   # Leo XIV era (2026 scrape, through Aug 2026)
}

# Pontificates don't align with calendar years: 2025 contains both Francis
# (2,229 paragraphs) and Leo XIV (8,591). Phase-1 mining applies this
# per-epoch author restriction when the corpus has an `author` column, so
# the 2025_2026 cell is pure Leo XIV. Epochs 1-5 are untouched (frozen
# backbone; unchanged sampling and comparability with earlier runs).
EPOCH_AUTHOR_FILTER = {
    "2025_2026": {"Leo XIV"},
}

# ─────────────────────────────────────────────
# 3. MODELS
# ─────────────────────────────────────────────
EMBEDDER_MODEL = "Qwen/Qwen3-Embedding-0.6B"
SPACY_MODEL = "it_core_news_sm"
LLM_API_MODEL = "gpt-5.4"       # definition generation

# ─────────────────────────────────────────────
# 4. PIPELINE PARAMETERS
# ─────────────────────────────────────────────
# Context mining
CONTEXT_WINDOW_RADIUS = 35           # tokens each side of target word
SAMPLES_PER_ERA = 40                 # diversity-sampled windows per era (binary)
SAMPLES_PER_EPOCH = 15               # diversity-sampled windows per epoch (timeline)
MIN_SAMPLES_PER_ERA = 10             # skip word if fewer available
MIN_SAMPLES_PER_EPOCH = 5            # skip epoch if fewer available

# Definition generation
LLM_TEMPERATURE = 0.0                # deterministic output
LLM_MAX_TOKENS = 60
LLM_MAX_WORKERS = 10                 # parallel API threads

# t-stat masking (Mitsuzawa-inspired variable selection)
TSTAT_RETENTION_RATE = 0.15          # keep top 15 % of dimensions
TSTAT_MIN_DIMS = 10                  # never fewer than this
TSTAT_FDR_ALPHA = 0.05               # BH correction on per-dim t-tests

# Statistical significance
PERMUTATION_ITERS = 1000             # null distribution size
BOOTSTRAP_ITERS = 200                # confidence interval resamples
BOOTSTRAP_CI = 0.95
FDR_ALPHA = 0.05                     # BH correction across words

# Mitsuzawa-style epoch-pair pipeline
MMD_TRAIN_FRACTION = 0.7             # train split for variable selection
MMD_MIN_TRAIN_SAMPLES = 3            # minimum per epoch after split
MMD_CALIBRATION_SAMPLES = 100        # per-epoch samples for global bandwidth calibration
MMD_VARIABLE_FDR_ALPHA = 0.05        # BH correction on per-dim MMD tests
MMD_VARIABLE_MIN_DIMS = 10           # fallback minimum selected dims
MMD_VARIABLE_TOPK = None             # optional fixed cap; None keeps all BH-significant dims
MMD_PAIR_PERMUTATION_ITERS = 200     # pair-level null on held-out test split
MMD_VARIABLE_PERMUTATION_ITERS = 100 # per-dimension null on train split

# ─────────────────────────────────────────────
# 5. SEED CHAIN  (call once at script start)
# ─────────────────────────────────────────────
MASTER_SEED = 42

def set_all_seeds(seed: int = MASTER_SEED):
    """Pin every RNG in the pipeline."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass

# ─────────────────────────────────────────────
# 6. CORPUS HELPERS
# ─────────────────────────────────────────────
def load_corpus(lemmatized: bool = True):
    """Load the Vatican parquet with deterministic row order."""
    import pandas as pd
    path = CORPUS_LEMMATIZED_PARQUET if lemmatized else CORPUS_PARQUET
    df = pd.read_parquet(path)
    df = df.sort_values(["year", "doc_id", "text"]).reset_index(drop=True)
    return df
