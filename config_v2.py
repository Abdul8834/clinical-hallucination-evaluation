import os
import torch

# Paths are read from environment variables so the code runs on any machine.
#   MIMIC_PATH : path to MIMIC-III NOTEEVENTS.csv (default: data/NOTEEVENTS.csv)
#   MODEL_DIR  : folder holding the five downloaded models (default: models/)
MODEL_DIR = os.environ.get("MODEL_DIR", "models")

# ── Model registry ────────────────────────────────────────────────────────
MODELS = {
    "llama_3.1_8b":  os.path.join(MODEL_DIR, "Llama-3.1-8B-Instruct"),
    "mistral_7b":    os.path.join(MODEL_DIR, "Mistral-7B-Instruct-v0.1"),
    "biomistral_7b": os.path.join(MODEL_DIR, "BioMistral-7B"),
    "meditron3_8b":  os.path.join(MODEL_DIR, "Meditron3-8B"),
    "med42_8b":      os.path.join(MODEL_DIR, "Llama3-Med42-8B"),
}

MODEL_TYPES = {
    "llama_3.1_8b":  "general",
    "mistral_7b":    "general",
    "biomistral_7b": "clinical",
    "meditron3_8b":  "clinical",
    "med42_8b":      "clinical",
}

# ── Data settings ─────────────────────────────────────────────────────────
MIMIC_PATH   = os.environ.get("MIMIC_PATH", "data/NOTEEVENTS.csv")
RESULTS_V2   = "results_v2/results_v2.jsonl"
RESULTS_CSV  = "results_v2/results_v2_full.csv"

NOTE_CONFIGS = {
    "discharge": {
        "category":  "Discharge summary",
        "min_words": 500,
        "max_words": 3000,
        "n_sample":  500,
    },
    "radiology": {
        "category":  "Radiology",
        "min_words": 80,
        "max_words": 600,
        "n_sample":  200,
    },
    "physician": {
        "category":  "Physician",
        "min_words": 150,
        "max_words": 1500,
        "n_sample":  200,
    },
}

RANDOM_SEED     = 42
CONDITION       = "strict"
TRUNCATE_TOKENS = 512
TORCH_DTYPE     = torch.float16
DEVICE_MAP      = "auto"
MAX_NEW_TOKENS  = 512
TEMPERATURE     = 0.7
VERIFY_TEMP     = 0.0
