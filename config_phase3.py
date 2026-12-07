"""
config_phase3.py — Configuration for Phase 3: Cross-Model Verification

Design:
  Tier 1 (main):  Mistral 7B verifies all 4 other models' summaries — full 900 notes each
  Tier 2 (suppl): Full 5×4 cross-verification matrix — 50 notes per pair
"""

import torch

# ── Output paths ──────────────────────────────────────────────────────────────
RESULTS_V2_CSV    = "results_v2/results_v2_full.csv"   # pre-generated summaries
PHASE3_DIR        = "results_phase3"
TIER1_JSONL       = "results_phase3/tier1_cross_verif.jsonl"
TIER1_CSV         = "results_phase3/tier1_cross_verif.csv"
TIER2_JSONL       = "results_phase3/tier2_matrix.jsonl"
TIER2_CSV         = "results_phase3/tier2_matrix.csv"

# ── Tier 1: Mistral as universal verifier ────────────────────────────────────
# Mistral 7B had the highest self-verification F1 (0.168) — best available verifier
TIER1_VERIFIER    = "mistral_7b"
TIER1_GENERATORS  = ["llama_3.1_8b", "biomistral_7b", "meditron3_8b", "med42_8b"]
TIER1_N_NOTES     = 900   # full scale — all notes per generator

# ── Tier 2: Full cross-verification matrix ───────────────────────────────────
TIER2_N_NOTES     = 50    # subset per pair — stratified 30/10/10
TIER2_N_PER_TYPE  = {"discharge": 30, "radiology": 10, "physician": 10}
TIER2_RANDOM_SEED = 42

ALL_MODELS = [
    "llama_3.1_8b",
    "mistral_7b",
    "biomistral_7b",
    "meditron3_8b",
    "med42_8b",
]

# All generator-verifier pairs where generator != verifier
TIER2_PAIRS = [
    (gen, ver)
    for gen in ALL_MODELS
    for ver in ALL_MODELS
    if gen != ver
]

# ── Hardware ──────────────────────────────────────────────────────────────────
TORCH_DTYPE = torch.float16
DEVICE_MAP  = "auto"
VERIFY_TEMP = 0.0          # deterministic verification (matches Phase 2)
MAX_NEW_TOKENS = 512

# ── Model labels ──────────────────────────────────────────────────────────────
MODEL_LABELS = {
    "llama_3.1_8b":  "LLaMA 3.1 8B",
    "mistral_7b":    "Mistral 7B",
    "biomistral_7b": "BioMistral 7B",
    "meditron3_8b":  "Meditron3 8B",
    "med42_8b":      "Med42 8B",
}

MODEL_TYPES = {
    "llama_3.1_8b":  "general",
    "mistral_7b":    "general",
    "biomistral_7b": "clinical",
    "meditron3_8b":  "clinical",
    "med42_8b":      "clinical",
}
