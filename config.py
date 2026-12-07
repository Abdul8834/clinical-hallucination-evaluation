import os
import torch

MIMIC_PATH      = os.environ.get("MIMIC_PATH", "data/NOTEEVENTS.csv")
MODEL_PATH      = os.path.join(os.environ.get("MODEL_DIR", "models"), "Llama-3.1-8B-Instruct")
RESULTS_PATH    = "results/results.jsonl"
RESULTS_CSV     = "results/results_full.csv"

N_NOTES         = 200
RANDOM_SEED     = 42
MIN_WORDS       = 500
MAX_WORDS       = 3000
TRUNCATE_TOKENS = 512

TORCH_DTYPE     = torch.float16
DEVICE_MAP      = "auto"
MAX_NEW_TOKENS  = 512
TEMPERATURE     = 0.7
VERIFY_TEMP     = 0.0
DO_SAMPLE       = True

CONDITIONS      = ["loose", "strict", "strict_warning"]
INPUT_MODES     = ["full", "truncated"]
