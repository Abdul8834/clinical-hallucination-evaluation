import json
import os
import sys
import ast
from pathlib import Path
import pandas as pd
from tqdm import tqdm

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
for path in (CURRENT_DIR, PROJECT_ROOT):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from selfcheckgpt.modeling_selfcheck import SelfCheckBERTScore
from src.data_loader import load_discharge_summaries
from src.llm_interface import summarize, load_model

N_SAMPLES = 5
N_NOTES   = 50
CONDITION = "strict"
OUT_PATH  = "results/selfcheck_results.jsonl"

os.makedirs("results", exist_ok=True)

def run():
    # Load precomputed entity hallucinations from main experiment
    df_main = pd.read_csv("results/results_full.csv")
    df_main = df_main[
        (df_main["condition"] == CONDITION) &
        (df_main["input_mode"] == "full")
    ].copy()
    df_main["note_id"] = df_main["note_id"].astype(str)
    entity_lookup = dict(zip(
        df_main["note_id"],
        df_main["hallucinated_entities"].apply(
            lambda x: ast.literal_eval(x) if isinstance(x, str) else []
        )
    ))

    df        = load_discharge_summaries()
    df        = df.head(N_NOTES).reset_index(drop=True)
    df["note_id"] = df["note_id"].astype(str)
    selfcheck = SelfCheckBERTScore(rescale_with_baseline=True)
    load_model()

    done = set()
    if os.path.exists(OUT_PATH):
        with open(OUT_PATH) as f:
            for line in f:
                try:
                    done.add(json.loads(line)["note_id"])
                except:
                    pass
    print(f"Already done: {len(done)}. Resuming...")

    with open(OUT_PATH, "a") as fout:
        for _, row in tqdm(df.iterrows(), total=N_NOTES):
            note_id   = str(row["note_id"])
            note_text = row["TEXT"]

            if note_id in done:
                continue

            # Generate N_SAMPLES summaries
            samples = []
            for _ in range(N_SAMPLES):
                try:
                    samples.append(summarize(note_text, condition=CONDITION))
                except Exception as e:
                    print(f"Generation error: {e}")

            if len(samples) < 2:
                continue

            primary   = samples[0]
            sentences = [s.strip() for s in primary.split(".")
                         if len(s.split()) > 3]

            if not sentences:
                continue

            try:
                sc_scores = selfcheck.predict(
                    sentences=sentences,
                    sampled_passages=samples[1:],
                )
            except Exception as e:
                print(f"SelfCheck error on note {note_id}: {e}")
                continue

            # Use precomputed hallucinated entities
            hallucinated = entity_lookup.get(note_id, [])
            THRESHOLD    = 0.5
            sc_flagged   = [sentences[i] for i, sc in enumerate(sc_scores)
                            if sc > THRESHOLD]

            tp = sum(1 for claim in sc_flagged
                     if any(ent in claim.lower()
                            for ent in [h.lower() for h in hallucinated]))
            fp = len(sc_flagged) - tp
            fn = len(hallucinated) - tp
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1        = (2 * precision * recall / (precision + recall)
                         if (precision + recall) > 0 else 0.0)

            result = {
                "note_id":            note_id,
                "condition":          CONDITION,
                "n_samples":          len(samples),
                "hallucination_rate": len(hallucinated) / max(1, len(sentences)),
                "selfcheck_scores":   [round(float(s), 4) for s in sc_scores],
                "selfcheck_mean":     round(float(sum(sc_scores) / len(sc_scores)), 4),
                "n_flagged":          len(sc_flagged),
                "tp": tp, "fp": fp, "fn": fn,
                "precision":          round(precision, 4),
                "recall":             round(recall, 4),
                "f1":                 round(f1, 4),
            }
            fout.write(json.dumps(result) + "\n")
            fout.flush()
            done.add(note_id)

    print(f"Done. Results saved to {OUT_PATH}")

    rows = []
    with open(OUT_PATH) as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except:
                pass
    df_sc = pd.DataFrame(rows)
    print("\n=== SelfCheckGPT Results (n=50, strict condition) ===")
    print(f"  Precision : {df_sc['precision'].mean():.3f}")
    print(f"  Recall    : {df_sc['recall'].mean():.3f}")
    print(f"  F1        : {df_sc['f1'].mean():.3f}")
    print(f"  SC Mean   : {df_sc['selfcheck_mean'].mean():.3f}")

if __name__ == "__main__":
    run()