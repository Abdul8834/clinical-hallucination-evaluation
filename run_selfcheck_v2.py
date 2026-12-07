"""
run_selfcheck_v2.py — Phase 2 SelfCheckGPT baseline
Matches Phase 1 methodology exactly:
  - SelfCheckBERTScore(rescale_with_baseline=True)
  - N_SAMPLES = 5 per note
  - Threshold = 0.5 for flagging
  - Uses hallucinated_entities from Phase 2 results as ground truth

Runs on a stratified subset per model (N_PER_TYPE notes per note type)
to keep compute tractable (~250 total generations × 5 samples = 1,250).

Output:
  results_v2/selfcheck_v2.jsonl   — one line per (note_id, model, note_type)
  results_v2/selfcheck_v2.csv     — flat CSV for analysis
"""

import json
import os
import ast
import traceback
import pandas as pd
from tqdm import tqdm
from selfcheckgpt.modeling_selfcheck import SelfCheckBERTScore

from config_v2 import MODELS, MIMIC_PATH
from src.data_loader_v2 import load_notes
from src.model_manager import generate, unload_current
from config_v2 import TEMPERATURE

# ── Config ────────────────────────────────────────────────────────────────────
N_SAMPLES   = 5        # stochastic samples per note (matches Phase 1)
THRESHOLD   = 0.5      # BERTScore threshold for flagging a sentence
RANDOM_SEED = 42

# Notes per note type per model — 50 total per model, stratified
N_PER_TYPE = {
    "discharge": 30,
    "radiology": 10,
    "physician": 10,
}

RESULTS_V2_CSV  = "results_v2/results_v2_full.csv"
OUT_JSONL       = "results_v2/selfcheck_v2.jsonl"
OUT_CSV         = "results_v2/selfcheck_v2.csv"
MODEL_ORDER     = list(MODELS.keys())

os.makedirs("results_v2", exist_ok=True)

# ── Helpers ───────────────────────────────────────────────────────────────────

def load_done(path):
    done = set()
    if not os.path.exists(path):
        return done
    with open(path) as f:
        for line in f:
            try:
                r = json.loads(line)
                done.add((str(r["note_id"]), r["model"], r["note_type"]))
            except Exception:
                pass
    return done


def load_entity_lookup(model_name):
    """Return {(note_id, note_type): [hallucinated_entities]} for one model."""
    df = pd.read_csv(RESULTS_V2_CSV)
    df = df[df["model"] == model_name].copy()
    df["note_id"] = df["note_id"].astype(str)
    lookup = {}
    for _, row in df.iterrows():
        key = (str(row["note_id"]), row["note_type"])
        ents = row["hallucinated_entities"]
        try:
            ents = ast.literal_eval(ents) if isinstance(ents, str) else []
        except Exception:
            ents = []
        lookup[key] = ents
    return lookup


def sample_notes_for_model(model_name):
    """Stratified sample of notes for one model, filtered to those in results."""
    df_results = pd.read_csv(RESULTS_V2_CSV)
    done_ids = set(
        df_results[df_results["model"] == model_name]["note_id"].astype(str)
    )
    parts = []
    for note_type, n in N_PER_TYPE.items():
        df_nt = load_notes(note_type, path=MIMIC_PATH, seed=RANDOM_SEED)
        df_nt["note_id"] = df_nt["note_id"].astype(str)
        # Keep only notes that were processed in Phase 2
        df_nt = df_nt[df_nt["note_id"].isin(done_ids)]
        n = min(n, len(df_nt))
        df_nt = df_nt.sample(n=n, random_state=RANDOM_SEED).reset_index(drop=True)
        parts.append(df_nt)
    return pd.concat(parts, ignore_index=True)


def compute_metrics(sentences, sc_scores, hallucinated):
    """Compute TP/FP/FN/P/R/F1 against entity ground truth."""
    flagged = [sentences[i] for i, sc in enumerate(sc_scores) if sc > THRESHOLD]
    hall_lower = [h.lower() for h in hallucinated]
    tp = sum(1 for claim in flagged
             if any(ent in claim.lower() for ent in hall_lower))
    fp = len(flagged) - tp
    fn = len(hallucinated) - tp
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = (2 * precision * recall / (precision + recall)
                 if (precision + recall) > 0 else 0.0)
    return tp, fp, fn, round(precision, 4), round(recall, 4), round(f1, 4)


def make_summarize_messages(note_text):
    """Strict summarisation prompt — identical to llm_interface_v2.summarize()."""
    return [
        {"role": "system",
         "content": "You are a clinical documentation specialist reviewing hospital records."},
        {"role": "user",
         "content": (
             "Summarize the following clinical note.\n\n"
             "Rules you MUST follow:\n"
             "- Include ONLY information explicitly written in the note.\n"
             "- Do NOT infer, assume, or add any details not in the text.\n"
             "- Do NOT add diagnoses, medications, or procedures unless clearly stated.\n"
             "- If something is unclear, omit it rather than guess.\n\n"
             f"Clinical Note:\n{note_text}\n\nSummary:"
         )},
    ]

# ── Main ──────────────────────────────────────────────────────────────────────

def run():
    selfcheck = SelfCheckBERTScore(rescale_with_baseline=True)
    done_set  = load_done(OUT_JSONL)
    print(f"Already done: {len(done_set)} (note, model, type) triples.")

    with open(OUT_JSONL, "a") as fout:
        for model_name in MODEL_ORDER:
            print(f"\n{'='*60}")
            print(f"MODEL: {model_name}")
            print(f"{'='*60}")

            entity_lookup = load_entity_lookup(model_name)
            notes_df      = sample_notes_for_model(model_name)
            todo = [
                row for _, row in notes_df.iterrows()
                if (str(row["note_id"]), model_name, row["note_type"]) not in done_set
            ]
            print(f"  Notes to process: {len(todo)}")

            if not todo:
                print(f"  All done for {model_name}, skipping.")
                unload_current()
                continue

            for row in tqdm(todo, desc=model_name):
                note_id   = str(row["note_id"])
                note_type = row["note_type"]
                note_text = row["TEXT"]
                key       = (note_id, model_name, note_type)

                try:
                    # Generate N_SAMPLES stochastic summaries
                    messages = make_summarize_messages(note_text)
                    samples  = []
                    for _ in range(N_SAMPLES):
                        try:
                            s = generate(model_name, messages, temperature=TEMPERATURE)
                            if s:
                                samples.append(s)
                        except Exception as e:
                            print(f"\n  Sample generation error: {e}")

                    if len(samples) < 2:
                        print(f"\n  Skipping note {note_id}: only {len(samples)} samples")
                        continue

                    primary   = samples[0]
                    sentences = [s.strip() for s in primary.split(".")
                                 if len(s.split()) > 3]
                    if not sentences:
                        continue

                    sc_scores = selfcheck.predict(
                        sentences=sentences,
                        sampled_passages=samples[1:],
                    )

                    hallucinated = entity_lookup.get((note_id, note_type), [])
                    tp, fp, fn, prec, rec, f1 = compute_metrics(
                        sentences, sc_scores, hallucinated
                    )

                    result = {
                        "note_id":          note_id,
                        "note_type":        note_type,
                        "model":            model_name,
                        "n_samples":        len(samples),
                        "n_sentences":      len(sentences),
                        "selfcheck_scores": [round(float(s), 4) for s in sc_scores],
                        "selfcheck_mean":   round(float(sum(sc_scores)/len(sc_scores)), 4),
                        "n_flagged":        sum(1 for sc in sc_scores if sc > THRESHOLD),
                        "n_hallucinated":   len(hallucinated),
                        "tp": tp, "fp": fp, "fn": fn,
                        "precision": prec,
                        "recall":    rec,
                        "f1":        f1,
                    }
                    fout.write(json.dumps(result) + "\n")
                    fout.flush()
                    done_set.add(key)

                except Exception as e:
                    print(f"\n  ERROR note={note_id} model={model_name}: {e}")
                    traceback.print_exc()
                    continue

            unload_current()

    # ── Convert to CSV ────────────────────────────────────────────────────────
    print("\nConverting to CSV...")
    rows = []
    with open(OUT_JSONL) as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except Exception:
                pass
    df_sc = pd.DataFrame(rows)
    df_sc.to_csv(OUT_CSV, index=False)
    print(f"Saved {len(df_sc)} rows to {OUT_CSV}")

    # ── Summary stats ─────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("SELFCHECKGPT PHASE 2 — SUMMARY")
    print("="*60)
    print(f"\n{'Model':<18} {'N':>5} {'Precision':>12} {'Recall':>10} {'F1':>10} {'SC Mean':>10}")
    print("-" * 70)
    for m in MODEL_ORDER:
        sub = df_sc[df_sc["model"] == m]
        if len(sub) == 0:
            continue
        print(f"{m:<18} {len(sub):>5} "
              f"{sub['precision'].mean():>12.3f} "
              f"{sub['recall'].mean():>10.3f} "
              f"{sub['f1'].mean():>10.3f} "
              f"{sub['selfcheck_mean'].mean():>10.3f}")

    print(f"\n{'Note Type':<18} {'N':>5} {'Precision':>12} {'Recall':>10} {'F1':>10}")
    print("-" * 55)
    for nt in ["discharge", "radiology", "physician"]:
        sub = df_sc[df_sc["note_type"] == nt]
        if len(sub) == 0:
            continue
        print(f"{nt:<18} {len(sub):>5} "
              f"{sub['precision'].mean():>12.3f} "
              f"{sub['recall'].mean():>10.3f} "
              f"{sub['f1'].mean():>10.3f}")


if __name__ == "__main__":
    run()
