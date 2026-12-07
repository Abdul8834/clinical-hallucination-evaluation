"""
run_phase3.py — Cross-Model Verification (Phase 3)

Usage:
    python run_phase3.py --tier 1          # Tier 1: Mistral verifies all generators
    python run_phase3.py --tier 2          # Tier 2: Full matrix, 50 notes per pair
    python run_phase3.py --tier 1 2        # Both tiers sequentially

Key design decisions:
  - Summaries are loaded from results_v2_full.csv (no re-generation needed)
  - Only the VERIFIER model is loaded into GPU at any time
  - Verification prompt is identical to Phase 2 (llm_interface_v2._prompt_verification)
  - Ground truth (hallucinated_entities) pulled from Phase 2 results
  - Fully resumable via JSONL checkpoint

Expected runtime:
  Tier 1: ~4 generators × 900 notes × ~30s/verif = ~30 hours (Mistral only loaded once per generator batch)
  Tier 2: 20 pairs × 50 notes × ~30s/verif = ~8 hours
"""

import argparse
import json
import os
import ast
import traceback
import pandas as pd
import numpy as np
from tqdm import tqdm

from config_phase3 import (
    RESULTS_V2_CSV, PHASE3_DIR,
    TIER1_JSONL, TIER1_CSV, TIER1_VERIFIER, TIER1_GENERATORS, TIER1_N_NOTES,
    TIER2_JSONL, TIER2_CSV, TIER2_PAIRS, TIER2_N_NOTES, TIER2_N_PER_TYPE, TIER2_RANDOM_SEED,
    ALL_MODELS, MODEL_LABELS, VERIFY_TEMP, MAX_NEW_TOKENS,
)
from src.model_manager import generate, unload_current
from src.verifier import parse_verification_output, compute_self_detection_metrics

os.makedirs(PHASE3_DIR, exist_ok=True)

# ── Verification prompt (identical to Phase 2) ────────────────────────────────
SYSTEM_VERIFIER = "You are a clinical fact-checker performing a strict accuracy audit."

def _prompt_verification(note, summary):
    return (
        "You are auditing a clinical summary for factual accuracy.\n\n"
        "SOURCE (original clinical note):\n"
        f"{note}\n\n"
        "SUMMARY (to audit):\n"
        f"{summary}\n\n"
        "Instructions:\n"
        "- Read the SUMMARY sentence by sentence.\n"
        "- For each claim ask: Is this explicitly stated in the SOURCE?\n"
        "- If NO  -> output it prefixed with UNSUPPORTED:\n"
        "- If YES -> skip it.\n"
        "- Be strict. Do not give benefit of the doubt.\n"
        "- If everything is supported output exactly: VERDICT: FULLY SUPPORTED\n\n"
        "Audit Result:"
    )

def cross_verify(verifier_model, note_text, summary_text):
    """Run verification prompt using verifier_model on a summary it did not generate."""
    messages = [
        {"role": "system", "content": SYSTEM_VERIFIER},
        {"role": "user",   "content": _prompt_verification(note_text, summary_text)},
    ]
    return generate(verifier_model, messages, temperature=VERIFY_TEMP,
                    max_new_tokens=MAX_NEW_TOKENS)

# ── Helpers ───────────────────────────────────────────────────────────────────

def load_phase2_results():
    df = pd.read_csv(RESULTS_V2_CSV)
    df["note_id"] = df["note_id"].astype(str)
    df["hallucinated_entities"] = df["hallucinated_entities"].apply(
        lambda x: ast.literal_eval(x) if isinstance(x, str) else []
    )
    return df

def load_note_texts():
    """Load original note texts via the same pipeline as Phase 2."""
    from src.data_loader_v2 import load_notes
    from config_v2 import MIMIC_PATH
    lookup = {}
    for note_type in ["discharge", "radiology", "physician"]:
        df_nt = load_notes(note_type, path=MIMIC_PATH, seed=42)
        df_nt["note_id"] = df_nt["note_id"].astype(str)
        for _, row in df_nt.iterrows():
            lookup[row["note_id"]] = row["TEXT"]
    print(f"  Loaded {len(lookup)} source notes.")
    return lookup

def load_done(path):
    done = set()
    if not os.path.exists(path):
        return done
    with open(path) as f:
        for line in f:
            try:
                r = json.loads(line)
                done.add((str(r["note_id"]), r["generator"], r["verifier"], r["note_type"]))
            except Exception:
                pass
    return done

def run_verification_batch(rows_to_run, verifier, out_path, done_set, df_phase2):
    """
    Core loop: load verifier once, run verification on all rows, save results.
    rows_to_run: list of dicts with note_id, generator, note_type, summary, hallucinated_entities
    """
    print(f"\n  Verifier: {MODEL_LABELS[verifier]}")
    print(f"  Notes to process: {len(rows_to_run)}")

    if not rows_to_run:
        print("  All done, skipping.")
        return

    with open(out_path, "a") as fout:
        for row in tqdm(rows_to_run, desc=f"→ {MODEL_LABELS[verifier]}"):
            note_id   = str(row["note_id"])
            generator = row["generator"]
            note_type = row["note_type"]
            summary   = row["summary"]
            note_text = row["note_text"]
            hall_ents = row["hallucinated_entities"]
            key = (note_id, generator, verifier, note_type)

            try:
                verif_raw = cross_verify(verifier, note_text, summary)
                verif_res = parse_verification_output(verif_raw)
                detect_res = compute_self_detection_metrics(
                    hall_ents, verif_res["flagged_claims"]
                )
                # Also get Phase 2 self-verification for this exact note
                sv_row = df_phase2[
                    (df_phase2["note_id"] == note_id) &
                    (df_phase2["model"]   == generator) &
                    (df_phase2["note_type"] == note_type)
                ]
                sv_f1 = float(sv_row["f1"].iloc[0]) if len(sv_row) > 0 else None
                sv_f1 = min(sv_f1, 1.0) if sv_f1 is not None else None

                result = {
                    "note_id":          note_id,
                    "note_type":        note_type,
                    "generator":        generator,
                    "verifier":         verifier,
                    "is_self_verif":    generator == verifier,
                    "hallucination_rate": row["hallucination_rate"],
                    "n_hallucinated":   len(hall_ents),
                    **verif_res,
                    **detect_res,
                    "self_verif_f1":    sv_f1,   # Phase 2 same-model F1 for comparison
                }
                # Serialise lists
                for k in ["flagged_claims"]:
                    if k in result and isinstance(result[k], (list, set)):
                        result[k] = list(result[k])

                fout.write(json.dumps(result) + "\n")
                fout.flush()
                done_set.add(key)

            except Exception as e:
                print(f"\n  ERROR note={note_id} gen={generator} ver={verifier}: {e}")
                traceback.print_exc()
                continue

# ── TIER 1 ────────────────────────────────────────────────────────────────────

def run_tier1(df_phase2, note_lookup):
    """Mistral verifies all 4 other generators — full 900 notes each."""
    print("\n" + "="*65)
    print("TIER 1: Mistral 7B as universal verifier (full scale)")
    print("="*65)

    done_set = load_done(TIER1_JSONL)
    print(f"Already done: {len(done_set)} triples.")

    for generator in TIER1_GENERATORS:
        print(f"\n{'─'*50}")
        print(f"Generator: {MODEL_LABELS[generator]}")

        # Get all Phase 2 rows for this generator
        gen_df = df_phase2[df_phase2["model"] == generator].copy()

        rows_to_run = []
        for _, row in gen_df.iterrows():
            note_id   = str(row["note_id"])
            note_type = row["note_type"]
            key = (note_id, generator, TIER1_VERIFIER, note_type)
            if key in done_set:
                continue
            note_text = note_lookup.get(note_id)
            if not note_text:
                continue
            rows_to_run.append({
                "note_id":              note_id,
                "note_type":            note_type,
                "generator":            generator,
                "summary":              str(row["summary"]),
                "note_text":            note_text,
                "hallucinated_entities": row["hallucinated_entities"],
                "hallucination_rate":   row["hallucination_rate"],
            })

        run_verification_batch(rows_to_run, TIER1_VERIFIER, TIER1_JSONL, done_set, df_phase2)

    unload_current()
    _save_csv(TIER1_JSONL, TIER1_CSV)
    _print_tier1_summary()

def _print_tier1_summary():
    if not os.path.exists(TIER1_CSV):
        return
    df = pd.read_csv(TIER1_CSV)
    df["f1"] = df["f1"].clip(0, 1)
    df["self_verif_f1"] = df["self_verif_f1"].clip(0, 1)

    print(f"\n{'='*65}")
    print("TIER 1 SUMMARY — Mistral as verifier vs self-verification")
    print(f"{'='*65}")
    print(f"\n{'Generator':<18} {'N':>5} {'Cross F1':>12} {'Self F1':>12} {'Ratio':>8} {'Δ F1':>8}")
    print("─" * 65)
    for gen in TIER1_GENERATORS:
        sub = df[df["generator"] == gen]
        if len(sub) == 0:
            continue
        cross_f1 = sub["f1"].mean()
        self_f1  = sub["self_verif_f1"].dropna().mean()
        ratio    = cross_f1 / self_f1 if self_f1 > 0 else float("inf")
        delta    = cross_f1 - self_f1
        print(f"{MODEL_LABELS[gen]:<18} {len(sub):>5} {cross_f1:>12.3f} {self_f1:>12.3f} "
              f"{ratio:>8.2f}x {delta:>+8.3f}")

# ── TIER 2 ────────────────────────────────────────────────────────────────────

def run_tier2(df_phase2, note_lookup):
    """Full 5×4 cross-verification matrix, 50 notes per pair."""
    print("\n" + "="*65)
    print("TIER 2: Full cross-verification matrix (50 notes per pair)")
    print("="*65)

    done_set = load_done(TIER2_JSONL)
    print(f"Already done: {len(done_set)} triples.")

    # Build fixed 50-note sample per generator (same notes across all verifiers)
    generator_samples = {}
    for generator in ALL_MODELS:
        gen_df = df_phase2[df_phase2["model"] == generator].copy()
        parts  = []
        for note_type, n in TIER2_N_PER_TYPE.items():
            sub = gen_df[gen_df["note_type"] == note_type]
            n   = min(n, len(sub))
            parts.append(sub.sample(n=n, random_state=TIER2_RANDOM_SEED))
        generator_samples[generator] = pd.concat(parts).reset_index(drop=True)

    # Group pairs by verifier to load each verifier model only once
    from itertools import groupby
    pairs_by_verifier = {}
    for gen, ver in TIER2_PAIRS:
        pairs_by_verifier.setdefault(ver, []).append(gen)

    for verifier, generators in pairs_by_verifier.items():
        print(f"\n{'─'*50}")
        print(f"Verifier: {MODEL_LABELS[verifier]}")

        all_rows = []
        for generator in generators:
            sample_df = generator_samples[generator]
            for _, row in sample_df.iterrows():
                note_id   = str(row["note_id"])
                note_type = row["note_type"]
                key = (note_id, generator, verifier, note_type)
                if key in done_set:
                    continue
                note_text = note_lookup.get(note_id)
                if not note_text:
                    continue
                all_rows.append({
                    "note_id":              note_id,
                    "note_type":            note_type,
                    "generator":            generator,
                    "summary":              str(row["summary"]),
                    "note_text":            note_text,
                    "hallucinated_entities": row["hallucinated_entities"],
                    "hallucination_rate":   row["hallucination_rate"],
                })

        run_verification_batch(all_rows, verifier, TIER2_JSONL, done_set, df_phase2)

    unload_current()
    _save_csv(TIER2_JSONL, TIER2_CSV)
    _print_tier2_summary()

def _print_tier2_summary():
    if not os.path.exists(TIER2_CSV):
        return
    df = pd.read_csv(TIER2_CSV)
    df["f1"] = df["f1"].clip(0, 1)

    print(f"\n{'='*65}")
    print("TIER 2 — Cross-verification F1 matrix (rows=generator, cols=verifier)")
    print(f"{'='*65}")

    matrix = df.groupby(["generator","verifier"])["f1"].mean().unstack()
    matrix = matrix.reindex(index=ALL_MODELS, columns=ALL_MODELS)
    matrix.index   = [MODEL_LABELS[m] for m in matrix.index]
    matrix.columns = [MODEL_LABELS[m] for m in matrix.columns]

    # Add self-verification diagonal from Phase 2
    phase2 = pd.read_csv(RESULTS_V2_CSV)
    phase2["f1"] = phase2["f1"].clip(0, 1)
    for m in ALL_MODELS:
        sv_f1 = phase2[phase2["model"] == m]["f1"].mean()
        matrix.loc[MODEL_LABELS[m], MODEL_LABELS[m]] = sv_f1

    print(matrix.round(3).fillna("—").to_string())
    print("\n  Diagonal = self-verification (Phase 2). Off-diagonal = cross-verification.")

# ── CSV conversion ────────────────────────────────────────────────────────────

def _save_csv(jsonl_path, csv_path):
    rows = []
    with open(jsonl_path) as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except Exception:
                pass
    if rows:
        pd.DataFrame(rows).to_csv(csv_path, index=False)
        print(f"\nSaved {len(rows)} rows to {csv_path}")

# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Phase 3: Cross-model verification")
    parser.add_argument("--tier", nargs="+", type=int, choices=[1, 2], default=[1],
                        help="Which tier(s) to run: 1, 2, or 1 2")
    args = parser.parse_args()

    print("Loading Phase 2 results and source notes...")
    df_phase2   = load_phase2_results()
    note_lookup = load_note_texts()
    print(f"Phase 2 rows loaded: {len(df_phase2)}")

    if 1 in args.tier:
        run_tier1(df_phase2, note_lookup)
    if 2 in args.tier:
        run_tier2(df_phase2, note_lookup)

    print("\nPhase 3 complete.")

if __name__ == "__main__":
    main()
