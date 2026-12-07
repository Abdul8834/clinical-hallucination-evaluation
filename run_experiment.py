import json, os, traceback
import pandas as pd
from tqdm import tqdm

from config import (RESULTS_PATH, RESULTS_CSV, CONDITIONS,
                    INPUT_MODES, RANDOM_SEED)
from src.data_loader        import load_discharge_summaries, truncate_note
from src.llm_interface      import summarize, verify
from src.hallucination_detector import (detect_entity_hallucinations,
                                         compute_nli_faithfulness)
from src.verifier           import parse_verification_output, compute_self_detection_metrics
from src.metrics            import compute_rouge, compute_bertscore

os.makedirs("results", exist_ok=True)


def already_done(note_id, condition, input_mode, done_set):
    return (str(note_id), condition, input_mode) in done_set


def load_done(path):
    done = set()
    if not os.path.exists(path):
        return done
    with open(path) as f:
        for line in f:
            try:
                r = json.loads(line)
                done.add((str(r["note_id"]), r["condition"], r["input_mode"]))
            except Exception:
                pass
    return done


def run():
    df       = load_discharge_summaries()
    done_set = load_done(RESULTS_PATH)
    print(f"Already completed: {len(done_set)} runs. Resuming...")

    total = len(df) * len(CONDITIONS) * len(INPUT_MODES)
    pbar  = tqdm(total=total, desc="Experiments")

    with open(RESULTS_PATH, "a") as fout:
        for _, row in df.iterrows():
            note_id = str(row["note_id"])
            full_note = row["TEXT"]
            trunc_note = truncate_note(full_note)

            for input_mode in INPUT_MODES:
                note_text = full_note if input_mode == "full" else trunc_note

                for condition in CONDITIONS:
                    pbar.update(1)

                    if already_done(note_id, condition, input_mode, done_set):
                        continue

                    try:
                        # Step 1: Summarize
                        summary = summarize(note_text, condition=condition)

                        # Step 2: Entity hallucination detection
                        entity_res = detect_entity_hallucinations(note_text, summary)

                        # Step 3: NLI faithfulness
                        nli_res = compute_nli_faithfulness(note_text, summary)

                        # Step 4: ROUGE + BERTScore
                        rouge_res = compute_rouge(note_text, summary)
                        bert_res  = compute_bertscore(note_text, summary)

                        # Step 5: Self-verification
                        verif_raw  = verify(note_text, summary)
                        verif_res  = parse_verification_output(verif_raw)

                        # Step 6: Self-detection metrics
                        detect_res = compute_self_detection_metrics(
                            entity_res["hallucinated_entities"],
                            verif_res["flagged_claims"],
                        )

                        result = {
                            "note_id":    note_id,
                            "condition":  condition,
                            "input_mode": input_mode,
                            "summary":    summary,
                            **entity_res,
                            **nli_res,
                            **rouge_res,
                            **bert_res,
                            **verif_res,
                            **detect_res,
                        }

                        # Remove non-serialisable list fields for CSV later
                        fout.write(json.dumps(result) + "\n")
                        fout.flush()
                        done_set.add((note_id, condition, input_mode))

                    except Exception as e:
                        print(f"\nERROR note={note_id} cond={condition} mode={input_mode}: {e}")
                        traceback.print_exc()
                        continue

    pbar.close()
    print("\nAll done. Converting to CSV...")

    rows = []
    with open(RESULTS_PATH) as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except Exception:
                pass
    pd.DataFrame(rows).to_csv(RESULTS_CSV, index=False)
    print(f"Saved {len(rows)} results to {RESULTS_CSV}")


if __name__ == "__main__":
    run()
