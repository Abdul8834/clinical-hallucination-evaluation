import json
import os
import traceback
import pandas as pd
from tqdm import tqdm

from config_v2 import MODELS, RESULTS_V2, RESULTS_CSV, CONDITION
from src.data_loader_v2 import load_all_notes, truncate_note
from src.llm_interface_v2 import summarize, verify
from src.hallucination_detector import (
    detect_entity_hallucinations, compute_nli_faithfulness
)
from src.verifier import parse_verification_output, compute_self_detection_metrics
from src.metrics import compute_rouge, compute_bertscore
from src.model_manager import unload_current

os.makedirs("results_v2", exist_ok=True)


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


def run():
    notes_df = load_all_notes()
    done_set = load_done(RESULTS_V2)
    print(f"Total notes: {len(notes_df)} | Already done: {len(done_set)}")

    model_names = list(MODELS.keys())

    for model_name in model_names:
        print(f"\n{'='*60}")
        print(f"MODEL: {model_name}")
        print(f"{'='*60}")

        model_notes = [
            row for _, row in notes_df.iterrows()
            if (str(row["note_id"]), model_name, row["note_type"]) not in done_set
        ]
        print(f"  Remaining runs for this model: {len(model_notes)}")

        if not model_notes:
            print(f"  All done for {model_name}, skipping.")
            continue

        with open(RESULTS_V2, "a") as fout:
            for row in tqdm(model_notes, desc=model_name):
                note_id   = str(row["note_id"])
                note_type = row["note_type"]
                note_text = row["TEXT"]

                try:
                    summary      = summarize(model_name, note_text)
                    entity_res   = detect_entity_hallucinations(note_text, summary)
                    nli_res      = compute_nli_faithfulness(note_text, summary)
                    rouge_res    = compute_rouge(note_text, summary)
                    bert_res     = compute_bertscore(note_text, summary)
                    verif_raw    = verify(model_name, note_text, summary)
                    verif_res    = parse_verification_output(verif_raw)
                    detect_res   = compute_self_detection_metrics(
                        entity_res["hallucinated_entities"],
                        verif_res["flagged_claims"],
                    )
                    result = {
                        "note_id":   note_id,
                        "note_type": note_type,
                        "model":     model_name,
                        "condition": CONDITION,
                        "summary":   summary,
                        **entity_res,
                        **nli_res,
                        **rouge_res,
                        **bert_res,
                        **verif_res,
                        **detect_res,
                    }
                    for key in ["note_entities","summary_entities","hallucinated_entities"]:
                        if key in result:
                            result[key] = list(result[key])
                    fout.write(json.dumps(result) + "\n")
                    fout.flush()
                    done_set.add((note_id, model_name, note_type))

                except Exception as e:
                    print(f"\nERROR note={note_id} model={model_name}: {e}")
                    traceback.print_exc()
                    continue

        unload_current()

    print("\nAll models done. Converting to CSV...")
    rows = []
    with open(RESULTS_V2) as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except Exception:
                pass
    pd.DataFrame(rows).to_csv(RESULTS_CSV, index=False)
    print(f"Saved {len(rows)} results to {RESULTS_CSV}")


if __name__ == "__main__":
    run()
