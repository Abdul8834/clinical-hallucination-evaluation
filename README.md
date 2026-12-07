# clinical-hallucination-evaluation

Code for our paper "Hallucination in Large Language Model Summarisation of Clinical Notes: A Multi-Model, Multi-Detector Evaluation on MIMIC-III".

We summarise MIMIC-III discharge summaries, radiology reports and physician notes with five open LLMs (LLaMA 3.1 8B, Mistral 7B, BioMistral 7B, Meditron3 8B and Med42 8B), measure hallucination with a scispaCy entity-based detector, and compare self-verification, SelfCheckGPT and cross-model verification.

## Setup

Python 3.10+ and a GPU that can run an 8B model in fp16 (we used 4x RTX A5000).

```
pip install -r requirements.txt
```

You also need the scispaCy model `en_core_sci_md` (pick the version that matches your scispaCy install, see https://allenai.github.io/scispacy/).

### Data

MIMIC-III requires credentialed access through PhysioNet (https://physionet.org/content/mimiciii/). We cannot share the notes or any outputs generated from them. Put `NOTEEVENTS.csv` in `data/` or set:

```
export MIMIC_PATH=/path/to/NOTEEVENTS.csv
```

### Models

Download the models from Hugging Face into `models/` (or set `MODEL_DIR`). Folder names should be:

- `Llama-3.1-8B-Instruct` (meta-llama/Llama-3.1-8B-Instruct)
- `Mistral-7B-Instruct-v0.1` (mistralai/Mistral-7B-Instruct-v0.1)
- `BioMistral-7B` (BioMistral/BioMistral-7B)
- `Meditron3-8B` (EPFLiGHT/Meditron3-8B)
- `Llama3-Med42-8B` (m42-health/Llama3-Med42-8B)

The NLI, retriever and BERTScore models are downloaded automatically.

## Running

Run everything from the repo root.

Phase 2 (summaries, hallucination scores, self-verification, SelfCheckGPT):

```
python run_experiment_v2.py
python run_selfcheck_v2.py
python analyze_phase2.py
```

Phase 3 (cross-model verification):

```
python run_phase3.py --tier 1 2
python analyze_phase3.py
python bootstrap_tier2.py
```

Clinician validation:

```
python generate_annotation_sheet.py
python compute_agreement.py
```

`generate_annotation_sheet.py` writes the source notes into the workbook, so keep it local.

The pilot study (LLaMA 3.1 8B only, 200 discharge summaries) uses `config.py`, `run_experiment.py`, `analysis.py`, `significance_tests.py`, `confidence_intervals.py` and `src/selfcheck_baseline.py`.

Settings such as note filters, sample sizes, temperatures and seeds are in `config_v2.py` and `config_phase3.py`.

## Citation

Khalid, A.R.; Ziaullah, K.; Lal, S.N.; Mozumder, M.A.I.; Kim, H.-C. Hallucination in Large Language Model Summarisation of Clinical Notes: A Multi-Model, Multi-Detector Evaluation on MIMIC-III. Under review, 2026.

## License

MIT for the code. MIMIC-III data is covered by the PhysioNet Credentialed Health Data License.
