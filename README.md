# Clinical Hallucination Evaluation

Code for the study **"Hallucination in Large Language Model Summarisation of Clinical Notes: A Multi-Model, Multi-Detector Evaluation on MIMIC-III"**.

The study evaluates five open 7 to 8 billion parameter LLMs (two general-purpose, three clinically adapted) summarising MIMIC-III discharge summaries, radiology reports and physician progress notes. It measures hallucination with an entity-based detector, compares three detection strategies (self-verification, SelfCheckGPT and cross-model verification), and validates the automatic detector against two clinicians.

## Repository structure

```
.
├── config_v2.py                 Models, note types, sampling and generation settings (Phase 2)
├── config_phase3.py             Cross-model verification settings (Phase 3)
├── run_experiment_v2.py         Phase 2: summarise 900 notes with 5 models, score, self-verify
├── run_selfcheck_v2.py          Phase 2: SelfCheckGPT baseline on a stratified subset
├── analyze_phase2.py            Phase 2 tables, statistics and figures
├── run_phase3.py                Phase 3: Tier 1 and Tier 2 cross-model verification
├── analyze_phase3.py            Phase 3 tables and figures
├── bootstrap_tier2.py           Bootstrap 95% confidence intervals for the Tier 2 matrix
├── generate_annotation_sheet.py Builds the clinician annotation workbook (local use only)
├── compute_agreement.py         Inter-annotator agreement and detector validation
├── src/
│   ├── data_loader_v2.py        MIMIC-III loading, filtering, de-duplication, sampling
│   ├── model_manager.py         Loads one model at a time and runs generation
│   ├── llm_interface_v2.py      Summarisation and verification prompts
│   ├── hallucination_detector.py  scispaCy entity hallucination and NLI faithfulness
│   ├── verifier.py              Parses verifier output and scores flagged claims
│   └── metrics.py               ROUGE and BERTScore
└── Phase 1 pilot (LLaMA 3.1 8B, 200 discharge summaries)
    ├── config.py, run_experiment.py, analysis.py
    ├── significance_tests.py, confidence_intervals.py
    └── src/data_loader.py, src/llm_interface.py,
        src/selfcheck_baseline.py, src/selfcheck_summary.py
```

## Requirements

- Python 3.10 or later
- A CUDA GPU with enough memory for an 8B model in half precision (the study used 4 x NVIDIA RTX A5000)

```bash
pip install -r requirements.txt
```

Install the scispaCy model `en_core_sci_md` that matches your installed scispaCy version, following the instructions on the [scispaCy page](https://allenai.github.io/scispacy/).

## Data access

MIMIC-III is a credentialed dataset. To use it you must complete the required training and sign the data use agreement on [PhysioNet](https://physionet.org/content/mimiciii/).

Place `NOTEEVENTS.csv` at `data/NOTEEVENTS.csv`, or point to it with an environment variable:

```bash
export MIMIC_PATH=/path/to/NOTEEVENTS.csv
```

**No MIMIC-III data is included in this repository.** Under the PhysioNet data use agreement, do not commit, share or upload the source notes or anything generated from them (summaries, result files, annotation workbooks), and do not send them to online LLM services. The `.gitignore` excludes these folders.

## Models

Download the five models from Hugging Face into one folder (default `models/`), using these folder names:

| Folder name | Hugging Face model |
|---|---|
| `Llama-3.1-8B-Instruct` | `meta-llama/Llama-3.1-8B-Instruct` |
| `Mistral-7B-Instruct-v0.1` | `mistralai/Mistral-7B-Instruct-v0.1` |
| `BioMistral-7B` | `BioMistral/BioMistral-7B` |
| `Meditron3-8B` | `EPFLiGHT/Meditron3-8B` |
| `Llama3-Med42-8B` | `m42-health/Llama3-Med42-8B` |

```bash
export MODEL_DIR=/path/to/models
```

The following are downloaded automatically on first use: `cross-encoder/nli-deberta-v3-base` (NLI), `all-MiniLM-L6-v2` (passage retrieval for NLI), `distilbert-base-uncased` (BERTScore) and the default SelfCheckGPT BERTScore model.

## Running the study

Run every command from the repository root. All scripts resume from their output files if interrupted.

**Phase 2: hallucination profiling and self-verification**

```bash
python run_experiment_v2.py      # -> results_v2/results_v2_full.csv
python run_selfcheck_v2.py       # -> results_v2/selfcheck_v2.csv
python analyze_phase2.py         # -> results_v2/tables/, results_v2/figures/
```

**Phase 3: cross-model verification**

```bash
python run_phase3.py --tier 1 2  # -> results_phase3/tier1_cross_verif.csv, tier2_matrix.csv
python analyze_phase3.py         # -> results_phase3/tables/, results_phase3/figures/
python bootstrap_tier2.py        # Tier 2 F1 with bootstrap 95% CIs
```

**Clinical validation**

```bash
python generate_annotation_sheet.py   # -> annotation/annotation_sheet.xlsx (contains MIMIC text, keep local)
# Two clinicians fill in the Annotator 1 and Annotator 2 columns independently
python compute_agreement.py           # -> annotation/agreement_results.csv
```

**Phase 1 pilot (optional)**

```bash
python run_experiment.py
python analysis.py
python significance_tests.py
python confidence_intervals.py
python src/selfcheck_baseline.py
python src/selfcheck_summary.py
```

## Key settings

| Setting | Value |
|---|---|
| Notes | 500 discharge (500 to 3000 words), 200 radiology (80 to 600), 200 physician (150 to 1500) |
| Sampling | Latest note per admission, random seed 42 |
| Summarisation | Strict faithfulness prompt, temperature 0.7, 512 new tokens, FP16 |
| Verification | Same audit prompt for self and cross verification, temperature 0 |
| SelfCheckGPT | BERTScore variant, 5 samples, flag threshold 0.5 |
| Tier 2 | 20 generator-verifier pairs, 50 notes per pair |
| Bootstrap | 10,000 resamples |

## Citation

If you use this code, please cite:

> Khalid, A.R.; Ziaullah, K.; Lal, S.N.; Mozumder, M.A.I.; Kim, H.-C. Hallucination in Large Language Model Summarisation of Clinical Notes: A Multi-Model, Multi-Detector Evaluation on MIMIC-III. Manuscript under review, 2026.

## License

Code is released under the MIT License. MIMIC-III data remains subject to the PhysioNet Credentialed Health Data License.
