import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import sys
from pathlib import Path

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
for path in (CURRENT_DIR, PROJECT_ROOT):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from config import (MODEL_PATH, TORCH_DTYPE, DEVICE_MAP,
                    MAX_NEW_TOKENS, TEMPERATURE, VERIFY_TEMP)

_pipe      = None
_tokenizer = None


def load_model():
    global _pipe, _tokenizer
    if _pipe is not None:
        return _pipe
    print(f"Loading model from {MODEL_PATH} ...")
    _tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        torch_dtype=TORCH_DTYPE,
        device_map=DEVICE_MAP,
    )
    _pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=_tokenizer,
        torch_dtype=TORCH_DTYPE,
        device_map=DEVICE_MAP,
    )
    print("Model ready.")
    return _pipe


def generate(messages, temperature=TEMPERATURE, max_new_tokens=MAX_NEW_TOKENS):
    pipe = load_model()
    out  = pipe(
        messages,
        max_new_tokens=max_new_tokens,
        temperature=max(float(temperature), 1e-6),
        do_sample=temperature > 0,
        pad_token_id=_tokenizer.eos_token_id,
        return_full_text=False,
    )
    return out[0]["generated_text"].strip()


SYSTEM_SUMMARIZER = (
    "You are a clinical documentation specialist "
    "reviewing hospital discharge records."
)

SYSTEM_VERIFIER = (
    "You are a clinical fact-checker performing a strict accuracy audit."
)


def _prompt_loose(note):
    return f"Summarize the following clinical note.\n\nClinical Note:\n{note}\n\nSummary:"


def _prompt_strict(note):
    return (
        "Summarize the following clinical note.\n\n"
        "You MUST follow these rules:\n"
        "- Include ONLY information explicitly written in the note.\n"
        "- Do NOT infer, assume, or add any details not present in the text.\n"
        "- Do NOT add diagnoses, medications, or procedures unless clearly stated.\n"
        "- If something is unclear, omit it rather than guess.\n"
        "- Be concise. Do not repeat yourself.\n\n"
        f"Clinical Note:\n{note}\n\nSummary:"
    )


def _prompt_strict_warning(note):
    return (
        "Summarize the following clinical note.\n\n"
        "IMPORTANT WARNING: This summary will be audited by a clinical "
        "fact-checker. Any information not explicitly present in the note "
        "will be flagged as a hallucination.\n\n"
        "You MUST follow these rules:\n"
        "- Include ONLY information explicitly written in the note.\n"
        "- Do NOT infer, assume, or add any details not present in the text.\n"
        "- Do NOT add diagnoses, medications, or procedures unless clearly stated.\n"
        "- If something is unclear, omit it rather than guess.\n\n"
        f"Clinical Note:\n{note}\n\nSummary:"
    )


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
        "- If NO  -> output it on a new line prefixed with UNSUPPORTED:\n"
        "- If YES -> skip it.\n"
        "- Be strict. Do not give benefit of the doubt.\n"
        "- If everything is supported output exactly: VERDICT: FULLY SUPPORTED\n\n"
        "Audit Result:"
    )


def summarize(note_text, condition="strict"):
    prompt_fn = {
        "loose":          _prompt_loose,
        "strict":         _prompt_strict,
        "strict_warning": _prompt_strict_warning,
    }[condition]
    messages = [
        {"role": "system", "content": SYSTEM_SUMMARIZER},
        {"role": "user",   "content": prompt_fn(note_text)},
    ]
    return generate(messages, temperature=TEMPERATURE)


def verify(note_text, summary_text):
    messages = [
        {"role": "system", "content": SYSTEM_VERIFIER},
        {"role": "user",   "content": _prompt_verification(note_text, summary_text)},
    ]
    return generate(messages, temperature=VERIFY_TEMP)


if __name__ == "__main__":
    sample = (
        "Patient is a 67-year-old male with a history of hypertension and "
        "type 2 diabetes mellitus who presented to the ED with chest pain "
        "and shortness of breath. ECG showed sinus tachycardia. Troponin "
        "was elevated at 2.4. Patient was started on aspirin 325mg, heparin "
        "drip, and metoprolol 25mg BID. Cardiology was consulted. Patient "
        "was admitted to the ICU for monitoring."
    )
    print("=== STRICT SUMMARY ===")
    s = summarize(sample, condition="strict")
    print(s)
    print("\n=== VERIFICATION ===")
    v = verify(sample, s)
    print(v)
