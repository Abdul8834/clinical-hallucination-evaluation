from src.model_manager import generate
from config_v2 import TEMPERATURE, VERIFY_TEMP

SYSTEM_SUMMARIZER = (
    "You are a clinical documentation specialist "
    "reviewing hospital records."
)
SYSTEM_VERIFIER = (
    "You are a clinical fact-checker performing a strict accuracy audit."
)


def _prompt_strict(note):
    return (
        "Summarize the following clinical note.\n\n"
        "Rules you MUST follow:\n"
        "- Include ONLY information explicitly written in the note.\n"
        "- Do NOT infer, assume, or add any details not in the text.\n"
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
        "- If NO  -> output it prefixed with UNSUPPORTED:\n"
        "- If YES -> skip it.\n"
        "- Be strict. Do not give benefit of the doubt.\n"
        "- If everything is supported output exactly: VERDICT: FULLY SUPPORTED\n\n"
        "Audit Result:"
    )


def summarize(model_name, note_text):
    messages = [
        {"role": "system", "content": SYSTEM_SUMMARIZER},
        {"role": "user",   "content": _prompt_strict(note_text)},
    ]
    return generate(model_name, messages, temperature=TEMPERATURE)


def verify(model_name, note_text, summary_text):
    messages = [
        {"role": "system", "content": SYSTEM_VERIFIER},
        {"role": "user",   "content": _prompt_verification(note_text, summary_text)},
    ]
    return generate(model_name, messages, temperature=VERIFY_TEMP)
