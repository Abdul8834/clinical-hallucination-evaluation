import pandas as pd
import re
import sys
from pathlib import Path

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
for path in (CURRENT_DIR, PROJECT_ROOT):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from config import MIMIC_PATH, N_NOTES, RANDOM_SEED, MIN_WORDS, MAX_WORDS, TRUNCATE_TOKENS


def load_discharge_summaries(path=MIMIC_PATH, n=N_NOTES, seed=RANDOM_SEED):
    print(f"Loading MIMIC-III from {path} ...")
    df = pd.read_csv(path, low_memory=False)
    print(f"  Total rows: {len(df):,}")

    df = df[df["CATEGORY"] == "Discharge summary"].copy()
    print(f"  After discharge filter: {len(df):,}")

    df = df[df["ISERROR"].isna() | (df["ISERROR"] == 0)]
    print(f"  After error filter: {len(df):,}")

    df["TEXT"] = df["TEXT"].astype(str).apply(clean_note)
    df["word_count"] = df["TEXT"].apply(lambda x: len(x.split()))
    df = df[(df["word_count"] >= MIN_WORDS) & (df["word_count"] <= MAX_WORDS)]
    print(f"  After length filter ({MIN_WORDS}-{MAX_WORDS} words): {len(df):,}")

    df = df.sort_values("CHARTDATE").groupby("HADM_ID").last().reset_index()
    print(f"  After dedup (one per admission): {len(df):,}")

    df = df.sample(n=min(n, len(df)), random_state=seed).reset_index(drop=True)
    print(f"  Final sample: {len(df):,} notes")
    print(f"  Avg word count: {df['word_count'].mean():.0f}")

    return df[["HADM_ID", "TEXT", "word_count"]].rename(columns={"HADM_ID": "note_id"})


def clean_note(text):
    text = re.sub(r"\r\n", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def truncate_note(text, max_tokens=TRUNCATE_TOKENS):
    words = text.split()
    if len(words) <= max_tokens:
        return text
    return " ".join(words[:max_tokens]) + " [TRUNCATED]"


def get_note_sections(text):
    section_names = [
        "Chief Complaint",
        "History of Present Illness",
        "Past Medical History",
        "Medications",
        "Physical Exam",
        "Assessment",
        "Plan",
        "Discharge Diagnosis",
        "Discharge Medications",
    ]
    header_pattern = r"(" + "|".join(re.escape(name) for name in section_names) + r")\s*:"
    parts = re.split(header_pattern, text, flags=re.IGNORECASE)

    sections = {}
    for i in range(1, len(parts), 2):
        header = parts[i].strip()
        content = parts[i + 1].strip() if i + 1 < len(parts) else ""
        sections[header] = content

    return sections


if __name__ == "__main__":
    df = load_discharge_summaries()
    print("\nSample note (first 400 chars):")
    print(df["TEXT"].iloc[0][:400])
    print("\nSections found:")
    sections = get_note_sections(df["TEXT"].iloc[0])
    for k in sections:
        print(f"  [{k}]: {sections[k][:80]}...")
