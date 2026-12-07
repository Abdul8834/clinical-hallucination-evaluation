import pandas as pd
import re
from config_v2 import MIMIC_PATH, NOTE_CONFIGS, RANDOM_SEED, TRUNCATE_TOKENS


def load_notes(note_type="discharge", path=MIMIC_PATH, seed=RANDOM_SEED):
    cfg = NOTE_CONFIGS[note_type]
    print(f"Loading {note_type} notes from MIMIC-III...")
    df = pd.read_csv(path, low_memory=False)
    df["CATEGORY"] = df["CATEGORY"].astype(str).str.strip()  # fix: strip whitespace from MIMIC-III category names
    df = df[df["CATEGORY"] == cfg["category"]].copy()
    df = df[df["ISERROR"].isna() | (df["ISERROR"] == 0)]
    df["TEXT"] = df["TEXT"].astype(str).apply(clean_note)
    df["word_count"] = df["TEXT"].apply(lambda x: len(x.split()))
    df = df[(df["word_count"] >= cfg["min_words"]) &
            (df["word_count"] <= cfg["max_words"])]
    df = df.sort_values("CHARTDATE").groupby("HADM_ID").last().reset_index()
    n = min(cfg["n_sample"], len(df))
    df = df.sample(n=n, random_state=seed).reset_index(drop=True)
    df = df[["HADM_ID","TEXT","word_count"]].rename(columns={"HADM_ID":"note_id"})
    df["note_type"] = note_type
    print(f"  {len(df)} {note_type} notes loaded. Avg {df['word_count'].mean():.0f} words.")
    return df


def load_all_notes(path=MIMIC_PATH, seed=RANDOM_SEED):
    parts = [load_notes(nt, path, seed) for nt in NOTE_CONFIGS]
    df = pd.concat(parts, ignore_index=True)
    print(f"Total: {len(df)} notes across {len(NOTE_CONFIGS)} types.")
    return df


def clean_note(text):
    text = re.sub(r"\r\n", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def truncate_note(text, max_tokens=TRUNCATE_TOKENS):
    words = text.split()
    return text if len(words) <= max_tokens else " ".join(words[:max_tokens]) + " [TRUNCATED]"


if __name__ == "__main__":
    df = load_all_notes()
    print(df.groupby("note_type")[["word_count"]].describe().round(0))