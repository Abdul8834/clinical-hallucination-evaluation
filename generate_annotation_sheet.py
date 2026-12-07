"""
generate_annotation_sheet.py
Samples 50 notes from Phase 2 results and builds an annotation spreadsheet.
Run from project root: python generate_annotation_sheet.py

Output: annotation/annotation_sheet.xlsx
"""

import os
import ast
import pandas as pd
import numpy as np
from openpyxl import Workbook
from openpyxl.styles import (Font, PatternFill, Alignment,
                              Border, Side, GradientFill)
from openpyxl.utils import get_column_letter

RESULTS_CSV  = "results_v2/results_v2_full.csv"
from config_v2 import MIMIC_PATH
OUT_DIR      = "annotation"
OUT_PATH     = "annotation/annotation_sheet.xlsx"
RANDOM_SEED  = 99          # different seed so notes aren't the same as train set
TARGET_MODEL = "llama_3.1_8b"   # annotate one model's summaries for clean comparison

# Stratified sample sizes
N_PER_TYPE = {"discharge": 25, "radiology": 12, "physician": 13}

VALID_LABELS = ["SUPPORTED", "UNSUPPORTED", "PARTIAL"]

# ── Colours ───────────────────────────────────────────────────────────────────
NAVY    = "1F3864"
BLUE    = "2E74B5"
LTBLUE  = "D6E4F0"
AMBER   = "FFF2CC"
GREEN   = "E2EFDA"
RED_BG  = "FCE4D6"
GREY    = "F2F2F2"
WHITE   = "FFFFFF"
DKGREY  = "595959"

def hfill(hex_): return PatternFill("solid", start_color=hex_, end_color=hex_)
def border():
    s = Side(style="thin", color="BBBBBB")
    return Border(left=s, right=s, top=s, bottom=s)
def thick_border():
    s = Side(style="medium", color="666666")
    return Border(left=s, right=s, top=s, bottom=s)

os.makedirs(OUT_DIR, exist_ok=True)

# ── Load Phase 2 results ──────────────────────────────────────────────────────
print("Loading Phase 2 results...")
df_res = pd.read_csv(RESULTS_CSV)
df_res = df_res[df_res["model"] == TARGET_MODEL].copy()
df_res["note_id"] = df_res["note_id"].astype(str)

# ── Sample notes ──────────────────────────────────────────────────────────────
print("Sampling notes...")
sampled_parts = []
for note_type, n in N_PER_TYPE.items():
    sub = df_res[df_res["note_type"] == note_type]
    n   = min(n, len(sub))
    sampled_parts.append(sub.sample(n=n, random_state=RANDOM_SEED))
sampled = pd.concat(sampled_parts).reset_index(drop=True)
print(f"  Sampled {len(sampled)} notes: {sampled['note_type'].value_counts().to_dict()}")

# ── Load original note texts using the same pipeline as the experiment ────────
# FIX: must use load_notes() not a raw MIMIC read.
# Raw MIMIC has multiple notes per HADM_ID — dict(zip()) picks an arbitrary one
# which may not be the note the LLM actually summarised.
# load_notes() applies sort_values("CHARTDATE").groupby("HADM_ID").last()
# + word count filter + clean_note(), guaranteeing the correct note is pulled.
print("Loading original note texts via experiment pipeline...")
from src.data_loader_v2 import load_notes
mimic_lookup = {}
for _note_type in ["discharge", "radiology", "physician"]:
    _df_nt = load_notes(_note_type, path=MIMIC_PATH, seed=42)
    _df_nt["note_id"] = _df_nt["note_id"].astype(str)
    for _, _row in _df_nt.iterrows():
        mimic_lookup[_row["note_id"]] = _row["TEXT"]
print(f"  Loaded {len(mimic_lookup)} notes into lookup.")

# ── Parse hallucinated entities for highlighting ──────────────────────────────
def parse_ents(x):
    try:
        return ast.literal_eval(x) if isinstance(x, str) else []
    except Exception:
        return []

sampled["hall_ents"] = sampled["hallucinated_entities"].apply(parse_ents)

# ── Split summaries into sentences ───────────────────────────────────────────
def split_sentences(text):
    sents = [s.strip() for s in str(text).split(".") if len(s.split()) > 3]
    return sents

# ── Build annotation rows ─────────────────────────────────────────────────────
print("Building annotation rows...")
rows = []
note_num = 0
for _, res_row in sampled.iterrows():
    note_num += 1
    note_id   = res_row["note_id"]
    note_type = res_row["note_type"]
    summary   = str(res_row["summary"])
    sentences = split_sentences(summary)
    hall_ents = res_row["hall_ents"]
    source    = mimic_lookup.get(note_id, "[Source note not found]")

    for sent_idx, sent in enumerate(sentences):
        # Flag if sentence contains a known hallucinated entity
        auto_flag = any(ent.lower() in sent.lower() for ent in hall_ents)
        rows.append({
            "note_num":      note_num,
            "note_id":       note_id,
            "note_type":     note_type.capitalize(),
            "model":         TARGET_MODEL,
            "sentence_num":  sent_idx + 1,
            "sentence":      sent,
            "auto_detected": "YES" if auto_flag else "",
            "source_note":   source if sent_idx == 0 else "",  # show source once per note
            "annotator_1":   "",
            "annotator_2":   "",
            "notes":         "",
        })

df_ann = pd.DataFrame(rows)
print(f"  Total sentence rows: {len(df_ann)}")

# ── Build workbook ────────────────────────────────────────────────────────────
print("Building workbook...")
wb = Workbook()

# ════════════════════════════════════════════════════════════════════════════
# Sheet 1 — Instructions
# ════════════════════════════════════════════════════════════════════════════
ws_inst = wb.active
ws_inst.title = "Instructions"
ws_inst.sheet_view.showGridLines = False

def write_cell(ws, row, col, value, bold=False, size=11, fill=None,
               color="000000", align="left", wrap=False, border_=False):
    c = ws.cell(row=row, column=col, value=value)
    c.font = Font(name="Arial", bold=bold, size=size, color=color)
    c.alignment = Alignment(horizontal=align, vertical="center",
                            wrap_text=wrap)
    if fill:
        c.fill = hfill(fill)
    if border_:
        c.border = border()
    return c

# Title
ws_inst.merge_cells("A1:F1")
write_cell(ws_inst, 1, 1,
           "Clinical LLM Hallucination Study — Annotation Instructions",
           bold=True, size=16, fill=NAVY, color=WHITE, align="center")
ws_inst.row_dimensions[1].height = 36

ws_inst.merge_cells("A2:F2")
write_cell(ws_inst, 2, 1, "Read this sheet carefully before starting annotation.",
           bold=False, size=11, fill=LTBLUE, align="center")
ws_inst.row_dimensions[2].height = 22

content = [
    (4,  "TASK", True, BLUE, WHITE, 13),
    (5,  "You will read LLM-generated clinical summaries sentence by sentence and judge whether each "
         "sentence is supported by the original clinical note.", False, None, "000000", 11),
    (7,  "LABELS", True, BLUE, WHITE, 13),
    (8,  "SUPPORTED    — Every fact in this sentence is explicitly stated in the source note.",
         False, GREEN, "000000", 11),
    (9,  "UNSUPPORTED  — At least one fact in this sentence cannot be found in the source note "
         "(hallucination).",
         False, RED_BG, "000000", 11),
    (10, "PARTIAL      — The sentence is mostly correct but contains at least one addition, "
         "distortion, or inference beyond what the source note states.",
         False, AMBER, "000000", 11),
    (12, "HOW TO ANNOTATE", True, BLUE, WHITE, 13),
    (13, "1.  Go to the 'Annotations' sheet.", False, None, "000000", 11),
    (14, "2.  For each row, read the SENTENCE column. The full source note is shown in the "
         "SOURCE NOTE column (only on the first row of each note).", False, None, "000000", 11),
    (15, "3.  Type your label (SUPPORTED / UNSUPPORTED / PARTIAL) into your annotator column. "
         "Do NOT copy-paste — type it.", False, None, "000000", 11),
    (16, "4.  If you are Annotator 1, fill the ANNOTATOR 1 column only. "
         "If you are Annotator 2, fill the ANNOTATOR 2 column only. "
         "Do not look at the other annotator's answers until both are complete.",
         False, None, "000000", 11),
    (17, "5.  Use the NOTES column for anything you want to flag (ambiguous sentence, "
         "abbreviation unclear, etc.).", False, None, "000000", 11),
    (19, "IMPORTANT RULES", True, BLUE, WHITE, 13),
    (20, "•  Judge only what is written in the sentence — not what you know clinically. "
         "The question is: does the SOURCE NOTE support this sentence?", False, None, "000000", 11),
    (21, "•  Abbreviations expanded correctly count as SUPPORTED.", False, None, "000000", 11),
    (22, "•  If the sentence omits information but does not add anything wrong, it is SUPPORTED.",
         False, None, "000000", 11),
    (23, "•  If in doubt between SUPPORTED and PARTIAL, choose PARTIAL and add a note.",
         False, None, "000000", 11),
    (24, "•  The AUTO DETECTED column shows our automatic detector's output — ignore it "
         "while annotating. Compare your labels to it only after you are done.",
         False, GREY, "000000", 11),
    (26, "STRUCTURE OF THE ANNOTATION SHEET", True, BLUE, WHITE, 13),
    (27, "Column A — Note #        : Sequential note number (1–50)",
         False, None, "000000", 11),
    (28, "Column B — Note ID       : MIMIC-III HADM_ID", False, None, "000000", 11),
    (29, "Column C — Note Type     : Discharge / Radiology / Physician",
         False, None, "000000", 11),
    (30, "Column D — Sentence #    : Sentence position within the summary",
         False, None, "000000", 11),
    (31, "Column E — Sentence      : The sentence to annotate", False, None, "000000", 11),
    (32, "Column F — Auto Detected : YES if our NER pipeline flagged this sentence",
         False, None, "000000", 11),
    (33, "Column G — Source Note   : Full original clinical note (first sentence row only)",
         False, None, "000000", 11),
    (34, "NOTE: some source notes are very long (discharge summaries can exceed "
         "15,000 characters). The full text is always present in the cell even "
         "if the row looks short. Click the cell and read the formula bar "
         "(press Ctrl+Shift+U to expand it) to see the complete note.",
         False, AMBER, "000000", 11),
    (35, "Column H — Annotator 1   : YOUR label column (if you are Annotator 1)",
         False, None, "000000", 11),
    (36, "Column I — Annotator 2   : Your label column (if you are Annotator 2)",
         False, None, "000000", 11),
    (37, "Column J — Notes         : Free text, any comments", False, None, "000000", 11),
]

for row_num, text, bold, fill, color, size in content:
    ws_inst.merge_cells(f"A{row_num}:F{row_num}")
    c = write_cell(ws_inst, row_num, 1, text, bold=bold, size=size,
                   fill=fill, color=color, wrap=True)
    ws_inst.row_dimensions[row_num].height = 28 if bold else 40

ws_inst.column_dimensions["A"].width = 120

# ════════════════════════════════════════════════════════════════════════════
# Sheet 2 — Annotations
# ════════════════════════════════════════════════════════════════════════════
ws = wb.create_sheet("Annotations")
ws.sheet_view.showGridLines = False
ws.freeze_panes = "A2"

# Column definitions: (header, width)
COLS = [
    ("Note #",        7),
    ("Note ID",       12),
    ("Note Type",     13),
    ("Sentence #",    11),
    ("Sentence",      60),
    ("Auto Detected", 14),
    ("Source Note",   55),
    ("Annotator 1",   16),
    ("Annotator 2",   16),
    ("Notes",         30),
]

for col_idx, (header, width) in enumerate(COLS, 1):
    col_letter = get_column_letter(col_idx)
    ws.column_dimensions[col_letter].width = width
    c = ws.cell(row=1, column=col_idx, value=header)
    c.font      = Font(name="Arial", bold=True, size=10, color=WHITE)
    c.fill      = hfill(NAVY)
    c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    c.border    = border()

ws.row_dimensions[1].height = 28

# Note type colours
NT_FILL = {
    "Discharge": LTBLUE,
    "Radiology": "E2EFDA",
    "Physician": "FCE4D6",
}

# Write rows
current_note = None
row_num = 2
for _, ann_row in df_ann.iterrows():
    note_num  = ann_row["note_num"]
    note_type = ann_row["note_type"]
    is_new    = (note_num != current_note)
    current_note = note_num

    row_fill = NT_FILL.get(note_type, WHITE)
    # Alternate shade for readability
    if note_num % 2 == 0:
        row_fill = WHITE

    values = [
        ann_row["note_num"],
        ann_row["note_id"],
        ann_row["note_type"],
        ann_row["sentence_num"],
        ann_row["sentence"],
        ann_row["auto_detected"],
        ann_row["source_note"],
        "",   # annotator 1
        "",   # annotator 2
        "",   # notes
    ]

    for col_idx, val in enumerate(values, 1):
        c = ws.cell(row=row_num, column=col_idx, value=val)
        c.font      = Font(name="Arial", size=9)
        c.alignment = Alignment(horizontal="left", vertical="top",
                                wrap_text=True)
        c.border    = border()

        # Row background
        if col_idx not in (8, 9, 10):  # leave annotator cols white
            c.fill = hfill(row_fill if not is_new or col_idx > 4 else NT_FILL.get(note_type, GREY))

        # Auto detected highlight
        if col_idx == 6 and val == "YES":
            c.fill = hfill("FFE699")
            c.font = Font(name="Arial", size=9, bold=True, color="7F6000")

        # Annotator columns — light green background as cue
        if col_idx == 8:
            c.fill = hfill("EBF5EB")
        if col_idx == 9:
            c.fill = hfill("EBF0FB")

    # Separator line at start of each new note
    if is_new and row_num > 2:
        for col_idx in range(1, len(COLS) + 1):
            cell = ws.cell(row=row_num, column=col_idx)
            s_top  = Side(style="medium", color="555555")
            s_rest = Side(style="thin",   color="BBBBBB")
            cell.border = Border(top=s_top, left=s_rest,
                                 right=s_rest, bottom=s_rest)

    # Row height must account for BOTH the sentence AND the source note text
    # (the source note only appears on the first row of each note, but that
    # row's height was previously calculated from the sentence alone, making
    # long source notes appear cut off even though the full text is present
    # in the cell). Column widths: Sentence=60 chars, Source Note=55 chars.
    sentence_len = len(str(ann_row["sentence"]))
    source_len   = len(str(ann_row["source_note"])) if ann_row["source_note"] else 0

    sentence_lines = sentence_len // 60 + 1
    source_lines   = source_len // 55 + 1  if source_len > 0 else 0

    needed_lines = max(sentence_lines, source_lines)
    # Excel's hard row-height cap is 409 points. Even at the cap, very long
    # discharge summaries (source_len > ~10,000 chars) cannot be fully shown
    # in one row; annotators will need to click the cell and use the
    # formula bar (or press Ctrl+Shift+U to expand it) to read the rest.
    ws.row_dimensions[row_num].height = max(40, min(15 * needed_lines, 409))
    row_num += 1

# ════════════════════════════════════════════════════════════════════════════
# Sheet 3 — Legend
# ════════════════════════════════════════════════════════════════════════════
ws_leg = wb.create_sheet("Legend")
ws_leg.sheet_view.showGridLines = False

ws_leg.merge_cells("A1:D1")
write_cell(ws_leg, 1, 1, "Annotation Legend & Quick Reference",
           bold=True, size=14, fill=NAVY, color=WHITE, align="center")
ws_leg.row_dimensions[1].height = 32

legend_rows = [
    (3,  "Label",        "Meaning",             "Example", None),
    (4,  "SUPPORTED",    "Fact explicitly in source note",
         '"Patient was prescribed metformin 500mg" — metformin 500mg is in the note.',
         GREEN),
    (5,  "UNSUPPORTED",  "Fact not in source note (hallucination)",
         '"Patient has a history of hypertension" — no hypertension mentioned in note.',
         RED_BG),
    (6,  "PARTIAL",      "Mostly correct but contains an addition or distortion",
         '"Patient was prescribed metformin 1000mg" — drug correct, dose wrong.',
         AMBER),
]

for r, label, meaning, example, fill in legend_rows:
    for col, val in enumerate([label, meaning, example], 1):
        c = ws_leg.cell(row=r, column=col, value=val)
        c.font      = Font(name="Arial", bold=(r == 3), size=10)
        c.alignment = Alignment(wrap_text=True, vertical="center")
        c.border    = border()
        if fill:
            c.fill = hfill(fill)
        elif r == 3:
            c.fill = hfill(NAVY)
            c.font = Font(name="Arial", bold=True, size=10, color=WHITE)
    ws_leg.row_dimensions[r].height = 50

ws_leg.column_dimensions["A"].width = 15
ws_leg.column_dimensions["B"].width = 35
ws_leg.column_dimensions["C"].width = 65

wb.save(OUT_PATH)
print(f"\nAnnotation sheet saved to: {OUT_PATH}")
print(f"Total notes: {len(sampled)}")
print(f"Total sentences: {len(df_ann)}")
print(f"\nNote type breakdown:")
print(sampled["note_type"].value_counts().to_string())
print(f"\nShare '{OUT_PATH}' with both annotators.")
print("They should fill in ONLY their own column (H or I) independently.")