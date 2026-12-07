"""
compute_agreement.py
Computes:
  1. Inter-annotator agreement (Cohen's Kappa) between Annotator 1 and Annotator 2
  2. Automatic detector (NER-based) precision/recall/F1 vs human gold standard
  3. Saves summary to annotation/agreement_results.csv

Run after both annotators have filled in the sheet:
  python compute_agreement.py
"""

import pandas as pd
import numpy as np
from sklearn.metrics import cohen_kappa_score, classification_report
from scipy import stats
import os

IN_PATH  = "annotation/annotation_sheet.xlsx"
OUT_PATH = "annotation/agreement_results.csv"

LABEL_MAP = {
    "SUPPORTED":   0,
    "PARTIAL":     1,
    "UNSUPPORTED": 2,
}
# For binary analysis: UNSUPPORTED = hallucination
BINARY_MAP = {
    "SUPPORTED":   0,
    "PARTIAL":     1,   # treat PARTIAL as hallucination for recall analysis
    "UNSUPPORTED": 1,
}

def load_annotations():
    df = pd.read_excel(IN_PATH, sheet_name="Annotations")
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    df = df.rename(columns={
        "annotator_1": "ann1",
        "annotator_2": "ann2",
        "auto_detected": "auto",
    })
    df["ann1"] = df["ann1"].astype(str).str.strip().str.upper()
    df["ann2"] = df["ann2"].astype(str).str.strip().str.upper()
    df["auto"] = df["auto"].astype(str).str.strip().str.upper()

    # Keep only rows where BOTH annotators have valid labels
    valid = set(LABEL_MAP.keys())
    df = df[df["ann1"].isin(valid) & df["ann2"].isin(valid)].copy()
    print(f"Valid annotated rows: {len(df)}")
    return df

def compute_kappa(df):
    y1 = df["ann1"].map(LABEL_MAP).values
    y2 = df["ann2"].map(LABEL_MAP).values

    kappa = cohen_kappa_score(y1, y2)

    # Agreement by category
    agree = (df["ann1"] == df["ann2"])
    pct_agree = agree.mean()

    print("\n=== Inter-Annotator Agreement ===")
    print(f"  Total sentences:      {len(df)}")
    print(f"  % Exact agreement:    {pct_agree*100:.1f}%")
    print(f"  Cohen's Kappa:        {kappa:.3f}")
    kappa_interp = (
        "Poor"        if kappa < 0.20 else
        "Fair"        if kappa < 0.40 else
        "Moderate"    if kappa < 0.60 else
        "Substantial" if kappa < 0.80 else
        "Almost perfect"
    )
    print(f"  Interpretation:       {kappa_interp}")

    print("\n  Agreement by note type:")
    for nt in df["note_type"].dropna().unique():
        sub = df[df["note_type"] == nt]
        k = cohen_kappa_score(
            sub["ann1"].map(LABEL_MAP),
            sub["ann2"].map(LABEL_MAP)
        )
        print(f"    {nt:<15} κ = {k:.3f}  (n={len(sub)})")

    print("\n  Confusion matrix (Annotator 1 vs Annotator 2):")
    ct = pd.crosstab(df["ann1"], df["ann2"],
                     rownames=["Ann1"], colnames=["Ann2"])
    print(ct.to_string())

    return kappa, pct_agree

def gold_standard(df):
    """Create gold standard: UNSUPPORTED if either annotator says UNSUPPORTED/PARTIAL."""
    df = df.copy()
    # Conservative gold: sentence is hallucinated if EITHER annotator marks it
    df["gold_binary"] = (
        (df["ann1"].isin(["UNSUPPORTED", "PARTIAL"])) |
        (df["ann2"].isin(["UNSUPPORTED", "PARTIAL"]))
    ).astype(int)
    # Strict gold: BOTH must agree it is hallucinated
    df["gold_strict"] = (
        (df["ann1"].isin(["UNSUPPORTED", "PARTIAL"])) &
        (df["ann2"].isin(["UNSUPPORTED", "PARTIAL"]))
    ).astype(int)
    return df

def auto_vs_human(df):
    """Precision/recall/F1 of automatic NER-based detector vs human gold standard."""
    df["auto_binary"] = (df["auto"] == "YES").astype(int)

    print("\n=== Automatic Detector vs Human Annotation ===")
    for gold_col, label in [("gold_binary", "Conservative gold (either annotator)"),
                             ("gold_strict", "Strict gold (both annotators agree)")]:
        y_true = df[gold_col].values
        y_pred = df["auto_binary"].values

        tp = int(((y_pred == 1) & (y_true == 1)).sum())
        fp = int(((y_pred == 1) & (y_true == 0)).sum())
        fn = int(((y_pred == 0) & (y_true == 1)).sum())
        tn = int(((y_pred == 0) & (y_true == 0)).sum())

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0
        rec  = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1   = 2*prec*rec / (prec+rec) if (prec+rec) > 0 else 0
        acc  = (tp + tn) / len(y_true)

        print(f"\n  [{label}]")
        print(f"    Human hallucination rate: {y_true.mean()*100:.1f}%")
        print(f"    Auto hallucination rate:  {y_pred.mean()*100:.1f}%")
        print(f"    Precision: {prec:.3f}")
        print(f"    Recall:    {rec:.3f}")
        print(f"    F1:        {f1:.3f}")
        print(f"    Accuracy:  {acc:.3f}")
        print(f"    TP={tp}  FP={fp}  FN={fn}  TN={tn}")

    # By note type
    print("\n  Automatic detector performance by note type:")
    print(f"  {'Note Type':<15} {'Prec':>8} {'Rec':>8} {'F1':>8} {'N':>6}")
    print("  " + "-"*50)
    for nt in sorted(df["note_type"].dropna().unique()):
        sub = df[df["note_type"] == nt]
        y_t = sub["gold_binary"].values
        y_p = sub["auto_binary"].values
        tp_ = int(((y_p == 1) & (y_t == 1)).sum())
        fp_ = int(((y_p == 1) & (y_t == 0)).sum())
        fn_ = int(((y_p == 0) & (y_t == 1)).sum())
        p_ = tp_ / (tp_+fp_) if (tp_+fp_) > 0 else 0
        r_ = tp_ / (tp_+fn_) if (tp_+fn_) > 0 else 0
        f_ = 2*p_*r_/(p_+r_) if (p_+r_) > 0 else 0
        print(f"  {nt:<15} {p_:>8.3f} {r_:>8.3f} {f_:>8.3f} {len(sub):>6}")

def label_distribution(df):
    print("\n=== Label Distribution ===")
    print("  Annotator 1:")
    print(df["ann1"].value_counts().to_string())
    print("\n  Annotator 2:")
    print(df["ann2"].value_counts().to_string())

    # Human hallucination rate
    for ann in ["ann1", "ann2"]:
        hall_rate = df[ann].isin(["UNSUPPORTED","PARTIAL"]).mean()
        print(f"\n  {ann} hallucination rate: {hall_rate*100:.1f}%")

def disagreement_analysis(df):
    """Print sentences where annotators disagreed — useful for taxonomy."""
    disagree = df[df["ann1"] != df["ann2"]].copy()
    print(f"\n=== Disagreements ({len(disagree)} / {len(df)} sentences = "
          f"{len(disagree)/len(df)*100:.1f}%) ===")

    if len(disagree) == 0:
        return

    # Most common disagreement pairs
    pairs = disagree.groupby(["ann1","ann2"]).size().sort_values(ascending=False)
    print("\n  Disagreement pairs (Ann1 label → Ann2 label: count):")
    for (a1, a2), count in pairs.items():
        print(f"    {a1} → {a2}: {count}")

    # Save disagreement rows for review
    out = "annotation/disagreements.csv"
    disagree[["note_num","note_id","note_type","sentence_num",
              "sentence","ann1","ann2","notes"]].to_csv(out, index=False)
    print(f"\n  Disagreement rows saved to: {out}")

def save_results(df, kappa, pct_agree):
    results = []
    for nt in list(df["note_type"].dropna().unique()) + ["Overall"]:
        sub = df if nt == "Overall" else df[df["note_type"] == nt]
        if len(sub) < 2:
            continue
        k = cohen_kappa_score(
            sub["ann1"].map(LABEL_MAP),
            sub["ann2"].map(LABEL_MAP)
        )
        tp = int(((sub["auto_binary"] == 1) & (sub["gold_binary"] == 1)).sum())
        fp = int(((sub["auto_binary"] == 1) & (sub["gold_binary"] == 0)).sum())
        fn = int(((sub["auto_binary"] == 0) & (sub["gold_binary"] == 1)).sum())
        p  = tp/(tp+fp) if (tp+fp) > 0 else 0
        r  = tp/(tp+fn) if (tp+fn) > 0 else 0
        f  = 2*p*r/(p+r) if (p+r) > 0 else 0
        results.append({
            "note_type":            nt,
            "n_sentences":          len(sub),
            "kappa":                round(k, 3),
            "pct_agreement":        round((sub["ann1"]==sub["ann2"]).mean(), 3),
            "human_hall_rate_ann1": round(sub["ann1"].isin(["UNSUPPORTED","PARTIAL"]).mean(), 3),
            "human_hall_rate_ann2": round(sub["ann2"].isin(["UNSUPPORTED","PARTIAL"]).mean(), 3),
            "auto_precision":       round(p, 3),
            "auto_recall":          round(r, 3),
            "auto_f1":              round(f, 3),
        })

    pd.DataFrame(results).to_csv(OUT_PATH, index=False)
    print(f"\nResults saved to: {OUT_PATH}")

def run():
    os.makedirs("annotation", exist_ok=True)

    if not os.path.exists(IN_PATH):
        print(f"ERROR: {IN_PATH} not found.")
        print("Run generate_annotation_sheet.py first, then fill in annotations.")
        return

    df = load_annotations()
    if len(df) == 0:
        print("No valid annotations found. Make sure both annotators have filled in their columns.")
        return

    label_distribution(df)
    kappa, pct_agree = compute_kappa(df)
    df = gold_standard(df)
    auto_vs_human(df)
    disagreement_analysis(df)
    save_results(df, kappa, pct_agree)

if __name__ == "__main__":
    run()
