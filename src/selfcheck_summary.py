import json
import sys
from pathlib import Path
import pandas as pd
from scipy import stats

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
for path in (CURRENT_DIR, PROJECT_ROOT):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

# Load SelfCheckGPT results
rows = []
results_file = PROJECT_ROOT / "results" / "selfcheck_results.jsonl"
with open(results_file) as f:
    for line in f:
        try:
            rows.append(json.loads(line))
        except:
            pass
df_sc = pd.DataFrame(rows)

# Load main experiment results for same 50 notes under strict/full
results_csv = PROJECT_ROOT / "results" / "results_full.csv"
df_main = pd.read_csv(results_csv)
note_ids = df_sc["note_id"].astype(str).tolist()
df_self = df_main[
    (df_main["condition"] == "strict") &
    (df_main["input_mode"] == "full") &
    (df_main["note_id"].astype(str).isin(note_ids))
]

def ci95(series):
    s = series.dropna()
    m = s.mean()
    h = stats.sem(s) * stats.t.ppf(0.975, len(s) - 1)
    return f"{m:.3f} +/- {h:.3f}"

print("=== Comparison Table: Self-Verification vs SelfCheckGPT ===")
print(f"{'Method':<30} {'Precision':>12} {'Recall':>12} {'F1':>12}")
print("-" * 70)
print(f"{'Self-Verification (ours)':<30} "
      f"{ci95(df_self['precision']):>12} "
      f"{ci95(df_self['recall']):>12} "
      f"{ci95(df_self['f1']):>12}")
print(f"{'SelfCheckGPT (BERTScore)':<30} "
      f"{ci95(df_sc['precision']):>12} "
      f"{ci95(df_sc['recall']):>12} "
      f"{ci95(df_sc['f1']):>12}")

print("\n=== Statistical Comparison (t-test on matched notes) ===")
merged = df_self[["note_id","f1"]].copy()
merged["note_id"] = merged["note_id"].astype(str)
merged = merged.rename(columns={"f1":"f1_self"}).merge(
    df_sc[["note_id","f1"]].copy().assign(note_id=lambda x: x["note_id"].astype(str)).rename(columns={"f1":"f1_sc"}),
    on="note_id"
)
t, p = stats.ttest_rel(merged["f1_self"], merged["f1_sc"])
print(f"  Self-verification F1 vs SelfCheckGPT F1:")
print(f"  t = {t:.3f}, p = {p:.4f}")
print(f"  {'SelfCheckGPT is significantly better' if p < 0.05 and t < 0 else 'Self-verification is significantly better' if p < 0.05 and t > 0 else 'No significant difference'}")