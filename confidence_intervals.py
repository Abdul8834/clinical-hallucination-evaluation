import pandas as pd
from scipy import stats

df = pd.read_csv("results/results_full.csv")

def ci95(series):
    s = series.dropna()
    m = s.mean()
    h = stats.sem(s) * stats.t.ppf(0.975, len(s)-1)
    return f"{m:.3f} +/- {h:.3f}"

print("=== TABLE 1 with 95% CI (full input) ===")
for cond in ["loose","strict","strict_warning"]:
    sub = df[(df["condition"]==cond) & (df["input_mode"]=="full")]
    print(f"\n{cond} (n={len(sub)}):")
    for col in ["hallucination_rate","faithfulness_score","f1","precision","recall","bertscore_f"]:
        if col in df.columns:
            print(f"  {col}: {ci95(sub[col])}")

print("\n=== TABLE 2 with 95% CI (strict only) ===")
for mode in ["full","truncated"]:
    sub = df[(df["condition"]=="strict") & (df["input_mode"]==mode)]
    print(f"\n{mode} (n={len(sub)}):")
    for col in ["hallucination_rate","faithfulness_score","f1","bertscore_f"]:
        if col in df.columns:
            print(f"  {col}: {ci95(sub[col])}")