# Run this now — takes 2 minutes
import pandas as pd
from scipy import stats

df = pd.read_csv("results/results_full.csv")
full = df[df["input_mode"] == "full"]

loose  = full[full["condition"]=="loose"]["hallucination_rate"].dropna()
strict = full[full["condition"]=="strict"]["hallucination_rate"].dropna()
warn   = full[full["condition"]=="strict_warning"]["hallucination_rate"].dropna()

print("=== Hallucination Rate: Loose vs Strict ===")
t, p = stats.ttest_ind(loose, strict)
print(f"  t={t:.3f}, p={p:.4f}, {'significant' if p<0.05 else 'not significant'}")

print("=== Hallucination Rate: Strict vs Strict+Warning ===")
t, p = stats.ttest_ind(strict, warn)
print(f"  t={t:.3f}, p={p:.4f}, {'significant' if p<0.05 else 'not significant'}")

print("=== Self-Det F1: Strict vs Strict+Warning ===")
f1_s = full[full["condition"]=="strict"]["f1"].dropna()
f1_w = full[full["condition"]=="strict_warning"]["f1"].dropna()
t, p = stats.ttest_ind(f1_s, f1_w)
print(f"  t={t:.3f}, p={p:.4f}, {'significant' if p<0.05 else 'not significant'}")

print("=== Faithfulness: Strict vs Strict+Warning ===")
fs_s = full[full["condition"]=="strict"]["faithfulness_score"].dropna()
fs_w = full[full["condition"]=="strict_warning"]["faithfulness_score"].dropna()
t, p = stats.ttest_ind(fs_s, fs_w)
print(f"  t={t:.3f}, p={p:.4f}, {'significant' if p<0.05 else 'not significant'}")

print("=== Hallucination: Full vs Truncated (strict) ===")
f_full = df[(df["condition"]=="strict")&(df["input_mode"]=="full")]["hallucination_rate"].dropna()
f_trunc= df[(df["condition"]=="strict")&(df["input_mode"]=="truncated")]["hallucination_rate"].dropna()
t, p = stats.ttest_ind(f_full, f_trunc)
print(f"  t={t:.3f}, p={p:.4f}, {'significant' if p<0.05 else 'not significant'}")