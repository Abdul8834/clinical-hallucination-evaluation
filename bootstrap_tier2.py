#!/usr/bin/env python3
"""
Bootstrap 95% confidence intervals for the Tier 2 generator-verifier F1 matrix.

Run from the project root:
    python bootstrap_tier2.py

Outputs:
  1. A readable matrix of  F1 [lo, hi]  per generator-verifier cell
  2. A LaTeX table of the matrix with confidence intervals
  3. A check on whether the headline asymmetry (BioMistral/Med42 vs reverse)
     has non-overlapping intervals
"""

import sys
import numpy as np
import pandas as pd

CSV = "results_phase3/tier2_matrix.csv"
N_BOOT = 10000
SEED = 42

MODELS = ["llama_3.1_8b", "mistral_7b", "biomistral_7b", "meditron3_8b", "med42_8b"]
PRETTY = {
    "llama_3.1_8b": "LLaMA 3.1 8B",
    "mistral_7b": "Mistral 7B",
    "biomistral_7b": "BioMistral 7B",
    "meditron3_8b": "Meditron3 8B",
    "med42_8b": "Med42 8B",
}

df = pd.read_csv(CSV)
print("Columns found:", list(df.columns))
print("Rows:", len(df))
print()

def pick(cands, required=True):
    for c in cands:
        for col in df.columns:
            if col.lower().strip() == c:
                return col
    for c in cands:
        for col in df.columns:
            if c in col.lower():
                return col
    if required:
        sys.exit(f"ERROR: could not find a column matching {cands}. "
                 f"Edit the pick() calls at the top of this script to match your schema.")
    return None

gen_col = pick(["generator", "gen", "generator_model", "model"])
ver_col = pick(["verifier", "ver", "verifier_model"])
f1_col  = pick(["f1", "detect_f1", "verif_f1", "detection_f1"])

print(f"Using: generator='{gen_col}'  verifier='{ver_col}'  f1='{f1_col}'")
print()

df[f1_col] = pd.to_numeric(df[f1_col], errors="coerce").clip(0, 1)
df = df.dropna(subset=[f1_col])

rng = np.random.default_rng(SEED)

def boot_ci(vals, n_boot=N_BOOT):
    vals = np.asarray(vals, dtype=float)
    n = len(vals)
    if n == 0:
        return np.nan, np.nan, np.nan, 0
    means = rng.choice(vals, size=(n_boot, n), replace=True).mean(axis=1)
    return vals.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5), n

results = {}
print(f"{'Generator':<16}{'Verifier':<16}{'n':>4}  {'F1':>6}  95% CI")
print("-" * 60)
for g in MODELS:
    for v in MODELS:
        cell = df[(df[gen_col] == g) & (df[ver_col] == v)][f1_col]
        m, lo, hi, n = boot_ci(cell.values)
        results[(g, v)] = (m, lo, hi, n)
        if n:
            print(f"{PRETTY[g]:<16}{PRETTY[v]:<16}{n:>4}  {m:6.3f}  [{lo:.3f}, {hi:.3f}]")
        else:
            print(f"{PRETTY[g]:<16}{PRETTY[v]:<16}{0:>4}     ---  (no rows)")

# ---- LaTeX table -----------------------------------------------------------
print("\n\n%%%%% LaTeX table %%%%%\n")
print(r"\begin{table}[t]")
print(r"\caption{Tier~2 generator--verifier F1 with bootstrap 95\% confidence intervals "
      r"(10{,}000 resamples over notes). Diagonal cells are self-verification.}")
print(r"\label{tab:tier2ci}")
print(r"\centering\footnotesize")
print(r"\begin{tabular}{l" + "c" * len(MODELS) + "}")
print(r"\toprule")
print("Generator & " + " & ".join(PRETTY[v] for v in MODELS) + r" \\")
print(r"\midrule")
for g in MODELS:
    cells = []
    for v in MODELS:
        m, lo, hi, n = results[(g, v)]
        if n == 0 or np.isnan(m):
            cells.append("---")
        else:
            star = "*" if g == v else ""
            cells.append(f"{m:.3f}{star} \\tiny[{lo:.2f},{hi:.2f}]")
    print(f"{PRETTY[g]} & " + " & ".join(cells) + r" \\")
print(r"\bottomrule")
print(r"\end{tabular}")
print(r"\end{table}")

# ---- headline asymmetry check ---------------------------------------------
print("\n\n=== Headline asymmetry check ===")
a = results.get(("biomistral_7b", "med42_8b"))
b = results.get(("med42_8b", "biomistral_7b"))
if a and b and a[3] and b[3]:
    print(f"BioMistral generated, Med42 verified : {a[0]:.3f}  [{a[1]:.3f}, {a[2]:.3f}]  n={a[3]}")
    print(f"Med42 generated, BioMistral verified : {b[0]:.3f}  [{b[1]:.3f}, {b[2]:.3f}]  n={b[3]}")
    if a[1] > b[2]:
        print("=> Intervals DO NOT overlap. The asymmetry claim holds; report as robust.")
    else:
        print("=> Intervals OVERLAP. Soften the asymmetry claim in the paper: describe the")
        print("   direction as suggestive rather than established, and say so explicitly.")

# ---- column means (best cross-verifier claim) ------------------------------
print("\n=== Cross-verifier column means (diagonal excluded) ===")
for v in MODELS:
    vals = df[(df[ver_col] == v) & (df[gen_col] != v)][f1_col].values
    m, lo, hi, n = boot_ci(vals)
    if n:
        print(f"{PRETTY[v]:<16} mean F1 = {m:.3f}  [{lo:.3f}, {hi:.3f}]  (n={n})")
