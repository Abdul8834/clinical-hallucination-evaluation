"""
analyze_phase3.py — Cross-Model Verification Analysis

Produces:
  results_phase3/tables/tier1_comparison.csv   — cross vs self-verif per model
  results_phase3/tables/tier2_matrix.csv       — full F1 matrix
  results_phase3/tables/tier1_stats.csv        — paired t-tests
  results_phase3/figures/fig_tier1_bar.png     — cross vs self-verif bar chart
  results_phase3/figures/fig_tier2_heatmap.png — full matrix heatmap
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

from config_phase3 import (
    TIER1_CSV, TIER2_CSV, RESULTS_V2_CSV,
    ALL_MODELS, MODEL_LABELS, MODEL_TYPES, TIER1_VERIFIER, TIER1_GENERATORS
)

os.makedirs("results_phase3/tables",  exist_ok=True)
os.makedirs("results_phase3/figures", exist_ok=True)

PALETTE = {
    "llama_3.1_8b":  "#4C72B0",
    "mistral_7b":    "#55A868",
    "biomistral_7b": "#C44E52",
    "meditron3_8b":  "#8172B2",
    "med42_8b":      "#CCB974",
}

def pstr(p):
    if p < 0.001: return "< 0.001"
    if p < 0.01:  return f"{p:.3f}"
    return f"{p:.3f}"

# ── Load data ─────────────────────────────────────────────────────────────────
print("Loading data...")
t1  = pd.read_csv(TIER1_CSV)
t1["f1"] = t1["f1"].clip(0, 1)
t1["self_verif_f1"] = t1["self_verif_f1"].clip(0, 1)

phase2 = pd.read_csv(RESULTS_V2_CSV)
phase2["f1"] = phase2["f1"].clip(0, 1)

if os.path.exists(TIER2_CSV):
    t2 = pd.read_csv(TIER2_CSV)
    t2["f1"] = t2["f1"].clip(0, 1)
else:
    t2 = None
    print("  Tier 2 CSV not found — skipping matrix analysis.")

# ── TABLE 1: Tier 1 comparison ────────────────────────────────────────────────
print("\nBuilding Tier 1 comparison table...")
rows = []
for gen in TIER1_GENERATORS:
    sub      = t1[t1["generator"] == gen]
    cross_f1 = sub["f1"].values
    self_f1  = sub["self_verif_f1"].dropna().values

    # Align arrays for paired test
    n = min(len(cross_f1), len(self_f1))
    np.random.seed(42)
    idx = np.random.choice(len(cross_f1), n, replace=False)
    c_f1 = cross_f1[idx]
    s_f1 = self_f1[:n]

    t_stat, p_val = stats.ttest_rel(c_f1, s_f1)
    ratio = c_f1.mean() / s_f1.mean() if s_f1.mean() > 0 else float("inf")
    delta = c_f1.mean() - s_f1.mean()

    rows.append({
        "Generator":        MODEL_LABELS[gen],
        "Type":             MODEL_TYPES[gen].capitalize(),
        "Verifier":         MODEL_LABELS[TIER1_VERIFIER],
        "Cross-Verif F1":   f"{c_f1.mean():.3f} ± {c_f1.std():.3f}",
        "Self-Verif F1":    f"{s_f1.mean():.3f} ± {s_f1.std():.3f}",
        "Ratio":            f"{ratio:.2f}×",
        "Δ F1":             f"{delta:+.3f}",
        "t":                round(t_stat, 3),
        "p":                pstr(p_val),
        "Significant":      "Yes" if p_val < 0.05 else "No",
    })

t1_table = pd.DataFrame(rows)
t1_table.to_csv("results_phase3/tables/tier1_comparison.csv", index=False)
print(t1_table.to_string(index=False))

# ── TABLE 2: By note type ─────────────────────────────────────────────────────
print("\nTier 1 by note type:")
nt_rows = []
for nt in ["discharge", "radiology", "physician"]:
    sub = t1[t1["note_type"] == nt]
    nt_rows.append({
        "Note Type":       nt.capitalize(),
        "N":               len(sub),
        "Cross-Verif F1":  f"{sub['f1'].mean():.3f} ± {sub['f1'].std():.3f}",
        "Self-Verif F1":   f"{sub['self_verif_f1'].mean():.3f} ± {sub['self_verif_f1'].std():.3f}",
        "Δ F1":            f"{sub['f1'].mean() - sub['self_verif_f1'].mean():+.3f}",
    })
nt_table = pd.DataFrame(nt_rows)
nt_table.to_csv("results_phase3/tables/tier1_by_notetype.csv", index=False)
print(nt_table.to_string(index=False))

# ── TABLE 3: Tier 2 matrix ────────────────────────────────────────────────────
if t2 is not None:
    print("\nBuilding Tier 2 matrix...")
    matrix = t2.groupby(["generator","verifier"])["f1"].mean().unstack()
    matrix = matrix.reindex(index=ALL_MODELS, columns=ALL_MODELS)

    # Fill diagonal with self-verification F1 from Phase 2
    for m in ALL_MODELS:
        sv = phase2[phase2["model"] == m]["f1"].mean()
        matrix.loc[m, m] = sv

    matrix.index   = [MODEL_LABELS[m] for m in matrix.index]
    matrix.columns = [MODEL_LABELS[m] for m in matrix.columns]
    matrix.round(3).to_csv("results_phase3/tables/tier2_matrix.csv")
    print(matrix.round(3).fillna("—").to_string())

# ── FIGURE 1: Tier 1 grouped bar ─────────────────────────────────────────────
print("\nFigure 1 — Tier 1 bar chart...")

gen_labels   = [MODEL_LABELS[g] for g in TIER1_GENERATORS]
cross_means  = [t1[t1["generator"]==g]["f1"].mean() for g in TIER1_GENERATORS]
cross_sems   = [t1[t1["generator"]==g]["f1"].sem() for g in TIER1_GENERATORS]
self_means   = [t1[t1["generator"]==g]["self_verif_f1"].mean() for g in TIER1_GENERATORS]
self_sems    = [t1[t1["generator"]==g]["self_verif_f1"].sem() for g in TIER1_GENERATORS]

x     = np.arange(len(TIER1_GENERATORS))
width = 0.35

fig, ax = plt.subplots(figsize=(9, 5.5))

bars_self  = ax.bar(x - width/2, self_means,  width, yerr=self_sems,
                    label="Self-Verification (Phase 2)",
                    color="#95A8C8", alpha=0.85, capsize=4,
                    error_kw=dict(linewidth=1.2))
bars_cross = ax.bar(x + width/2, cross_means, width, yerr=cross_sems,
                    label=f"Cross-Verification (Mistral 7B as verifier)",
                    color="#2E74B5", alpha=0.85, capsize=4,
                    error_kw=dict(linewidth=1.2))

# Significance markers
sig_rows = t1_table[t1_table["Significant"] == "Yes"]
for i, gen in enumerate(TIER1_GENERATORS):
    row = t1_table[t1_table["Generator"] == MODEL_LABELS[gen]]
    if len(row) > 0 and row.iloc[0]["Significant"] == "Yes":
        ymax = max(cross_means[i] + cross_sems[i], self_means[i] + self_sems[i]) + 0.01
        ax.annotate("*", xy=(x[i], ymax), ha="center", fontsize=14,
                    color="#C44E52", fontweight="bold")

ax.set_xticks(x)
ax.set_xticklabels(gen_labels, fontsize=10)
ax.set_ylabel("Mean F1 (± SEM)", fontsize=11)
ax.set_title(
    "Figure 5. Self-Verification vs Cross-Model Verification F1\n"
    "(Mistral 7B as external verifier, full 900-note scale)",
    fontsize=12, fontweight="bold"
)
ax.legend(fontsize=10)
ax.set_ylim(0, max(cross_means) * 1.4)
ax.grid(axis="y", alpha=0.3)
ax.axhline(0, color="black", linewidth=0.5)

# Annotate bars with values
for i in range(len(TIER1_GENERATORS)):
    ax.text(x[i]-width/2, self_means[i]+self_sems[i]+0.004,
            f"{self_means[i]:.3f}", ha="center", va="bottom", fontsize=8, color="#555")
    ax.text(x[i]+width/2, cross_means[i]+cross_sems[i]+0.004,
            f"{cross_means[i]:.3f}", ha="center", va="bottom", fontsize=8,
            color="#2E74B5", fontweight="bold")

# Model type annotation
ax.axvspan(-0.5, 0.5,  alpha=0.04, color="#4C72B0")
ax.axvspan(0.5,  3.5,  alpha=0.04, color="#C44E52")
ax.text(0.0,  max(cross_means)*1.33, "General", ha="center",
        fontsize=8, color="#4C72B0", style="italic")
ax.text(2.0,  max(cross_means)*1.33, "Clinical", ha="center",
        fontsize=8, color="#C44E52", style="italic")

plt.tight_layout()
plt.savefig("results_phase3/figures/fig_tier1_bar.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved fig_tier1_bar.png")

# ── FIGURE 2: Tier 2 heatmap ──────────────────────────────────────────────────
if t2 is not None:
    print("Figure 2 — Tier 2 heatmap...")
    fig, ax = plt.subplots(figsize=(7.5, 6))

    heat_data = matrix.copy().astype(float)
    sns.heatmap(heat_data, annot=True, fmt=".3f", cmap="YlGn",
                vmin=0.0, vmax=0.4,
                linewidths=0.5, linecolor="white",
                annot_kws={"size": 10},
                cbar_kws={"label": "F1", "shrink": 0.8},
                ax=ax)

    ax.set_title(
        "Figure 6. Cross-Verification F1 Matrix\n"
        "(rows = generator, columns = verifier; diagonal = self-verification)",
        fontsize=12, fontweight="bold", pad=12
    )
    ax.set_xlabel("Verifier Model", fontsize=11)
    ax.set_ylabel("Generator Model", fontsize=11)
    ax.tick_params(axis="x", labelsize=9, rotation=20)
    ax.tick_params(axis="y", labelsize=9, rotation=0)

    # Highlight diagonal
    for i in range(len(heat_data)):
        ax.add_patch(plt.Rectangle((i, i), 1, 1, fill=False,
                                    edgecolor="#C44E52", lw=2.5))

    plt.tight_layout()
    plt.savefig("results_phase3/figures/fig_tier2_heatmap.png",
                dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved fig_tier2_heatmap.png")

# ── Key findings ──────────────────────────────────────────────────────────────
print("\n" + "="*65)
print("KEY FINDINGS")
print("="*65)
overall_cross = t1["f1"].mean()
overall_self  = t1["self_verif_f1"].mean()
print(f"\nOverall cross-verif F1:  {overall_cross:.3f}")
print(f"Overall self-verif F1:   {overall_self:.3f}")
print(f"Overall improvement:     {overall_cross/overall_self:.2f}× ({overall_cross-overall_self:+.3f})")

improved = t1_table[t1_table["Significant"] == "Yes"]
not_improved = t1_table[t1_table["Significant"] == "No"]
print(f"\nModels significantly improved by cross-verif: {len(improved)}/{len(t1_table)}")
for _, row in improved.iterrows():
    print(f"  {row['Generator']}: {row['Cross-Verif F1']} vs {row['Self-Verif F1']} (p {row['p']})")
print(f"\nModels NOT significantly improved:")
for _, row in not_improved.iterrows():
    print(f"  {row['Generator']}: {row['Cross-Verif F1']} vs {row['Self-Verif F1']} (p {row['p']})")

print("\nDone. Results in results_phase3/")
