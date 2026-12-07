"""
Phase 2 Analysis — Clinical LLM Hallucination Study
Produces:
  - results_v2/tables/table1_hallucination.csv
  - results_v2/tables/table2_faithfulness_rouge_bert.csv
  - results_v2/tables/table3_selfverif.csv
  - results_v2/tables/table4_notetype.csv
  - results_v2/tables/stats_kruskal.csv
  - results_v2/tables/stats_pairwise.csv
  - results_v2/figures/fig1_hallucination_heatmap.png
  - results_v2/figures/fig2_f1_boxplot.png
  - results_v2/figures/fig3_model_notetype_bar.png
  - results_v2/figures/fig4_faithfulness_vs_hallucination.png
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from scipy import stats
from itertools import combinations

# ── Setup ─────────────────────────────────────────────────────────────────────
os.makedirs("results_v2/tables",  exist_ok=True)
os.makedirs("results_v2/figures", exist_ok=True)

df = pd.read_csv("results_v2/results_v2_full.csv")
print(f"Loaded {len(df)} rows × {df.shape[1]} columns")

# ── Fix F1 > 1 (division error in verifier) ──────────────────────────────────
n_bad = (df["f1"] > 1).sum()
if n_bad:
    print(f"  Clipping {n_bad} F1 values > 1.0 to 1.0")
df["f1"] = df["f1"].clip(0, 1)
df["precision"] = df["precision"].clip(0, 1)
df["recall"]    = df["recall"].clip(0, 1)

# ── Labels ────────────────────────────────────────────────────────────────────
MODEL_LABELS = {
    "llama_3.1_8b":  "LLaMA 3.1 8B",
    "mistral_7b":    "Mistral 7B",
    "biomistral_7b": "BioMistral 7B",
    "meditron3_8b":  "Meditron3 8B",
    "med42_8b":      "Med42 8B",
}
MODEL_ORDER = ["llama_3.1_8b", "mistral_7b", "biomistral_7b", "meditron3_8b", "med42_8b"]
NOTE_ORDER  = ["discharge", "radiology", "physician"]

MODEL_TYPE = {
    "llama_3.1_8b":  "General",
    "mistral_7b":    "General",
    "biomistral_7b": "Clinical",
    "meditron3_8b":  "Clinical",
    "med42_8b":      "Clinical",
}

df["model_label"] = df["model"].map(MODEL_LABELS)
df["model_type"]  = df["model"].map(MODEL_TYPE)

# ── Colour palette ────────────────────────────────────────────────────────────
PALETTE = {
    "llama_3.1_8b":  "#4C72B0",
    "mistral_7b":    "#55A868",
    "biomistral_7b": "#C44E52",
    "meditron3_8b":  "#8172B2",
    "med42_8b":      "#CCB974",
}
NOTE_PALETTE = {
    "discharge": "#4C72B0",
    "radiology": "#55A868",
    "physician": "#C44E52",
}

# ─────────────────────────────────────────────────────────────────────────────
# Helper: mean ± SD string
# ─────────────────────────────────────────────────────────────────────────────
def ms(series):
    return f"{series.mean():.3f} ± {series.std():.3f}"

def pval_str(p):
    if p < 0.001: return "< 0.001"
    if p < 0.01:  return f"{p:.3f}"
    return f"{p:.3f}"

# ─────────────────────────────────────────────────────────────────────────────
# TABLE 1 — Hallucination Rate by Model × Note Type
# ─────────────────────────────────────────────────────────────────────────────
print("\nBuilding Table 1 — Hallucination rate...")

rows = []
for m in MODEL_ORDER:
    sub = df[df["model"] == m]
    row = {"Model": MODEL_LABELS[m], "Type": MODEL_TYPE[m],
           "Overall": ms(sub["hallucination_rate"])}
    for nt in NOTE_ORDER:
        s = sub[sub["note_type"] == nt]["hallucination_rate"]
        row[nt.capitalize()] = ms(s)
    rows.append(row)

# Add note-type row
for nt in NOTE_ORDER:
    s = df[df["note_type"] == nt]["hallucination_rate"]
rows.append({"Model": "All models", "Type": "—",
             "Overall": ms(df["hallucination_rate"]),
             "Discharge": ms(df[df["note_type"]=="discharge"]["hallucination_rate"]),
             "Radiology": ms(df[df["note_type"]=="radiology"]["hallucination_rate"]),
             "Physician": ms(df[df["note_type"]=="physician"]["hallucination_rate"])})

t1 = pd.DataFrame(rows)
t1.to_csv("results_v2/tables/table1_hallucination.csv", index=False)
print(t1.to_string(index=False))

# ─────────────────────────────────────────────────────────────────────────────
# TABLE 2 — NLI Faithfulness, ROUGE, BERTScore by Model
# ─────────────────────────────────────────────────────────────────────────────
print("\nBuilding Table 2 — Faithfulness / ROUGE / BERTScore...")

rows = []
for m in MODEL_ORDER:
    sub = df[df["model"] == m]
    rows.append({
        "Model":            MODEL_LABELS[m],
        "Type":             MODEL_TYPE[m],
        "NLI Faithfulness": ms(sub["faithfulness_score"]),
        "ROUGE-1":          ms(sub["rouge1_f"]),
        "ROUGE-2":          ms(sub["rouge2_f"]),
        "ROUGE-L":          ms(sub["rougeL_f"]),
        "BERTScore-F1":     ms(sub["bertscore_f"]),
    })

t2 = pd.DataFrame(rows)
t2.to_csv("results_v2/tables/table2_faithfulness_rouge_bert.csv", index=False)
print(t2.to_string(index=False))

# ─────────────────────────────────────────────────────────────────────────────
# TABLE 3 — Self-Verification by Model
# ─────────────────────────────────────────────────────────────────────────────
print("\nBuilding Table 3 — Self-verification...")

rows = []
for m in MODEL_ORDER:
    sub = df[df["model"] == m]
    rows.append({
        "Model":     MODEL_LABELS[m],
        "Type":      MODEL_TYPE[m],
        "Precision": ms(sub["precision"]),
        "Recall":    ms(sub["recall"]),
        "F1":        ms(sub["f1"]),
        "% Fully Supported": f"{sub['fully_supported'].mean()*100:.1f}%",
    })

t3 = pd.DataFrame(rows)
t3.to_csv("results_v2/tables/table3_selfverif.csv", index=False)
print(t3.to_string(index=False))

# ─────────────────────────────────────────────────────────────────────────────
# TABLE 4 — Hallucination Rate by Note Type × Model
# ─────────────────────────────────────────────────────────────────────────────
print("\nBuilding Table 4 — Note type breakdown...")

rows = []
for nt in NOTE_ORDER:
    sub = df[df["note_type"] == nt]
    row = {"Note Type": nt.capitalize(), "Overall": ms(sub["hallucination_rate"])}
    for m in MODEL_ORDER:
        s = sub[sub["model"] == m]["hallucination_rate"]
        row[MODEL_LABELS[m]] = ms(s)
    rows.append(row)

t4 = pd.DataFrame(rows)
t4.to_csv("results_v2/tables/table4_notetype.csv", index=False)
print(t4.to_string(index=False))

# ─────────────────────────────────────────────────────────────────────────────
# STATISTICS — Kruskal-Wallis across models
# ─────────────────────────────────────────────────────────────────────────────
print("\nRunning Kruskal-Wallis tests...")

metrics = {
    "hallucination_rate": "Hallucination Rate",
    "faithfulness_score": "NLI Faithfulness",
    "f1":                 "Self-Verification F1",
    "rouge1_f":           "ROUGE-1",
    "bertscore_f":        "BERTScore-F1",
}

kw_rows = []
for col, label in metrics.items():
    groups = [df[df["model"] == m][col].dropna().values for m in MODEL_ORDER]
    H, p = stats.kruskal(*groups)
    kw_rows.append({"Metric": label, "H-statistic": round(H, 3), "p-value": pval_str(p),
                    "Significant (α=0.05)": "Yes" if p < 0.05 else "No"})
    print(f"  {label}: H={H:.3f}, p={pval_str(p)}")

kw_df = pd.DataFrame(kw_rows)
kw_df.to_csv("results_v2/tables/stats_kruskal.csv", index=False)

# Kruskal-Wallis by note type for hallucination rate
groups_nt = [df[df["note_type"] == nt]["hallucination_rate"].values for nt in NOTE_ORDER]
H_nt, p_nt = stats.kruskal(*groups_nt)
print(f"  Hallucination by note type: H={H_nt:.3f}, p={pval_str(p_nt)}")

# ─────────────────────────────────────────────────────────────────────────────
# STATISTICS — Pairwise Mann-Whitney (Bonferroni corrected)
# ─────────────────────────────────────────────────────────────────────────────
print("\nRunning pairwise Mann-Whitney (hallucination rate)...")

pairs = list(combinations(MODEL_ORDER, 2))
n_comparisons = len(pairs)
pw_rows = []
for m1, m2 in pairs:
    g1 = df[df["model"] == m1]["hallucination_rate"].values
    g2 = df[df["model"] == m2]["hallucination_rate"].values
    U, p_raw = stats.mannwhitneyu(g1, g2, alternative="two-sided")
    p_adj = min(p_raw * n_comparisons, 1.0)
    r = 1 - (2 * U) / (len(g1) * len(g2))   # rank-biserial correlation (effect size)
    pw_rows.append({
        "Model A": MODEL_LABELS[m1],
        "Model B": MODEL_LABELS[m2],
        "U":       round(U, 0),
        "p (raw)": pval_str(p_raw),
        "p (Bonferroni)": pval_str(p_adj),
        "Effect size r":  round(r, 3),
        "Significant":    "Yes" if p_adj < 0.05 else "No",
    })
    print(f"  {MODEL_LABELS[m1]} vs {MODEL_LABELS[m2]}: p_adj={pval_str(p_adj)}, r={r:.3f}")

pw_df = pd.DataFrame(pw_rows)
pw_df.to_csv("results_v2/tables/stats_pairwise.csv", index=False)

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 1 — Hallucination Rate Heatmap (Model × Note Type)
# ─────────────────────────────────────────────────────────────────────────────
print("\nFigure 1 — Heatmap...")

pivot = df.groupby(["model", "note_type"])["hallucination_rate"].mean().unstack()
pivot = pivot.loc[MODEL_ORDER, NOTE_ORDER]
pivot.index = [MODEL_LABELS[m] for m in MODEL_ORDER]
pivot.columns = [c.capitalize() for c in NOTE_ORDER]

fig, ax = plt.subplots(figsize=(7, 4.5))
sns.heatmap(pivot, annot=True, fmt=".3f", cmap="YlOrRd",
            vmin=0.25, vmax=0.6,
            linewidths=0.5, linecolor="white",
            annot_kws={"size": 11, "weight": "bold"},
            cbar_kws={"label": "Mean Hallucination Rate", "shrink": 0.8},
            ax=ax)
ax.set_title("Figure 1. Hallucination Rate by Model and Note Type",
             fontsize=13, fontweight="bold", pad=12)
ax.set_xlabel("Note Type", fontsize=11)
ax.set_ylabel("Model", fontsize=11)
ax.tick_params(axis="x", labelsize=10)
ax.tick_params(axis="y", labelsize=10, rotation=0)

# Add model type annotations
type_colors = {"General": "#4C72B0", "Clinical": "#C44E52"}
for i, m in enumerate(MODEL_ORDER):
    mt = MODEL_TYPE[m]
    ax.annotate(mt, xy=(-0.01, i + 0.5), xycoords=("axes fraction", "data"),
                ha="right", va="center", fontsize=8,
                color=type_colors[mt], fontweight="bold")

plt.tight_layout()
plt.savefig("results_v2/figures/fig1_hallucination_heatmap.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved fig1_hallucination_heatmap.png")

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 2 — Self-Verification F1 Boxplot by Model
# ─────────────────────────────────────────────────────────────────────────────
print("Figure 2 — F1 boxplot...")

fig, ax = plt.subplots(figsize=(8, 5))
data_f1 = [df[df["model"] == m]["f1"].values for m in MODEL_ORDER]
labels   = [MODEL_LABELS[m] for m in MODEL_ORDER]
colors   = [PALETTE[m] for m in MODEL_ORDER]

bp = ax.boxplot(data_f1, patch_artist=True, notch=False,
                medianprops=dict(color="black", linewidth=2),
                whiskerprops=dict(linewidth=1.2),
                capprops=dict(linewidth=1.2),
                flierprops=dict(marker="o", markersize=2, alpha=0.3))
for patch, color in zip(bp["boxes"], colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.75)

ax.set_xticks(range(1, len(MODEL_ORDER) + 1))
ax.set_xticklabels(labels, fontsize=10)
ax.set_ylabel("Self-Verification F1", fontsize=11)
ax.set_title("Figure 2. Self-Verification F1 by Model\n(higher = better hallucination self-detection)",
             fontsize=12, fontweight="bold")
ax.axhline(0.096, color="grey", linestyle="--", linewidth=1.2,
           label="Phase 1 mean F1 = 0.096")
ax.legend(fontsize=9)
ax.set_ylim(-0.05, 1.05)
ax.grid(axis="y", alpha=0.3)

# Annotate means
for i, m in enumerate(MODEL_ORDER):
    mean_f1 = df[df["model"] == m]["f1"].mean()
    ax.text(i + 1, mean_f1 + 0.03, f"{mean_f1:.3f}", ha="center",
            fontsize=8.5, fontweight="bold", color=PALETTE[m])

plt.tight_layout()
plt.savefig("results_v2/figures/fig2_f1_boxplot.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved fig2_f1_boxplot.png")

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 3 — Hallucination Rate by Model, grouped by Note Type
# ─────────────────────────────────────────────────────────────────────────────
print("Figure 3 — Grouped bar chart...")

means = df.groupby(["model", "note_type"])["hallucination_rate"].mean().unstack()
means = means.loc[MODEL_ORDER, NOTE_ORDER]
sems  = df.groupby(["model", "note_type"])["hallucination_rate"].sem().unstack()
sems  = sems.loc[MODEL_ORDER, NOTE_ORDER]

x     = np.arange(len(MODEL_ORDER))
width = 0.26
fig, ax = plt.subplots(figsize=(10, 5.5))

for i, nt in enumerate(NOTE_ORDER):
    bars = ax.bar(x + (i - 1) * width,
                  means[nt].values,
                  width,
                  yerr=sems[nt].values,
                  label=nt.capitalize(),
                  color=list(NOTE_PALETTE.values())[i],
                  alpha=0.82,
                  capsize=4,
                  error_kw=dict(linewidth=1.2))

ax.set_xticks(x)
ax.set_xticklabels([MODEL_LABELS[m] for m in MODEL_ORDER], fontsize=10)
ax.set_ylabel("Mean Hallucination Rate (± SEM)", fontsize=11)
ax.set_title("Figure 3. Hallucination Rate by Model and Note Type",
             fontsize=12, fontweight="bold")
ax.legend(title="Note Type", fontsize=10)
ax.set_ylim(0, 0.75)
ax.grid(axis="y", alpha=0.3)

# Mark general vs clinical
ax.axvspan(-0.5, 1.5, alpha=0.04, color="#4C72B0", label="General")
ax.axvspan(1.5,  4.5, alpha=0.04, color="#C44E52", label="Clinical")
ax.text(0.5,  0.71, "General", ha="center", fontsize=9, color="#4C72B0", style="italic")
ax.text(3.0,  0.71, "Clinical", ha="center", fontsize=9, color="#C44E52", style="italic")

plt.tight_layout()
plt.savefig("results_v2/figures/fig3_model_notetype_bar.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved fig3_model_notetype_bar.png")

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 4 — NLI Faithfulness vs Hallucination Rate (scatter by model)
# ─────────────────────────────────────────────────────────────────────────────
print("Figure 4 — Faithfulness vs Hallucination scatter...")

fig, ax = plt.subplots(figsize=(7, 5))
for m in MODEL_ORDER:
    sub = df[df["model"] == m]
    ax.scatter(sub["hallucination_rate"], sub["faithfulness_score"],
               c=PALETTE[m], label=MODEL_LABELS[m],
               alpha=0.25, s=12, rasterized=True)

# Model-level means with larger markers
for m in MODEL_ORDER:
    sub = df[df["model"] == m]
    ax.scatter(sub["hallucination_rate"].mean(), sub["faithfulness_score"].mean(),
               c=PALETTE[m], s=120, edgecolors="black", linewidths=1.2, zorder=5)
    ax.annotate(MODEL_LABELS[m],
                (sub["hallucination_rate"].mean(), sub["faithfulness_score"].mean()),
                fontsize=7.5, ha="left", va="bottom",
                xytext=(4, 4), textcoords="offset points")

# Overall correlation
r, p = stats.spearmanr(df["hallucination_rate"], df["faithfulness_score"])
ax.set_xlabel("Hallucination Rate", fontsize=11)
ax.set_ylabel("NLI Faithfulness Score", fontsize=11)
ax.set_title(f"Figure 4. NLI Faithfulness vs Hallucination Rate\n"
             f"Spearman r = {r:.3f}, p {pval_str(p)}",
             fontsize=12, fontweight="bold")
ax.legend(fontsize=9, markerscale=2)
ax.grid(alpha=0.25)

plt.tight_layout()
plt.savefig("results_v2/figures/fig4_faithfulness_vs_hallucination.png",
            dpi=150, bbox_inches="tight")
plt.close()
print("  Saved fig4_faithfulness_vs_hallucination.png")

# ─────────────────────────────────────────────────────────────────────────────
# SUMMARY PRINT
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("ANALYSIS COMPLETE")
print("="*60)
print("\nTables saved to: results_v2/tables/")
for f in sorted(os.listdir("results_v2/tables")):
    print(f"  {f}")
print("\nFigures saved to: results_v2/figures/")
for f in sorted(os.listdir("results_v2/figures")):
    print(f"  {f}")

print("\n── Key findings ─────────────────────────────────────────")
best_model = df.groupby("model")["hallucination_rate"].mean().idxmin()
worst_model = df.groupby("model")["hallucination_rate"].mean().idxmax()
best_nt = df.groupby("note_type")["hallucination_rate"].mean().idxmin()
worst_nt = df.groupby("note_type")["hallucination_rate"].mean().idxmax()
best_f1 = df.groupby("model")["f1"].mean().idxmax()

print(f"  Lowest hallucination:  {MODEL_LABELS[best_model]} "
      f"({df[df['model']==best_model]['hallucination_rate'].mean():.3f})")
print(f"  Highest hallucination: {MODEL_LABELS[worst_model]} "
      f"({df[df['model']==worst_model]['hallucination_rate'].mean():.3f})")
print(f"  Easiest note type:     {best_nt} "
      f"({df[df['note_type']==best_nt]['hallucination_rate'].mean():.3f})")
print(f"  Hardest note type:     {worst_nt} "
      f"({df[df['note_type']==worst_nt]['hallucination_rate'].mean():.3f})")
print(f"  Best self-verif F1:    {MODEL_LABELS[best_f1]} "
      f"({df[df['model']==best_f1]['f1'].mean():.3f})")
print(f"  General vs Clinical hallucination rate:")
for t in ["General", "Clinical"]:
    sub = df[df["model_type"] == t]
    print(f"    {t}: {sub['hallucination_rate'].mean():.3f} ± {sub['hallucination_rate'].std():.3f}")
print()
