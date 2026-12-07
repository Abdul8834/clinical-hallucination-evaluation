import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import ast, os

os.makedirs("figures", exist_ok=True)

df = pd.read_csv("results/results_full.csv")

# Fix list columns stored as strings
for col in ["hallucinated_entities", "flagged_claims",
            "note_entities", "summary_entities"]:
    if col in df.columns:
        df[col] = df[col].apply(
            lambda x: ast.literal_eval(x) if isinstance(x, str) else []
        )

print("Total results:", len(df))
print("Conditions:", df["condition"].unique())
print("Input modes:", df["input_mode"].unique())

# ── Table 1: Main metrics by condition (full input only) ──────────────────
t1 = (
    df[df["input_mode"] == "full"]
    .groupby("condition")
    .agg(
        hallucination_rate =("hallucination_rate", "mean"),
        faithfulness_score =("faithfulness_score", "mean"),
        rouge1             =("rouge1_f",            "mean"),
        rougeL             =("rougeL_f",            "mean"),
        bertscore_f        =("bertscore_f",          "mean"),
        self_detect_f1     =("f1",                  "mean"),
        precision          =("precision",            "mean"),
        recall             =("recall",               "mean"),
    )
    .round(3)
    .reindex(["loose", "strict", "strict_warning"])
)
print("\n=== TABLE 1: Metrics by Prompting Condition (full input) ===")
print(t1.to_string())
t1.to_csv("results/table1_conditions.csv")

# ── Table 2: Full vs truncated input (strict condition only) ─────────────
t2 = (
    df[df["condition"] == "strict"]
    .groupby("input_mode")
    .agg(
        hallucination_rate =("hallucination_rate", "mean"),
        faithfulness_score =("faithfulness_score", "mean"),
        self_detect_f1     =("f1",                 "mean"),
        bertscore_f        =("bertscore_f",         "mean"),
    )
    .round(3)
)
print("\n=== TABLE 2: Full vs Truncated Input (strict condition) ===")
print(t2.to_string())
t2.to_csv("results/table2_input_length.csv")

# ── Table 3: Self-verification P/R/F1 by condition ───────────────────────
t3 = (
    df[df["input_mode"] == "full"]
    .groupby("condition")
    .agg(
        precision =("precision", "mean"),
        recall    =("recall",    "mean"),
        f1        =("f1",        "mean"),
        fp_rate   =("fp",        lambda x: x.sum() /
                   max(df.loc[x.index, "n_flagged"].sum(), 1)),
    )
    .round(3)
    .reindex(["loose", "strict", "strict_warning"])
)
print("\n=== TABLE 3: Self-Verification Performance by Condition ===")
print(t3.to_string())
t3.to_csv("results/table3_self_verification.csv")

# ── Figure 1: Hallucination rate by condition ─────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(14, 4))

conds  = ["loose", "strict", "strict_warning"]
labels = ["Loose", "Strict", "Strict+Warning"]
colors = ["#e74c3c", "#3498db", "#2ecc71"]

full_df = df[df["input_mode"] == "full"]
means   = [full_df[full_df["condition"] == c]["hallucination_rate"].mean()
           for c in conds]
stds    = [full_df[full_df["condition"] == c]["hallucination_rate"].std()
           for c in conds]

axes[0].bar(labels, means, yerr=stds, color=colors, alpha=0.85,
            capsize=5, edgecolor="black", linewidth=0.8)
axes[0].set_ylabel("Hallucination Rate")
axes[0].set_title("Hallucination Rate by Prompt")
axes[0].set_ylim(0, 1)
axes[0].grid(axis="y", alpha=0.3)

# Figure 2: Self-detection F1 by condition
f1s = [full_df[full_df["condition"] == c]["f1"].mean() for c in conds]
axes[1].bar(labels, f1s, color=colors, alpha=0.85,
            edgecolor="black", linewidth=0.8)
axes[1].set_ylabel("Self-Detection F1")
axes[1].set_title("Self-Verification F1 by Prompt")
axes[1].set_ylim(0, 1)
axes[1].grid(axis="y", alpha=0.3)

# Figure 3: Full vs truncated comparison
modes  = ["full", "truncated"]
h_full = [df[(df["condition"]=="strict") & (df["input_mode"]==m)]["hallucination_rate"].mean()
          for m in modes]
f_full = [df[(df["condition"]=="strict") & (df["input_mode"]==m)]["faithfulness_score"].mean()
          for m in modes]
x = np.arange(2)
w = 0.35
axes[2].bar(x - w/2, h_full, w, label="Hallucination Rate",
            color="#e74c3c", alpha=0.85, edgecolor="black", linewidth=0.8)
axes[2].bar(x + w/2, f_full, w, label="Faithfulness Score",
            color="#3498db", alpha=0.85, edgecolor="black", linewidth=0.8)
axes[2].set_xticks(x)
axes[2].set_xticklabels(["Full Input", "Truncated"])
axes[2].set_ylabel("Score")
axes[2].set_title("Full vs Truncated Input")
axes[2].set_ylim(0, 1)
axes[2].legend(fontsize=8)
axes[2].grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig("figures/main_results.png", dpi=300, bbox_inches="tight")
print("\nFigure saved to figures/main_results.png")
plt.show()
