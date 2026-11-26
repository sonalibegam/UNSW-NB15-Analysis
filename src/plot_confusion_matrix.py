import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns
import numpy as np
import os

# ── Data ─────────────────────────────────────────────────────────────────────
#                    Predicted Poisoned   Predicted Clean
#  Actual Poisoned         TP                  FN
#  Actual Clean            FP                  TN

TP, FN = 24459,  1842
FP, TN = 10019, 139021

cm = np.array([[TP, FN],
               [FP, TN]])

total_poisoned = TP + FN
total_clean    = FP + TN

# ── Style ─────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":      "serif",
    "font.serif":       ["Times New Roman", "DejaVu Serif"],
    "font.size":        12,
    "axes.titlesize":   14,
    "axes.titleweight": "bold",
    "axes.labelsize":   12,
    "axes.labelweight": "bold",
    "figure.dpi":       150,
})

# ── Figure ────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(6.5, 5.2))

# Custom two-tone palette: strong blue for correct, light red for incorrect
cmap = sns.diverging_palette(145, 10, as_cmap=True)

sns.heatmap(
    cm,
    annot=False,                    # we'll draw custom annotations below
    fmt="",
    cmap=cmap,
    linewidths=1.5,
    linecolor="white",
    cbar_kws={"label": "Sample Count", "shrink": 0.82},
    ax=ax,
    square=True,
)

# ── Custom cell annotations (count + % of row) ───────────────────────────────
row_totals = [total_poisoned, total_clean]
cell_data  = [
    # (row, col, count, row_total, label_suffix)
    (0, 0, TP, total_poisoned, "True Pos"),
    (0, 1, FN, total_poisoned, "False Neg"),
    (1, 0, FP, total_clean,    "False Pos"),
    (1, 1, TN, total_clean,    "True Neg"),
]

for row, col, count, row_total, suffix in cell_data:
    pct        = count / row_total * 100
    # Determine text colour based on cell background brightness
    cell_val   = cm[row, col]
    norm_val   = (cell_val - cm.min()) / (cm.max() - cm.min())
    txt_color  = "white" if norm_val > 0.55 else "black"

    ax.text(col + 0.5, row + 0.36,
            f"{count:,}",
            ha="center", va="center",
            fontsize=15, fontweight="bold", color=txt_color)
    ax.text(col + 0.5, row + 0.60,
            f"({pct:.1f}%)",
            ha="center", va="center",
            fontsize=10.5, color=txt_color)
    ax.text(col + 0.5, row + 0.80,
            suffix,
            ha="center", va="center",
            fontsize=9, fontstyle="italic", color=txt_color)

# ── Axis labels ───────────────────────────────────────────────────────────────
ax.set_xticklabels(["Predicted\nPoisoned", "Predicted\nClean"],
                   fontsize=11, fontweight="bold")
ax.set_yticklabels(["Actual\nPoisoned", "Actual\nClean"],
                   fontsize=11, fontweight="bold", rotation=0, va="center")
ax.set_xlabel("Predicted Label",  labelpad=10)
ax.set_ylabel("Actual Label",     labelpad=10)
ax.set_title("APCS Filtering Confusion Matrix", pad=14)

# ── Key metrics footer ────────────────────────────────────────────────────────
det_rate  = TP / total_poisoned * 100
fpr       = FP / total_clean    * 100
precision = TP / (TP + FP)      * 100

fig.text(
    0.5, -0.04,
    f"Detection Rate (TPR): {det_rate:.2f}%     "
    f"False Positive Rate: {fpr:.2f}%     "
    f"Filter Precision: {precision:.2f}%",
    ha="center", fontsize=10,
    color="dimgray", fontstyle="italic",
)

# ── Save ──────────────────────────────────────────────────────────────────────
out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "..", "confusion_matrix.png")
fig.tight_layout()
fig.savefig(out_path, dpi=300, bbox_inches="tight")
print(f"Saved → {os.path.normpath(out_path)}")
