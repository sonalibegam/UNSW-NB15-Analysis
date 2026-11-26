import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os

# ── Data ─────────────────────────────────────────────────────────────────────
methods  = ["Isolation Forest\n(Original A)", "Label-Consistency\n(A_LC — Proposed)"]
auc_roc  = [49.95, 98.05]
colors   = ["#d9534f", "#2e86ab"]   # red for weak, blue for strong

# ── Style ─────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":      "serif",
    "font.serif":       ["Times New Roman", "DejaVu Serif"],
    "font.size":        12,
    "axes.titlesize":   14,
    "axes.titleweight": "bold",
    "axes.labelsize":   12,
    "axes.labelweight": "bold",
    "xtick.labelsize":  11,
    "ytick.labelsize":  11,
    "figure.dpi":       150,
})

# ── Figure ────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(6.5, 5))

x_pos = [0.25, 0.75]
bars  = ax.bar(
    x_pos, auc_roc,
    width=0.35,
    color=colors,
    edgecolor="black",
    linewidth=0.8,
    zorder=3,
)

# ── Value labels above bars ───────────────────────────────────────────────────
for bar, val in zip(bars, auc_roc):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 1.0,
        f"{val:.2f}%",
        ha="center", va="bottom",
        fontsize=12, fontweight="bold",
        color="black",
    )

# ── Reference line at 50% (random-chance baseline) ───────────────────────────
ax.axhline(50, color="gray", linewidth=1.2, linestyle="--", zorder=2)
ax.text(1.07, 50.8, "Random\nchance (50%)", fontsize=9,
        color="gray", va="bottom", ha="left")

# ── Axes ──────────────────────────────────────────────────────────────────────
ax.set_ylabel("AUC-ROC (%)")
ax.set_title("Isolation Forest vs A_LC")
ax.set_xlim(0, 1.0)
ax.set_ylim(0, 110)
ax.set_xticks(x_pos)
ax.set_xticklabels(methods, fontsize=11)
ax.yaxis.set_major_locator(plt.MultipleLocator(10))

# ── Grid ──────────────────────────────────────────────────────────────────────
ax.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.6, color="gray")
ax.set_axisbelow(True)

# ── Improvement annotation ────────────────────────────────────────────────────
ax.annotate(
    "",
    xy=(x_pos[1], auc_roc[1] + 3),
    xytext=(x_pos[0], auc_roc[0] + 3),
    arrowprops=dict(arrowstyle="->", color="black", lw=1.5),
)
ax.text(
    (x_pos[0] + x_pos[1]) / 2, max(auc_roc) + 6,
    f"+{auc_roc[1] - auc_roc[0]:.1f}%",
    ha="center", fontsize=11, fontweight="bold", color="black",
)

# ── Legend ────────────────────────────────────────────────────────────────────
patches = [
    mpatches.Patch(color=colors[0], label="Isolation Forest (baseline)"),
    mpatches.Patch(color=colors[1], label="Label-Consistency A_LC (proposed)"),
]
ax.legend(handles=patches, loc="lower right",
          framealpha=0.9, edgecolor="lightgray", fontsize=10)

# ── Spines ────────────────────────────────────────────────────────────────────
for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)

# ── Save ──────────────────────────────────────────────────────────────────────
out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "..", "anomaly_comparison.png")
fig.tight_layout()
fig.savefig(out_path, dpi=300, bbox_inches="tight")
print(f"Saved → {os.path.normpath(out_path)}")
