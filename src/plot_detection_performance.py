import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import os

# ── Data ─────────────────────────────────────────────────────────────────────
labels  = ["Detection Rate\n(Poison TPR)", "False Positive Rate\n(Clean FPR)", "Filter Precision"]
values  = [93.00, 6.72, 70.94]

# Green = high is good, Red = high is bad, Blue = neutral
colors      = ["#2ca02c", "#d9534f", "#2e86ab"]
edge_colors = ["#1a7a1a", "#a02020", "#1a5f7a"]

# Ideal direction labels
ideal = ["Higher is better ↑", "Lower is better ↓", "Higher is better ↑"]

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
    "legend.fontsize":  10.5,
    "figure.dpi":       150,
})

# ── Figure ────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7.5, 5.5))

x    = np.arange(len(labels))
bars = ax.bar(x, values, width=0.48,
              color=colors, edgecolor=edge_colors,
              linewidth=0.9, zorder=3)

# ── Value labels above bars ───────────────────────────────────────────────────
for bar, val in zip(bars, values):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 1.2,
        f"{val:.2f}%",
        ha="center", va="bottom",
        fontsize=13, fontweight="bold", color="black",
    )

# ── "Ideal direction" sub-labels inside bars ──────────────────────────────────
for bar, note, val in zip(bars, ideal, values):
    if val > 14:            # only annotate if bar is tall enough to fit text
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() / 2,
            note,
            ha="center", va="center",
            fontsize=9, color="white", fontstyle="italic",
            fontweight="bold",
        )

# ── Reference lines ───────────────────────────────────────────────────────────
# 50% random-chance reference for Detection Rate context
ax.axhline(50, color="gray", linewidth=1.0, linestyle=":", zorder=2)
ax.text(2.38, 51.5, "50% baseline", fontsize=8.5,
        color="gray", va="bottom", ha="right")

# ── Axes ──────────────────────────────────────────────────────────────────────
ax.set_ylabel("Percentage (%)")
ax.set_title("APCS Detection Performance")
ax.set_xticks(x)
ax.set_xticklabels(labels, linespacing=1.3)
ax.set_ylim(0, 108)
ax.yaxis.set_major_locator(ticker.MultipleLocator(10))

# ── Grid ──────────────────────────────────────────────────────────────────────
ax.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.6, color="gray")
ax.set_axisbelow(True)

# ── Legend ────────────────────────────────────────────────────────────────────
import matplotlib.patches as mpatches
legend_handles = [
    mpatches.Patch(color="#2ca02c", ec="#1a7a1a", label="Detection Rate  — 93.00%"),
    mpatches.Patch(color="#d9534f", ec="#a02020", label="False Positive Rate — 6.72%"),
    mpatches.Patch(color="#2e86ab", ec="#1a5f7a", label="Filter Precision — 70.94%"),
]
ax.legend(handles=legend_handles, loc="upper right",
          framealpha=0.9, edgecolor="lightgray")

# ── Summary box ───────────────────────────────────────────────────────────────
summary = (
    "For every poisoned sample removed,\n"
    "0.41 clean samples also removed.\n"
    "Config: No A, C-Heavy (0.6C + 0.4S)"
)
ax.text(0.01, 0.97, summary,
        transform=ax.transAxes,
        fontsize=8.5, va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.45", fc="white",
                  ec="lightgray", lw=0.9, alpha=0.92))

# ── Spines ────────────────────────────────────────────────────────────────────
for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)

# ── Save ──────────────────────────────────────────────────────────────────────
out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "..", "detection_performance.png")
fig.tight_layout()
fig.savefig(out_path, dpi=300, bbox_inches="tight")
print(f"Saved → {os.path.normpath(out_path)}")
