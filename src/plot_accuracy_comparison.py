import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import os

# ── Data ─────────────────────────────────────────────────────────────────────
labels   = ["Clean\nDataset", "15% Poisoned\nDataset", "APCS Filtered\nDataset"]
accuracy = [95.11, 85.32, 85.78]

# Color: green = best, red = worst, blue = recovered
colors      = ["#2ca02c", "#d9534f", "#2e86ab"]
edge_colors = ["#1a7a1a", "#a02020", "#1a5f7a"]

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
bars = ax.bar(x, accuracy, width=0.48,
              color=colors, edgecolor=edge_colors,
              linewidth=0.9, zorder=3)

# ── Value labels above bars ───────────────────────────────────────────────────
for bar, val in zip(bars, accuracy):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.35,
        f"{val:.2f}%",
        ha="center", va="bottom",
        fontsize=12, fontweight="bold", color="black",
    )

# ── Drop arrow: Clean → Poisoned ─────────────────────────────────────────────
drop = accuracy[0] - accuracy[1]
ax.annotate(
    "",
    xy=(x[1], accuracy[1] + 0.5),
    xytext=(x[0], accuracy[0] - 0.5),
    arrowprops=dict(arrowstyle="-|>", color="#a02020",
                    lw=1.5, mutation_scale=14),
)
ax.text((x[0] + x[1]) / 2 - 0.05, (accuracy[0] + accuracy[1]) / 2 + 0.6,
        f"−{drop:.2f}%", ha="center", fontsize=10,
        fontweight="bold", color="#a02020")

# ── Recovery arrow: Poisoned → APCS ─────────────────────────────────────────
gain = accuracy[2] - accuracy[1]
ax.annotate(
    "",
    xy=(x[2], accuracy[2] + 0.5),
    xytext=(x[1], accuracy[1] - 0.5),
    arrowprops=dict(arrowstyle="-|>", color="#1a5f7a",
                    lw=1.5, mutation_scale=14),
)
ax.text((x[1] + x[2]) / 2 + 0.05, (accuracy[1] + accuracy[2]) / 2 + 0.6,
        f"+{gain:.2f}%", ha="center", fontsize=10,
        fontweight="bold", color="#1a5f7a")

# ── Axes ──────────────────────────────────────────────────────────────────────
ax.set_ylabel("Accuracy (%)")
ax.set_title("Model Accuracy Comparison")
ax.set_xticks(x)
ax.set_xticklabels(labels, linespacing=1.3)
ax.set_ylim(75, 100)
ax.yaxis.set_major_locator(ticker.MultipleLocator(5))

# ── Grid ──────────────────────────────────────────────────────────────────────
ax.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.6, color="gray")
ax.set_axisbelow(True)

# ── Legend ────────────────────────────────────────────────────────────────────
import matplotlib.patches as mpatches
legend_handles = [
    mpatches.Patch(color="#2ca02c", ec="#1a7a1a", label="Clean (upper bound)"),
    mpatches.Patch(color="#d9534f", ec="#a02020", label="15% Poisoned (degraded)"),
    mpatches.Patch(color="#2e86ab", ec="#1a5f7a", label="APCS Filtered (recovered)"),
]
ax.legend(handles=legend_handles, loc="lower right",
          framealpha=0.9, edgecolor="lightgray")

# ── Spines ────────────────────────────────────────────────────────────────────
for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)

# ── Save ──────────────────────────────────────────────────────────────────────
out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "..", "accuracy_comparison.png")
fig.tight_layout()
fig.savefig(out_path, dpi=300, bbox_inches="tight")
print(f"Saved → {os.path.normpath(out_path)}")
