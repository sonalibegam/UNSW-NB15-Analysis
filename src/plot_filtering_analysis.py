import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import os

# ── Data ─────────────────────────────────────────────────────────────────────
labels = [
    "Poisoned\nRemoved\n(True Pos)",
    "Poisoned\nKept\n(False Neg)",
    "Clean\nRemoved\n(False Pos)",
    "Clean\nKept\n(True Neg)",
]
counts = [24459, 1842, 10019, 139021]

# Color coding: green = correct decision, red = incorrect decision
colors      = ["#2ca02c", "#d9534f", "#d9534f", "#2ca02c"]
edge_colors = ["#1a7a1a", "#a02020", "#a02020", "#1a7a1a"]

# ── Style ─────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":      "serif",
    "font.serif":       ["Times New Roman", "DejaVu Serif"],
    "font.size":        12,
    "axes.titlesize":   14,
    "axes.titleweight": "bold",
    "axes.labelsize":   12,
    "axes.labelweight": "bold",
    "xtick.labelsize":  10.5,
    "ytick.labelsize":  11,
    "legend.fontsize":  10.5,
    "figure.dpi":       150,
})

# ── Figure ────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 5.5))

x    = np.arange(len(labels))
bars = ax.bar(x, counts, width=0.52,
              color=colors, edgecolor=edge_colors,
              linewidth=0.9, zorder=3)

# ── Value labels above bars ───────────────────────────────────────────────────
for bar, count in zip(bars, counts):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 1200,
        f"{count:,}",
        ha="center", va="bottom",
        fontsize=11, fontweight="bold", color="black",
    )

# ── Percentage sub-labels inside bars ────────────────────────────────────────
total_poisoned = 24459 + 1842
total_clean    = 10019 + 139021
totals = [total_poisoned, total_poisoned, total_clean, total_clean]

for bar, count, total in zip(bars, counts, totals):
    pct = count / total * 100
    bar_h = bar.get_height()
    if bar_h > 6000:                       # only annotate if bar is tall enough
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar_h / 2,
            f"{pct:.1f}%",
            ha="center", va="center",
            fontsize=10, fontweight="bold",
            color="white",
        )

# ── Axes ──────────────────────────────────────────────────────────────────────
ax.set_ylabel("Number of Samples")
ax.set_title("APCS Filtering Analysis")
ax.set_xticks(x)
ax.set_xticklabels(labels, linespacing=1.3)
ax.set_ylim(0, max(counts) * 1.15)
ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{int(v):,}"))
ax.yaxis.set_major_locator(ticker.MultipleLocator(20000))

# ── Grid ──────────────────────────────────────────────────────────────────────
ax.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.6, color="gray")
ax.set_axisbelow(True)

# ── Legend ────────────────────────────────────────────────────────────────────
import matplotlib.patches as mpatches
correct_patch   = mpatches.Patch(color="#2ca02c", ec="#1a7a1a", label="Correct filter decision")
incorrect_patch = mpatches.Patch(color="#d9534f", ec="#a02020", label="Incorrect filter decision")
ax.legend(handles=[correct_patch, incorrect_patch],
          loc="upper left", framealpha=0.9, edgecolor="lightgray")

# ── Summary stats box ─────────────────────────────────────────────────────────
det_rate = 24459 / total_poisoned * 100
fpr      = 10019 / total_clean    * 100
summary  = (f"Detection Rate:  {det_rate:.1f}%\n"
            f"False Positive Rate:  {fpr:.1f}%\n"
            f"Total Removed:  {24459+10019:,}  ({(24459+10019)/(sum(counts))*100:.1f}%)")
ax.text(0.98, 0.97, summary,
        transform=ax.transAxes,
        fontsize=9.5, va="top", ha="right",
        bbox=dict(boxstyle="round,pad=0.5", fc="white",
                  ec="lightgray", lw=0.9, alpha=0.92))

# ── Spines ────────────────────────────────────────────────────────────────────
for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)

# ── Save ──────────────────────────────────────────────────────────────────────
out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "..", "filtering_analysis.png")
fig.tight_layout()
fig.savefig(out_path, dpi=300, bbox_inches="tight")
print(f"Saved → {os.path.normpath(out_path)}")
