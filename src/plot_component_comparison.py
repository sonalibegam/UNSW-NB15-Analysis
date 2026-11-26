import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import os

# ── Data ─────────────────────────────────────────────────────────────────────
components = ["A_IF\n(Isolation Forest)", "Confidence\n(C)", "Similarity\n(S)", "A_LC\n(Proposed)"]
clean      = [0.101, 0.802, 0.790, 0.170]
poisoned   = [0.101, 0.200, 0.226, 0.743]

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
    "legend.fontsize":  11,
    "figure.dpi":       150,
})

# ── Layout ────────────────────────────────────────────────────────────────────
x       = np.arange(len(components))
width   = 0.32
fig, ax = plt.subplots(figsize=(8, 5.5))

# ── Bars ──────────────────────────────────────────────────────────────────────
bars_clean    = ax.bar(x - width/2, clean,    width, label="Clean",
                       color="#2e86ab", edgecolor="black", linewidth=0.8, zorder=3)
bars_poisoned = ax.bar(x + width/2, poisoned, width, label="Poisoned",
                       color="#d9534f", edgecolor="black", linewidth=0.8, zorder=3)

# ── Value labels ──────────────────────────────────────────────────────────────
for bar in bars_clean:
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.018,
            f"{bar.get_height():.3f}",
            ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#2e86ab")

for bar in bars_poisoned:
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.018,
            f"{bar.get_height():.3f}",
            ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#d9534f")

# ── Highlight A_IF — no separation (both bars same height) ───────────────────
ax.annotate("No separation\n(fails on label-flip)",
            xy=(x[0], 0.101 + 0.04),
            xytext=(x[0] - 0.05, 0.38),
            fontsize=9, color="dimgray", ha="center",
            arrowprops=dict(arrowstyle="->", color="dimgray", lw=1.2))

# ── Highlight A_LC — large separation ────────────────────────────────────────
ax.annotate("Large separation\n(proposed)",
            xy=(x[3] + width/2, 0.743 + 0.04),
            xytext=(x[3] + 0.38, 0.85),
            fontsize=9, color="dimgray", ha="center",
            arrowprops=dict(arrowstyle="->", color="dimgray", lw=1.2))

# ── Axes ──────────────────────────────────────────────────────────────────────
ax.set_ylabel("Mean Component Score")
ax.set_title("APCS Component Score Comparison")
ax.set_xticks(x)
ax.set_xticklabels(components)
ax.set_ylim(0, 1.05)
ax.yaxis.set_major_locator(plt.MultipleLocator(0.1))

# ── Grid ──────────────────────────────────────────────────────────────────────
ax.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.6, color="gray")
ax.set_axisbelow(True)

# ── Legend ────────────────────────────────────────────────────────────────────
ax.legend(loc="upper center", ncol=2, framealpha=0.9,
          edgecolor="lightgray", bbox_to_anchor=(0.5, 1.0))

# ── Spines ────────────────────────────────────────────────────────────────────
for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)

# ── Separation delta labels between bar pairs ─────────────────────────────────
for i, (c, p) in enumerate(zip(clean, poisoned)):
    delta = abs(c - p)
    y_mid = (c + p) / 2
    ax.text(x[i], y_mid, f"Δ={delta:.3f}",
            ha="center", va="center", fontsize=8.5,
            color="black",
            bbox=dict(boxstyle="round,pad=0.2", fc="white",
                      ec="lightgray", lw=0.8, alpha=0.85))

# ── Save ──────────────────────────────────────────────────────────────────────
out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "..", "component_comparison.png")
fig.tight_layout()
fig.savefig(out_path, dpi=300, bbox_inches="tight")
print(f"Saved → {os.path.normpath(out_path)}")
