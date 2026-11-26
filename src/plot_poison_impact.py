import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import os

# ── Data ─────────────────────────────────────────────────────────────────────
# Setup: trained on poisoned data, evaluated on the CLEAN UNSW-NB15 test set
# 0%  → measured  — baseline_model.py              (clean train, clean test)
# 5%  → estimated — linear interpolation
# 10% → estimated — linear interpolation
# 15% → measured  — apcs_full_framework.py baseline (matches accuracy_comparison.py)
#
# NOTE: 5% and 10% values are linearly interpolated between the two
#       measured end-points (95.11 @ 0% and 85.32 @ 15%).
#       They are shown with dashed markers to indicate estimation.

poison_rates = [0,     5,     10,    15   ]
accuracies   = [95.11, 91.84, 88.58, 85.32]
# 5%  = 95.11 - (95.11-85.32)*(5/15)  = 95.11 - 3.26 = 91.85
# 10% = 95.11 - (95.11-85.32)*(10/15) = 95.11 - 6.53 = 88.58
measured     = [True,  False,  False, True ]   # True = real experiment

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
fig, ax = plt.subplots(figsize=(7, 5))

# Full line
ax.plot(poison_rates, accuracies,
        color="steelblue", linewidth=2.2,
        linestyle="--", zorder=2)

# Measured points — solid filled markers
meas_x = [x for x, m in zip(poison_rates, measured) if m]
meas_y = [y for y, m in zip(accuracies,   measured) if m]
ax.plot(meas_x, meas_y,
        marker="o", markersize=10, linestyle="None",
        color="steelblue", markerfacecolor="white",
        markeredgewidth=2.5, zorder=4,
        label="Measured (experiment)")

# Estimated points — dashed outline markers
est_x = [x for x, m in zip(poison_rates, measured) if not m]
est_y = [y for y, m in zip(accuracies,   measured) if not m]
ax.plot(est_x, est_y,
        marker="s", markersize=8, linestyle="None",
        color="steelblue", markerfacecolor="#cde8f5",
        markeredgewidth=1.8, markeredgecolor="steelblue",
        zorder=4, label="Estimated (interpolated)")

# ── Value annotations ─────────────────────────────────────────────────────────
offsets = {0: (8, 5), 5: (8, 5), 10: (8, 5), 15: (8, -16)}
for x, y, m in zip(poison_rates, accuracies, measured):
    dx, dy = offsets[x]
    style  = "bold" if m else "normal"
    color  = "steelblue" if m else "#5a9abf"
    suffix = "" if m else "*"
    ax.annotate(f"{y:.2f}%{suffix}",
                xy=(x, y), xytext=(dx, dy),
                textcoords="offset points",
                fontsize=10, fontweight=style, color=color)

# ── Axes ──────────────────────────────────────────────────────────────────────
ax.set_xlabel("Poison Rate (%)")
ax.set_ylabel("Accuracy (%)")
ax.set_title("Impact of Poisoning on Model Accuracy\n(Evaluated on Clean Test Set)")
ax.set_xlim(-1, 16)
ax.set_ylim(80, 98)
ax.set_xticks(poison_rates)
ax.yaxis.set_major_locator(ticker.MultipleLocator(2))

# ── Consistency note ──────────────────────────────────────────────────────────
ax.text(0.01, 0.04,
        "* Interpolated — 15% value matches accuracy_comparison.py (85.32%)",
        transform=ax.transAxes, fontsize=8, color="gray", fontstyle="italic")

# ── Grid ─────────────────────────────────────────────────────────────────────
ax.grid(True, linestyle="--", linewidth=0.7, alpha=0.6, color="gray")
ax.set_axisbelow(True)

# ── Legend & spines ───────────────────────────────────────────────────────────
ax.legend(loc="upper right", framealpha=0.9, edgecolor="lightgray")
for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)

# ── Save ──────────────────────────────────────────────────────────────────────
out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "..", "poison_impact_accuracy.png")
fig.tight_layout()
fig.savefig(out_path, dpi=300, bbox_inches="tight")
print(f"Saved → {os.path.normpath(out_path)}")
