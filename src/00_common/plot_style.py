"""Shared plotting style and paths for the manuscript figures."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 11,
    "axes.linewidth": 1.5,
    "xtick.major.width": 1.2,
    "ytick.major.width": 1.2,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

COLORS = {"aimd": "#3a3a3a", "nep": "#1b7bbf", "mace": "#e5a11a", "sevennet": "#17a77e"}
TEMP_COLORS = {700: "#2c7bb6", 850: "#abd9e9", 1000: "#fdae61", 1150: "#d7191c"}


def panel_label(ax, text, x=-0.12, y=1.02):
    ax.text(x, y, text, transform=ax.transAxes, fontsize=13, fontweight="bold", va="bottom")
