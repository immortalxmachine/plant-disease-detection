"""Shared plotting style for every figure in the technical report.

WHY: a 100-page report with 35 figures drawn in 35 different styles reads as a
scrapbook. One palette + one rcParams block makes every figure a member of the
same visual system, so the reader's eye can compare figures without re-learning
the encoding each time.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

GREEN_DARK, GREEN, GREEN_MID, GREEN_LIGHT = "#0f3d25", "#1a5c38", "#2d8653", "#4caf7d"
BLUE, BLUE_LIGHT, AMBER, RED, GRAY, PURPLE = "#2e86c1", "#85c1e9", "#e67e22", "#c0392b", "#7f8c8d", "#7d3c98"
INK, MUTED, RULE, PAPER = "#12211a", "#5c6b63", "#d8e0da", "#ffffff"

# One colour per class, stable across every figure in the report.
CLASS_COLORS = {
    "pepper_bacterial_spot": "#c0392b", "pepper_healthy": "#4caf7d",
    "potato_early_blight":   "#e67e22", "potato_healthy": "#2d8653",
    "potato_late_blight":    "#7d3c98", "tomato_early_blight": "#d68910",
    "tomato_healthy":        "#1a5c38", "tomato_late_blight": "#2e86c1",
    "tomato_leaf_mold":      "#16a085",
}
PRETTY = {
    "pepper_bacterial_spot": "Pepper — Bacterial Spot", "pepper_healthy": "Pepper — Healthy",
    "potato_early_blight": "Potato — Early Blight", "potato_healthy": "Potato — Healthy",
    "potato_late_blight": "Potato — Late Blight", "tomato_early_blight": "Tomato — Early Blight",
    "tomato_healthy": "Tomato — Healthy", "tomato_late_blight": "Tomato — Late Blight",
    "tomato_leaf_mold": "Tomato — Leaf Mold",
}
SHORT = {k: v.replace(" — ", "\n") for k, v in PRETTY.items()}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10.5,
    "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlepad": 12,
    "axes.labelsize": 10.5, "axes.labelcolor": INK, "axes.edgecolor": RULE,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": RULE, "grid.linewidth": 0.7, "grid.alpha": 0.8,
    "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "legend.frameon": False, "figure.dpi": 170, "savefig.dpi": 170,
    "savefig.bbox": "tight", "savefig.facecolor": PAPER, "figure.facecolor": PAPER,
})

def save(fig, name, out="results/report_assets"):
    import os
    os.makedirs(out, exist_ok=True)
    p = f"{out}/{name}.png"
    fig.savefig(p)
    plt.close(fig)
    print(f"  saved {p}")
    return p
