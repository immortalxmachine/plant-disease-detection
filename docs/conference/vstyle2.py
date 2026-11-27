# -*- coding: utf-8 -*-
"""Visual language for the NGNDAI-2026 conference deck.

Palette is tuned to the NGNDAI template banner (navy + red on white).
Figures are authored wide and short to fit the template's content band
(11.5 in x 4.9 in below the conference header).
"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Ellipse

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # docs/conference -> project root
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fig2")
os.makedirs(OUT, exist_ok=True)

# ---- palette -------------------------------------------------------------
INK    = "#16232E"   # near-black slate  (body text)
NAVY   = "#1F3F73"   # fusion / proposed model  (matches NGNDAI logo)
STEEL  = "#DCE4F0"   # navy tint
GREEN  = "#2C6E49"   # image / CNN modality
MOSS   = "#E4EFE7"   # green tint
AMBER  = "#C8860D"   # environmental / DNN modality
SAND   = "#FBF0DA"   # amber tint
RED    = "#C0392B"   # conference red - warnings, errors, ResNet50
BLUSH  = "#FBEBE9"   # red tint
GREY   = "#5C6873"   # muted text
LINE   = "#C8D0D8"
MIST   = "#EEF1F4"
PAPER  = "#FFFFFF"

# figure sizes (inches) matched to the template content band
WIDE = (12.6, 3.85)   # slide has a takeaway bar under the figure
FULL = (12.6, 4.55)   # figure uses the whole band

plt.rcParams.update({
    "font.family": ["Calibri", "Segoe UI", "DejaVu Sans"],
    "font.size": 11,
    "axes.edgecolor": LINE,
    "axes.labelcolor": INK,
    "axes.titlecolor": INK,
    "text.color": INK,
    "xtick.color": GREY,
    "ytick.color": GREY,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": PAPER,
    "savefig.facecolor": PAPER,
    "axes.grid": False,
})

# ---- paper-reported values ----------------------------------------------
CLASSES = ["pepper_bacterial_spot", "pepper_healthy", "potato_early_blight",
           "potato_healthy", "potato_late_blight", "tomato_early_blight",
           "tomato_healthy", "tomato_late_blight", "tomato_leaf_mold"]

NICE = {
    "pepper_bacterial_spot": "Pepper\nbacterial spot",
    "pepper_healthy":        "Pepper\nhealthy",
    "potato_early_blight":   "Potato\nearly blight",
    "potato_healthy":        "Potato\nhealthy",
    "potato_late_blight":    "Potato\nlate blight",
    "tomato_early_blight":   "Tomato\nearly blight",
    "tomato_healthy":        "Tomato\nhealthy",
    "tomato_late_blight":    "Tomato\nlate blight",
    "tomato_leaf_mold":      "Tomato\nleaf mold",
}
FLAT = {k: v.replace("\n", " ") for k, v in NICE.items()}

# Table 3 of the paper - environmental metadata per disease class
ENV_TABLE = {
    "tomato_early_blight":   (29, 1.5, 90, 5.0,  "Warm + high RH"),
    "tomato_late_blight":    (18, 2.0, 95, 3.0,  "Cool + very wet"),
    "tomato_leaf_mold":      (23, 1.5, 92, 4.0,  "Mild + humid"),
    "tomato_healthy":        (24, 3.0, 55, 10.0, "Moderate, no stress"),
    "pepper_bacterial_spot": (27, 1.5, 82, 6.0,  "Warm + moist"),
    "pepper_healthy":        (24, 3.0, 55, 10.0, "Moderate, no stress"),
    "potato_early_blight":   (29, 2.0, 85, 6.0,  "Warm + mod. RH"),
    "potato_late_blight":    (15, 2.5, 90, 5.0,  "Cool + very wet"),
    "potato_healthy":        (22, 3.0, 55, 10.0, "Moderate, no stress"),
}

# Fig. 11 of the paper - recall per class for the two comparison models
RECALL_CNN = {
    "pepper_bacterial_spot": 97.1, "pepper_healthy": 98.0,
    "potato_early_blight": 98.1,   "potato_late_blight": 96.0,
    "potato_healthy": 98.0,        "tomato_early_blight": 97.3,
    "tomato_late_blight": 98.1,    "tomato_leaf_mold": 98.0,
    "tomato_healthy": 98.2,
}
RECALL_RESNET = {
    "pepper_bacterial_spot": 97.0, "pepper_healthy": 96.0,
    "potato_early_blight": 98.0,   "potato_late_blight": 99.0,
    "potato_healthy": 99.0,        "tomato_early_blight": 91.0,
    "tomato_late_blight": 93.0,    "tomato_leaf_mold": 98.0,
    "tomato_healthy": 99.0,
}
RECALL_PROPOSED = {
    "pepper_bacterial_spot": 99.2, "pepper_healthy": 99.6,
    "potato_early_blight": 99.4,   "potato_late_blight": 99.2,
    "potato_healthy": 100.0,       "tomato_early_blight": 99.6,
    "tomato_late_blight": 98.2,    "tomato_leaf_mold": 99.6,
    "tomato_healthy": 99.2,
}
# Fig. 11 x-axis order, as published
FIG11_ORDER = ["pepper_bacterial_spot", "pepper_healthy", "potato_early_blight",
               "potato_late_blight", "potato_healthy", "tomato_early_blight",
               "tomato_late_blight", "tomato_leaf_mold", "tomato_healthy"]


def load(name):
    with open(os.path.join(ROOT, "results/report_assets", name), encoding="utf-8") as f:
        return json.load(f)


# ---- drawing helpers -----------------------------------------------------
WARN = []


def canvas(size):
    fig, ax = plt.subplots(figsize=size)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    ax._upi = 100.0 / size[1]
    return fig, ax


def box(ax, x, y, w, h, label, sub=None, fc=PAPER, ec=GREEN, tc=INK,
        fs=10.0, subfs=8.0, lw=1.5, r=1.6, bold=True, ls="-"):
    """x, y = centre. Text block is centred as a unit and checked for overflow."""
    upi = getattr(ax, "_upi", 20.0)
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                 boxstyle=f"round,pad=0,rounding_size={r}",
                 linewidth=lw, edgecolor=ec, facecolor=fc, linestyle=ls,
                 zorder=2))
    nl_t = label.count("\n") + 1
    th = nl_t * fs / 72.0 * 1.32 * upi
    if sub:
        nl_s = sub.count("\n") + 1
        sh = nl_s * subfs / 72.0 * 1.32 * upi
        gap = 0.3 * fs / 72.0 * upi
        total = th + gap + sh
        top = y + total / 2.0
        ax.text(x, top - th / 2.0, label, ha="center", va="center", fontsize=fs,
                color=tc, fontweight="bold" if bold else "normal", zorder=3,
                linespacing=1.32)
        ax.text(x, top - th - gap - sh / 2.0, sub, ha="center", va="center",
                fontsize=subfs, color=GREY, zorder=3, linespacing=1.32)
    else:
        total = th
        ax.text(x, y, label, ha="center", va="center", fontsize=fs, color=tc,
                fontweight="bold" if bold else "normal", zorder=3,
                linespacing=1.32)
    if total > h * 0.95:
        WARN.append(f"  ! overflow {total:.1f}>{h:.1f} at ({x:.0f},{y:.0f}) {label[:30]!r}")


def arrow(ax, p0, p1, color=GREY, lw=1.5, ms=8, rad=0.0, ls="-", style="-|>"):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=ms,
                 linewidth=lw, color=color, zorder=1, linestyle=ls,
                 connectionstyle=f"arc3,rad={rad}", shrinkA=1, shrinkB=1))


def tensor(ax, x, y, text, color=GREY, fs=7.4):
    """Small tensor-shape annotation between blocks."""
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, color=color,
            style="italic", zorder=4,
            bbox=dict(facecolor=PAPER, edgecolor="none", pad=1.2))


def save(fig, name, pad=0.10):
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=200, bbox_inches="tight", pad_inches=pad)
    plt.close(fig)
    print("wrote", name)
    while WARN:
        print(WARN.pop(0))
