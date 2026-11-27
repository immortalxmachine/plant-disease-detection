"""Shared visual language for the conference deck figures.
Deliberately distinct from results/report_assets/ - new palette, new geometry."""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Ellipse

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # docs/conference -> project root
OUT  = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT, exist_ok=True)

# ---- palette -------------------------------------------------------------
INK    = "#0E1F16"   # near-black green
FOREST = "#2C6E49"   # image modality
MOSS   = "#97BC62"   # image modality, light
AMBER  = "#C8860D"   # environment modality
SAND   = "#F0D9A8"   # environment modality, light
SLATE  = "#26456B"   # fusion / proposed model
STEEL  = "#B9C7D9"   # fusion, light
CLAY   = "#A8382A"   # failure / negative
GREY   = "#5A6B60"   # muted text
MIST   = "#EFF3EE"   # card tint
LINE   = "#C7D2C9"
PAPER  = "#FFFFFF"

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

def load(name):
    with open(os.path.join(ROOT, "results/report_assets", name), encoding="utf-8") as f:
        return json.load(f)

WARN = []

def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, 100); ax.set_ylim(0, 100)
    ax.axis("off")
    ax._upi = 100.0 / h          # y-axis data units per inch
    ax._name = ""
    return fig, ax

def box(ax, x, y, w, h, label, sub=None, fc=PAPER, ec=FOREST, tc=INK,
        fs=10.5, subfs=8.5, lw=1.6, r=0.02, bold=True, alpha=1.0):
    """x,y = centre in 0-100 coords.  Text block is vertically centred as a
    unit and checked against the box height, so overflow is caught, not shipped."""
    upi = getattr(ax, "_upi", 18.0)
    p = FancyBboxPatch((x - w/2, y - h/2), w, h,
                       boxstyle=f"round,pad=0,rounding_size={r*100}",
                       linewidth=lw, edgecolor=ec, facecolor=fc,
                       alpha=alpha, zorder=2)
    ax.add_patch(p)

    nl_t = label.count("\n") + 1
    th = nl_t * fs / 72.0 * 1.35 * upi
    if sub:
        nl_s = sub.count("\n") + 1
        sh = nl_s * subfs / 72.0 * 1.35 * upi
        gap = 0.35 * fs / 72.0 * upi
        total = th + gap + sh
        top = y + total / 2.0
        ax.text(x, top - th / 2.0, label, ha="center", va="center", fontsize=fs,
                color=tc, fontweight="bold" if bold else "normal", zorder=3,
                linespacing=1.35)
        ax.text(x, top - th - gap - sh / 2.0, sub, ha="center", va="center",
                fontsize=subfs, color=GREY, zorder=3, linespacing=1.35)
    else:
        total = th
        ax.text(x, y, label, ha="center", va="center", fontsize=fs, color=tc,
                fontweight="bold" if bold else "normal", zorder=3,
                linespacing=1.35)
    if total > h * 0.94:
        WARN.append(f"  ! text {total:.1f} > box {h:.1f} at ({x:.0f},{y:.0f}): "
                    f"{label[:34]!r}")
    return p

def arrow(ax, p0, p1, color=GREY, lw=1.7, style="-|>", ms=9, rad=0.0, ls="-"):
    a = FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=ms,
                        linewidth=lw, color=color, zorder=1, linestyle=ls,
                        connectionstyle=f"arc3,rad={rad}",
                        shrinkA=1, shrinkB=1)
    ax.add_patch(a)
    return a

def badge(ax, x, y, text, fc=FOREST, tc=PAPER, r=2.6, fs=10):
    ax.add_patch(Circle((x, y), r, facecolor=fc, edgecolor="none", zorder=4))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, color=tc,
            fontweight="bold", zorder=5)

def save(fig, name, pad=0.12):
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=200, bbox_inches="tight", pad_inches=pad)
    plt.close(fig)
    print("wrote", name)
    while WARN:
        print(WARN.pop(0))
