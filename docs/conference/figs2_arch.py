# -*- coding: utf-8 -*-
"""Detailed architecture diagrams for the NGNDAI-2026 deck.

Every layer, dimension and hyper-parameter shown here is taken from the paper
(Sections 3.1-3.6, Figs. 1, 3, 4, 5) and from config.py / model.py.
"""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
from vstyle2 import *
import numpy as np
from matplotlib.patches import FancyBboxPatch, Circle, Ellipse, Polygon, Rectangle


# =================================================================
# 1.  FULL SYSTEM ARCHITECTURE   (paper Fig. 1, expanded)
# =================================================================
def fig_system():
    fig, ax = canvas((12.9, 5.0))

    yI, yE, yF = 76, 25, 50

    # branch washes
    ax.add_patch(FancyBboxPatch((1.5, yI - 15), 63.5, 30,
                 boxstyle="round,pad=0,rounding_size=1.6", fc=MOSS, ec="none", zorder=0))
    ax.add_patch(FancyBboxPatch((1.5, yE - 15), 63.5, 30,
                 boxstyle="round,pad=0,rounding_size=1.6", fc=SAND, ec="none", zorder=0))
    ax.text(2.8, yI + 12.4, "STREAM 1   -   CNN  IMAGE  BRANCH", fontsize=8.2,
            color=GREEN, fontweight="bold", zorder=1)
    ax.text(2.8, yE + 12.4, "STREAM 2   -   DNN  ENVIRONMENTAL  BRANCH", fontsize=8.2,
            color=AMBER, fontweight="bold", zorder=1)

    # ---------- image stream ----------
    box(ax, 9.5, yI, 13.5, 20, "Leaf image",
        "RGB, resized 224 x 224\nImageNet normalisation\nflip / rotate / jitter (train)",
        ec=GREEN, fs=10, subfs=7.6)
    box(ax, 28.5, yI, 16.5, 20, "EfficientNet-B0",
        "stem conv 3x3 -> 7 MBConv stages\ncompound-scaled, ImageNet weights\nglobal average pool",
        ec=GREEN, fc="#DCEBE1", fs=10, subfs=7.6)
    box(ax, 48.5, yI, 14, 20, "Projection head",
        "Linear 1280 -> 512\nBatchNorm1d + ReLU\nDropout 0.4",
        ec=GREEN, fs=10, subfs=7.6)

    arrow(ax, (16.4, yI), (20.1, yI), color=GREEN)
    arrow(ax, (36.9, yI), (41.4, yI), color=GREEN)
    tensor(ax, 18.2, yI + 6.2, "224x224x3")
    tensor(ax, 39.1, yI + 6.2, "1280")

    # ---------- environmental stream ----------
    box(ax, 9.5, yE, 13.5, 20, "Environment",
        "E = [ temperature ,\nrelative humidity ]\nstandardised",
        ec=AMBER, fs=10, subfs=7.6)
    box(ax, 28.5, yE, 16.5, 20, "Environmental DNN",
        "6 dense layers + ReLU\n2 - 64 - 128 - 256 - 128 - 64\n(multi-layer perceptron)",
        ec=AMBER, fc="#F8E9CB", fs=10, subfs=7.6)
    box(ax, 48.5, yE, 14, 20, "Env. features",
        "F_env  =  [ B , 64 ]\nnon-linear temp x RH\ninteraction encoded",
        ec=AMBER, fs=10, subfs=7.6)

    arrow(ax, (16.4, yE), (20.1, yE), color=AMBER)
    arrow(ax, (36.9, yE), (41.4, yE), color=AMBER)
    tensor(ax, 18.2, yE + 6.2, "2")
    tensor(ax, 39.1, yE + 6.2, "64")

    # ---------- fusion ----------
    ax.add_patch(FancyBboxPatch((67.5, yF - 12), 6.2, 24,
                 boxstyle="round,pad=0,rounding_size=1.4", fc=NAVY, ec="none", zorder=3))
    ax.text(70.6, yF, "CONCATENATE", ha="center", va="center", fontsize=8.4,
            color=PAPER, fontweight="bold", rotation=90, zorder=4)

    arrow(ax, (55.6, yI), (67.0, yF + 9.0), color=GREEN, rad=-0.16, lw=1.8)
    arrow(ax, (55.6, yE), (67.0, yF - 9.0), color=AMBER, rad=0.16, lw=1.8)
    ax.text(59.5, 64.0, "F_img  =  [ B , 512 ]", fontsize=8.4, color=GREEN,
            ha="center", va="center", fontweight="bold", zorder=5,
            bbox=dict(facecolor=MOSS, edgecolor="none", pad=1.5))
    ax.text(59.5, 37.0, "F_env  =  [ B , 64 ]", fontsize=8.4, color=AMBER,
            ha="center", va="center", fontweight="bold", zorder=5,
            bbox=dict(facecolor=SAND, edgecolor="none", pad=1.5))

    # ---------- classifier ----------
    ax.add_patch(FancyBboxPatch((76.5, yF - 22), 17.5, 44,
                 boxstyle="round,pad=0,rounding_size=1.8", fc=STEEL,
                 ec=NAVY, lw=1.8, zorder=2))
    ax.text(85.2, yF + 18.0, "CLASSIFICATION HEAD", ha="center", va="center",
            fontsize=9.2, color=NAVY, fontweight="bold", zorder=3)
    rows = [
        ("F_fusion = [ F_img ; F_env ]   [ B , 576 ]", True),
        ("Fully connected dense layers", False),
        ("Dropout   p = 0.5   on all dense layers", False),
        ("Softmax over 9 disease classes", False),
    ]
    yy = yF + 8.0
    for txt, hi in rows:
        ax.add_patch(FancyBboxPatch((78.2, yy - 2.6), 14.0, 5.2,
                     boxstyle="round,pad=0,rounding_size=1.0",
                     fc="#CBD8EC" if hi else PAPER, ec=LINE, lw=0.9, zorder=3))
        ax.text(85.2, yy, txt, ha="center", va="center", fontsize=7.4,
                color=INK, zorder=4, fontweight="bold" if hi else "normal")
        yy -= 6.4

    arrow(ax, (73.9, yF), (76.4, yF), color=NAVY, lw=1.8, ms=9)

    # ---------- output ----------
    box(ax, 85.2, yF - 30.5, 17.5, 12.5, "Softmax  ->  9 classes",
        "categorical cross-entropy\nwith label smoothing",
        ec=NAVY, fc=PAPER, fs=9.6, subfs=7.4)
    arrow(ax, (85.2, yF - 22.2), (85.2, yF - 24.0), color=NAVY, lw=1.8, ms=9)

    ax.text(50, 3.0,
            "Late (feature-level) fusion: each stream is optimised for its own feature "
            "space before the two representations are joined.",
            ha="center", fontsize=9.2, color=GREY, style="italic")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 96)
    save(fig, "arch_system.png")


# =================================================================
# 2.  CNN BRANCH DETAIL   (paper Fig. 3)
# =================================================================
def fig_cnn_branch():
    fig, ax = canvas((12.9, 4.3))

    stages = [
        ("Input",   "224 x 224\nx 3",       1,  PAPER),
        ("Conv 3x3\nstride 2", "112 x 112\nx 32", 1, "#D6E7DC"),
        ("MBConv1\nk3x3",  "112 x 112\nx 16", 1, "#CFE3D7"),
        ("MBConv6\nk3x3",  "56 x 56\nx 24",   2, "#C6DED0"),
        ("MBConv6\nk5x5",  "28 x 28\nx 40",   2, "#BDD9C9"),
        ("MBConv6\nk3x3",  "14 x 14\nx 80",   3, "#B3D3C2"),
        ("MBConv6\nk5x5",  "14 x 14\nx 112",  3, "#A9CEBB"),
        ("MBConv6\nk5x5",  "7 x 7\nx 192",    4, "#9FC8B3"),
        ("MBConv6\nk3x3",  "7 x 7\nx 320",    1, "#95C3AC"),
        ("Conv 1x1\n+ pool", "1 x 1\nx 1280", 1, "#8BBEA5"),
    ]
    n = len(stages)
    x0, x1 = 2.0, 78.0
    w = (x1 - x0) / n - 1.2
    for i, (name, shape, reps, col) in enumerate(stages):
        cx = x0 + i * ((x1 - x0) / n) + w / 2
        # height encodes the shrinking spatial resolution
        h = 54 - i * 3.4
        ax.add_patch(FancyBboxPatch((cx - w / 2, 52 - h / 2), w, h,
                     boxstyle="round,pad=0,rounding_size=1.0", fc=col,
                     ec=GREEN, lw=1.2, zorder=2))
        ax.text(cx, 52 + h / 2 - 6.5, name, ha="center", va="center", fontsize=7.2,
                color=INK, fontweight="bold", zorder=3, linespacing=1.25)
        if reps > 1:
            ax.text(cx, 52 + h / 2 - 14.0, f"x {reps}", ha="center", va="center",
                    fontsize=7.8, color=GREEN, fontweight="bold", zorder=3)
        ax.text(cx, 52 - h / 2 + 5.5, shape, ha="center", va="center", fontsize=6.8,
                color=GREY, zorder=3, linespacing=1.25)
        if i < n - 1:
            nx = x0 + (i + 1) * ((x1 - x0) / n) + w / 2
            arrow(ax, (cx + w / 2, 52), (nx - w / 2, 52), color=GREEN, lw=1.0, ms=6)

    ax.text(40, 88, "EfficientNet-B0 backbone   -   16 MBConv blocks in 7 stages, "
                    "ImageNet-pretrained, 4.01 M parameters",
            ha="center", fontsize=10, color=GREEN, fontweight="bold")

    arrow(ax, (78.5, 52), (81.5, 52), color=GREEN, lw=1.8, ms=9)
    box(ax, 90.5, 52, 16, 34, "Projection head",
        "Linear 1280 -> 512\nBatchNorm1d + ReLU\nDropout 0.4\n\nF_img = [ B , 512 ]",
        ec=GREEN, fc=PAPER, fs=9.6, subfs=8.0)

    ax.text(40, 15, "Every MBConv block = depthwise-separable convolution + "
                    "squeeze-and-excitation + inverted residual.",
            ha="center", fontsize=8.6, color=GREY, style="italic")
    ax.text(40, 8, "Learns texture, colour variation and lesion morphology:   "
                   "F_img = CNN( I )",
            ha="center", fontsize=9.2, color=INK, fontweight="bold")
    ax.set_ylim(2, 96)
    save(fig, "arch_cnn_branch.png")


# =================================================================
# 3.  DNN ENVIRONMENTAL BRANCH DETAIL   (paper Fig. 4)
# =================================================================
def fig_dnn_branch():
    fig, ax = canvas((12.9, 4.9))

    # --- layer stack, exactly as the paper's Fig. 4 ---------------------
    box(ax, 22, 88, 34, 13, "Environmental Input  ( E )",
        "[ B , 2 ]   temperature, humidity", ec=AMBER, fc=PAPER,
        fs=9.6, subfs=8.0)
    arrow(ax, (22, 81.2), (22, 77.0), color=AMBER)

    ax.text(22, 73.0, "DNN  (Multi-Layer Perceptron)", ha="center", va="center",
            fontsize=9.6, color=AMBER, fontweight="bold")

    stack = [("Dense Layer 1  +  ReLU", "[ B , 64 ]"),
             ("Dense Layer 2  +  ReLU", "[ B , 128 ]"),
             ("Dense Layer 3  +  ReLU", "[ B , 256 ]"),
             ("Dense Layer 4  +  ReLU", "[ B , 128 ]"),
             ("Dense Layer 5  +  ReLU", "[ B , 64 ]"),
             ("Dense Layer 6  +  ReLU", "[ B , feat_dim ]")]
    yy = 62.0
    for name, shape in stack:
        ax.add_patch(FancyBboxPatch((6, yy - 4.2), 26, 8.4,
                     boxstyle="round,pad=0,rounding_size=1.2", fc="#F4E3C4",
                     ec=AMBER, lw=1.2, zorder=2))
        ax.text(19, yy, name, ha="center", va="center", fontsize=8.4, color=INK,
                zorder=3)
        ax.text(33.5, yy, shape, ha="left", va="center", fontsize=8.0, color=GREY,
                zorder=3)
        yy -= 9.2
    arrow(ax, (19, yy + 5.4), (19, yy + 2.0), color=AMBER)

    box(ax, 22, yy - 4.5, 34, 11, "Environmental Feature Vector  ( F_env )",
        "Output shape  [ B , 64 ]", ec=AMBER, fc="#FBE7C2", fs=9.4, subfs=8.2)

    ax.text(60, 20, "F_env = DNN( E )", ha="center", fontsize=11,
            color=INK, fontweight="bold")
    ax.text(60, 12.5, "six fully connected layers - the network can learn a joint,\n"
                      "non-linear temperature x humidity relationship",
            ha="center", va="center", fontsize=8.6, color=GREY, style="italic",
            linespacing=1.5)

    # --- why it matters -------------------------------------------------
    ax.add_patch(FancyBboxPatch((78, 34), 20, 56,
                 boxstyle="round,pad=0,rounding_size=1.6", fc=SAND,
                 ec=AMBER, lw=1.5, zorder=2))
    ax.text(88, 85.0, "Why an MLP?", ha="center", va="center", fontsize=9.4,
            color=AMBER, fontweight="bold", zorder=3)
    ax.text(88, 60,
            "Disease envelopes\nare non-monotonic.\n\nLate blight needs\n"
            "COOL and WET\ntogether - neither\nvariable alone is\npredictive.\n\n"
            "The hidden layers\nrepresent that\ninteraction.",
            ha="center", va="center", fontsize=7.8, color=INK,
            linespacing=1.55, zorder=3)
    ax.set_xlim(0, 100)
    ax.set_ylim(-5, 96)
    save(fig, "arch_dnn_branch.png")


# =================================================================
# 4.  FEATURE FUSION DETAIL   (paper Fig. 5)
# =================================================================
def fig_fusion():
    fig, ax = canvas((12.9, 4.2))

    # vector bars
    def vec(x0, w, y, col, ec, label, dim):
        ax.add_patch(FancyBboxPatch((x0, y - 4.0), w, 8.0,
                     boxstyle="round,pad=0,rounding_size=1.0", fc=col, ec=ec,
                     lw=1.5, zorder=2))
        for k in range(1, 14):
            ax.plot([x0 + w * k / 14] * 2, [y - 4.0, y + 4.0], color=ec,
                    lw=0.5, alpha=0.35, zorder=3)
        ax.text(x0 + w / 2, y, label, ha="center", va="center", fontsize=9,
                color=INK, fontweight="bold", zorder=4)
        ax.text(x0 + w + 1.6, y, dim, ha="left", va="center", fontsize=8.4,
                color=ec, fontweight="bold", zorder=4)

    vec(6, 40, 80, MOSS, GREEN, "F_img   -   CNN image features", "[ B , 512 ]")
    vec(6, 10, 58, SAND, AMBER, "F_env", "[ B , 64 ]")

    ax.text(6, 90, "Two independently optimised feature spaces",
            fontsize=9.6, color=GREY, style="italic")

    arrow(ax, (26, 75.5), (33, 48.5), color=GREEN, rad=0.14, lw=1.6)
    arrow(ax, (11, 53.5), (26, 48.5), color=AMBER, rad=-0.14, lw=1.6)

    vec(6, 40, 40, MOSS, GREEN, "F_img", "")
    vec(46.6, 10, 40, SAND, AMBER, "F_env", "")
    ax.text(31.3, 53.0, "F_fusion   -   [ B , 576 ]", ha="center", fontsize=8.8,
            color=NAVY, fontweight="bold", zorder=5)
    ax.text(29, 30.0, "F_fusion  =  [ F_img ; F_env ]     "
                      "(concatenation - no learned weights, no loss of either signal)",
            ha="center", fontsize=8.8, color=NAVY, fontweight="bold")

    arrow(ax, (58.4, 40), (63.8, 40), color=NAVY, lw=2.0, ms=10)

    # classifier stack
    ax.add_patch(FancyBboxPatch((64.5, 20), 21, 62,
                 boxstyle="round,pad=0,rounding_size=1.6", fc=STEEL, ec=NAVY,
                 lw=1.8, zorder=2))
    ax.text(75, 76, "Dense classifier", ha="center", fontsize=9.8, color=NAVY,
            fontweight="bold", zorder=3)
    for i, (t, d) in enumerate([("Fully connected dense layer", ""),
                                ("Dropout   p = 0.5", ""),
                                ("Fully connected dense layer", ""),
                                ("Dropout   p = 0.5", ""),
                                ("Output layer  ->  9 classes", "")]):
        yy = 68 - i * 9.2
        ax.add_patch(FancyBboxPatch((66.2, yy - 3.6), 17.6, 7.2,
                     boxstyle="round,pad=0,rounding_size=0.9", fc=PAPER,
                     ec=LINE, lw=0.9, zorder=3))
        ax.text(75, yy, t, ha="center", va="center", fontsize=7.8, color=INK, zorder=4)

    arrow(ax, (86, 40), (90.5, 40), color=NAVY, lw=2.0, ms=10)
    box(ax, 94.5, 40, 11, 30, "Softmax",
        "9 disease\nclasses\n\ncategorical\ncross-entropy",
        ec=NAVY, fc=PAPER, fs=9.4, subfs=7.6)

    ax.text(38, 10, "Late fusion keeps 512 visual dimensions and 64 ecological "
                    "dimensions intact until a single shared decision boundary is learned.",
            ha="center", fontsize=8.8, color=GREY, style="italic")
    ax.set_xlim(0, 101)
    ax.set_ylim(4, 96)
    save(fig, "arch_fusion_head.png")


# =================================================================
# 5.  THREE MODELS FROM ONE DATASET   (comparison design, paper Fig. 11)
# =================================================================
def fig_three_models():
    fig, ax = canvas((12.9, 5.0))

    # ---------- shared data spine (left) ----------
    ax.add_patch(FancyBboxPatch((1.0, 8), 21.5, 84,
                 boxstyle="round,pad=0,rounding_size=1.8", fc=MIST,
                 ec=INK, lw=1.6, zorder=1))
    ax.text(11.7, 87, "ONE  DATASET", ha="center", fontsize=9.2, color=INK,
            fontweight="bold", zorder=3)
    spine = [
        ("PlantifyDr subset", "tomato + potato\n+ bell pepper"),
        ("9 crop-disease classes", "32,191 leaf images"),
        ("Synthetic env. metadata", "Table 3 envelopes"),
        ("Train / Val / Test split", "Fig. 6 of the paper"),
    ]
    yy = 78
    for t, s in spine:
        box(ax, 11.7, yy, 19, 14.5, t, s, ec=INK, fc=PAPER, fs=8.4, subfs=7.0, lw=1.2)
        if yy > 40:
            arrow(ax, (11.7, yy - 7.3), (11.7, yy - 10.7), color=INK, lw=1.2, ms=7)
        yy -= 18
    ax.text(11.7, 15, "identical images,\nidentical labels,\nidentical split",
            ha="center", va="center", fontsize=7.6, color=GREY, style="italic",
            zorder=3, linespacing=1.4)

    # ---------- three model rows (right) ----------
    models = [
        dict(y=76, name="MODEL 1", title="Baseline CNN", ec=GREY, wash="#F2F4F6",
             inp="leaf image only",
             blocks=["Conv + ReLU + BN", "Max-pool x N", "FC -> 9"],
             score="Fig. 11", note="per-class recall only"),
        dict(y=50, name="MODEL 2", title="ResNet50 (transfer)", ec=RED, wash=BLUSH,
             inp="leaf image only",
             blocks=["ResNet50 backbone", "GAP -> 2048", "FC -> 9"],
             score="Fig. 11", note="per-class recall only"),
        dict(y=24, name="MODEL 3", title="Proposed  CNN + DNN  fusion", ec=NAVY,
             wash=STEEL, inp="leaf image  +  [ temperature , humidity ]",
             blocks=["EfficientNet-B0 -> 512", "Env. DNN  6 layers -> 64",
                     "Concat 576 -> dense -> 9"],
             score="99.65 %", note="peak validation accuracy"),
    ]
    x0, x1 = 26.0, 99.0
    for m in models:
        y = m["y"]
        ax.add_patch(FancyBboxPatch((x0, y - 11), x1 - x0, 22,
                     boxstyle="round,pad=0,rounding_size=1.8", fc=m["wash"],
                     ec=m["ec"], lw=2.0 if m["ec"] == NAVY else 1.4, zorder=1))
        ax.text(x0 + 2.0, y + 6.4, m["name"], fontsize=7.6, color=m["ec"],
                fontweight="bold", va="center", zorder=3)
        ax.text(x0 + 2.0, y + 1.4, m["title"], fontsize=11, color=INK,
                fontweight="bold", va="center", zorder=3)
        ax.text(x0 + 2.0, y - 5.2, m["inp"], fontsize=7.8, color=GREY,
                style="italic", va="center", zorder=3)

        bx = x0 + 21.5
        for b in m["blocks"]:
            w = 12.6
            ax.add_patch(FancyBboxPatch((bx, y - 4.2), w, 8.4,
                         boxstyle="round,pad=0,rounding_size=1.0", fc=PAPER,
                         ec=LINE, lw=1.0, zorder=2))
            ax.text(bx + w / 2, y, b, ha="center", va="center", fontsize=6.8,
                    color=INK, zorder=3)
            bx += w
            if b != m["blocks"][-1]:
                arrow(ax, (bx, y), (bx + 1.5, y), color=m["ec"], lw=1.1, ms=6)
                bx += 1.5

        ax.text(x1 - 1.6, y + 2.0, m["score"], ha="right", va="center", fontsize=15,
                color=m["ec"], fontweight="bold", zorder=3)
        ax.text(x1 - 1.6, y - 4.8, m["note"], ha="right", va="center", fontsize=7.0,
                color=GREY, zorder=3)

        arrow(ax, (22.8, 50), (25.4, y), color=INK, lw=1.2, ms=7,
              rad=0.0 if y == 50 else (-0.10 if y > 50 else 0.10))

    ax.add_patch(FancyBboxPatch((x0, 1.5), x1 - x0, 8.5,
                 boxstyle="round,pad=0,rounding_size=1.4", fc=MIST, ec=INK,
                 lw=1.4, zorder=1))
    ax.text((x0 + x1) / 2, 5.7,
            "All three trained and evaluated on the SAME split   ->   "
            "per-class recall compared directly (paper Fig. 11)",
            ha="center", va="center", fontsize=9, color=INK, fontweight="bold",
            zorder=3)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 94)
    save(fig, "arch_three_models.png")


# =================================================================
# 6.  VISUAL MIMICRY  -  the problem
# =================================================================
def fig_mimicry():
    fig, ax = canvas((12.9, 4.0))
    rng = np.random.default_rng(11)

    ax.text(24, 92, "What the camera sees", ha="center", fontsize=11.5,
            color=INK, fontweight="bold")
    ax.text(72, 92, "What the environment adds", ha="center", fontsize=11.5,
            color=INK, fontweight="bold")

    def blob(cx, cy, sx, sy, col, n=110, rot=0):
        a = rng.normal(0, sx, n); b = rng.normal(0, sy, n)
        th = np.deg2rad(rot)
        ax.scatter(cx + a * np.cos(th) - b * np.sin(th),
                   cy + a * np.sin(th) + b * np.cos(th),
                   s=8, color=col, alpha=0.5, edgecolors="none", zorder=2)

    blob(21, 52, 6.0, 8.5, RED, rot=18)
    blob(26, 57, 6.0, 8.5, "#D9822B", rot=18)
    ax.add_patch(Ellipse((23.5, 54.5), 28, 32, angle=18, fill=False, ec=GREY,
                         lw=1.4, ls="--", zorder=3))
    ax.text(24, 26, "potato late blight and tomato late blight\n"
                    "occupy the same region of pixel space",
            ha="center", fontsize=8.8, color=GREY, linespacing=1.5)
    ax.text(24, 13, "same pathogen (Phytophthora infestans),\nsame lesion morphology",
            ha="center", fontsize=8.6, color=RED, style="italic", linespacing=1.5)

    ax.plot([48, 48], [8, 88], color=LINE, lw=1.2)

    blob(64, 62, 5.0, 6.5, RED)
    blob(83, 42, 5.0, 6.5, "#D9822B")
    ax.add_patch(Ellipse((64, 62), 24, 30, fill=False, ec=RED, lw=1.4, ls="--", zorder=3))
    ax.add_patch(Ellipse((83, 42), 24, 30, fill=False, ec="#D9822B", lw=1.4,
                         ls="--", zorder=3))
    ax.text(62, 82, "potato late blight   15 C / 90 % RH", ha="center", fontsize=8.6,
            color=RED, fontweight="bold")
    ax.text(85, 22, "tomato late blight   18 C / 95 % RH", ha="center", fontsize=8.6,
            color="#D9822B", fontweight="bold")
    ax.text(72, 12, "different host, different documented optimum  ->  a second, "
                    "separable axis",
            ha="center", fontsize=8.8, color=NAVY, fontweight="bold")
    ax.set_xlim(2, 100)
    ax.set_ylim(6, 98)
    save(fig, "concept_mimicry.png")


# =================================================================
# 7.  TRAINING SETUP AND CLASS-IMBALANCE HANDLING
# =================================================================
def fig_training():
    fig, ax = canvas((12.9, 4.0))

    ax.text(50, 94, "Three regularisers applied together - the reason validation "
                    "accuracy tracks above training accuracy",
            ha="center", fontsize=9.6, color=GREY, style="italic")

    cards = [
        ("Weighted\nRandom Sampler",
         "each mini-batch is drawn so that\nunder-represented classes appear\n"
         "in proportion to 1 / n_c", AMBER, SAND),
        ("Label Smoothing",
         "targets softened by eps = 0.1 so the\nnetwork is never driven to a\n"
         "saturated, over-confident output", GREEN, MOSS),
        ("Dropout   p = 0.5",
         "applied on all the dense layers\nof the classifier, for stability\n"
         "and to reduce overfitting", NAVY, STEEL),
    ]
    for i, (t, s, ec, fc) in enumerate(cards):
        x = 17.5 + i * 32.5
        ax.add_patch(FancyBboxPatch((x - 14.5, 42), 29, 38,
                     boxstyle="round,pad=0,rounding_size=1.8", fc=fc, ec=ec,
                     lw=1.6, zorder=1))
        ax.text(x, 71, t, ha="center", va="center", fontsize=11, color=ec,
                fontweight="bold", zorder=3, linespacing=1.3)
        ax.text(x, 53, s, ha="center", va="center", fontsize=8.2, color=INK,
                zorder=3, linespacing=1.6)

    ax.add_patch(FancyBboxPatch((3, 6), 94, 28,
                 boxstyle="round,pad=0,rounding_size=1.6", fc=MIST, ec=LINE,
                 lw=1.2, zorder=1))
    cfg = [("Backbone", "EfficientNet-B0\nImageNet-pretrained"),
           ("Image branch", "projection to 512\ndropout 0.4"),
           ("Env. branch", "6 dense layers\noutput 64"),
           ("Fusion", "concatenation\n576 dimensions"),
           ("Loss", "categorical\ncross-entropy"),
           ("Best epoch", "15\n99.65 % val. accuracy")]
    for i, (k, v) in enumerate(cfg):
        x = 11 + i * 15.6
        ax.text(x, 27, k.upper(), ha="center", fontsize=7.6, color=NAVY,
                fontweight="bold", zorder=3)
        ax.text(x, 16, v, ha="center", va="center", fontsize=8.4, color=INK,
                zorder=3, linespacing=1.45)
        if i:
            ax.plot([x - 7.8, x - 7.8], [10, 30], color=LINE, lw=1.0, zorder=2)
    ax.set_ylim(2, 100)
    save(fig, "arch_training.png")


if __name__ == "__main__":
    fig_system()
    fig_cnn_branch()
    fig_dnn_branch()
    fig_fusion()
    fig_three_models()
    fig_mimicry()
    fig_training()
