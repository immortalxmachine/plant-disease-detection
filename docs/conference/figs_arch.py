# -*- coding: utf-8 -*-
"""New architecture / concept diagrams for the conference deck."""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
from vstyle import *
import numpy as np
from matplotlib.patches import FancyBboxPatch, Circle, Ellipse, Rectangle


# =================================================================
# 1.  MAIN SYSTEM ARCHITECTURE  (late-fusion multimodal model)
# =================================================================
def fig_architecture():
    fig, ax = canvas(13.2, 5.9)

    yI, yE, yF = 74, 24, 49

    ax.add_patch(FancyBboxPatch((2, yI - 16), 62, 32,
                 boxstyle="round,pad=0,rounding_size=2", fc="#F4F9F5",
                 ec="none", zorder=0))
    ax.add_patch(FancyBboxPatch((2, yE - 16), 62, 32,
                 boxstyle="round,pad=0,rounding_size=2", fc="#FDF7EA",
                 ec="none", zorder=0))
    ax.text(3.5, yI + 13.2, "VISUAL  BRANCH", fontsize=8.5, color=FOREST,
            fontweight="bold", zorder=1)
    ax.text(3.5, yE + 13.2, "ENVIRONMENTAL  BRANCH", fontsize=8.5, color=AMBER,
            fontweight="bold", zorder=1)

    box(ax, 11, yI, 15, 17, "Leaf image",
        "224 x 224 x 3\nRGB, ImageNet norm", ec=FOREST, fc=PAPER)
    box(ax, 31, yI, 17, 17, "EfficientNet-B0",
        "ImageNet-pretrained\n7 MBConv stages\n4.01 M parameters",
        ec=FOREST, fc="#E8F2EA")
    box(ax, 51.5, yI, 15, 17, "Linear projection",
        "1280 -> 512, ReLU\nDropout 0.3", ec=FOREST, fc=PAPER)

    box(ax, 11, yE, 15, 17, "Environment",
        "temperature (C)\nrelative humidity (%)", ec=AMBER, fc=PAPER)
    box(ax, 31, yE, 17, 17, "Environmental MLP",
        "2 -> 64 -> 32\nBatchNorm + ReLU\n2,464 parameters",
        ec=AMBER, fc="#FBF0DA")
    box(ax, 51.5, yE, 15, 17, "Env embedding",
        "psi(e) in R-32", ec=AMBER, fc=PAPER)

    for y, c in ((yI, FOREST), (yE, AMBER)):
        arrow(ax, (18.7, y), (22.3, y), color=c)
        arrow(ax, (39.7, y), (43.8, y), color=c)

    ax.text(51.5, yI + 11.2, "phi(x) in R-512", fontsize=9, color=FOREST,
            ha="center", fontweight="bold")

    # concatenation node
    ax.add_patch(FancyBboxPatch((66.4, yF - 6.5), 6.4, 13,
                 boxstyle="round,pad=0,rounding_size=1.6", fc=SLATE,
                 ec="none", zorder=3))
    ax.text(69.6, yF, "concat", ha="center", va="center", fontsize=8.6,
            color=PAPER, fontweight="bold", rotation=90, zorder=4)

    arrow(ax, (59.2, yI), (66.0, yF + 5.0), color=FOREST, rad=-0.16)
    arrow(ax, (59.2, yE), (66.0, yF - 5.0), color=AMBER, rad=0.16)

    # fusion head
    ax.add_patch(FancyBboxPatch((74.0, yF - 16), 21, 32,
                 boxstyle="round,pad=0,rounding_size=2", fc="#EDF1F7",
                 ec=SLATE, lw=1.8, zorder=2))
    ax.text(84.5, yF + 11.6, "Fusion classifier", ha="center", va="center",
            fontsize=11.5, color=INK, fontweight="bold", zorder=3)
    ax.text(84.5, yF + 5.6, "[ phi ; psi ]  in R-544", ha="center", va="center",
            fontsize=9.4, color=SLATE, fontweight="bold", zorder=3)
    ax.text(84.5, yF - 3.6, "544 -> 256 -> 128 -> 9\nBatchNorm, ReLU, Dropout",
            ha="center", va="center", fontsize=9, color=GREY, zorder=3,
            linespacing=1.6)
    ax.text(84.5, yF - 12.0, "174,345 parameters", ha="center", va="center",
            fontsize=9, color=GREY, zorder=3)
    arrow(ax, (72.9, yF), (73.9, yF), color=SLATE, lw=2.0, ms=11)

    arrow(ax, (95.1, yF), (101.0, yF), color=SLATE, lw=2.0, ms=11)
    ax.text(98.0, yF + 7.5, "softmax\n9 classes", ha="center", va="center",
            fontsize=9, color=SLATE, fontweight="bold", linespacing=1.4)

    ax.text(52, 0.5,
            "Late (feature-level) fusion: each modality is encoded independently, "
            "then joined once, before a single shared decision head.",
            ha="center", fontsize=9.5, color=GREY, style="italic")
    ax.set_xlim(0, 104)
    ax.set_ylim(-4, 100)
    save(fig, "arch_fusion.png")


# =================================================================
# 2.  THREE MODELS FROM ONE DATASET   (the controlled comparison)
# =================================================================
def fig_three_models():
    fig, ax = canvas(12.8, 8.2)

    box(ax, 50, 96.5, 56, 6.4,
        "PlantifyDr subset  -  32,191 leaf images  -  9 classes",
        None, ec=INK, fc="#E9EEEA", fs=11.5)
    arrow(ax, (50, 93.1), (50, 91.7), color=INK)

    box(ax, 50, 88.5, 56, 5.8,
        "dataset.csv     image_path  |  temperature  |  humidity  |  label",
        None, ec=INK, fc=PAPER, fs=10.5, bold=False)
    arrow(ax, (50, 85.4), (50, 83.6), color=INK)

    box(ax, 50, 79.5, 56, 7.6,
        "Stratified 70 / 15 / 15 split   -   seed 42   -   written to disk",
        "22,533 train        4,829 validation        4,829 test",
        ec=INK, fc="#E9EEEA", fs=11, subfs=8.8)

    ax.plot([50, 50], [75.5, 72.4], color=INK, lw=1.8, zorder=1)
    ax.plot([17, 83], [72.4, 72.4], color=INK, lw=1.8, zorder=1)
    for x in (17, 50, 83):
        arrow(ax, (x, 72.4), (x, 69.3), color=INK)
    ax.text(50, 74.0, "identical rows, identical labels, identical split",
            ha="center", va="center", fontsize=9, color=GREY, style="italic",
            zorder=4, bbox=dict(facecolor=PAPER, edgecolor="none", pad=2.5))

    cols = [
        dict(x=17, name="MODEL A", title="Image-only CNN",
             ec=FOREST, wash="#F2F8F3",
             inp="Leaf image only",
             blocks=["EfficientNet-B0", "Linear  1280 -> 512",
                     "Classifier  512 -> 9"],
             p="4.66 M parameters", acc="99.42 %",
             role="baseline: what can pixels alone do?"),
        dict(x=50, name="MODEL B", title="Environment-only",
             ec=AMBER, wash="#FDF8EE",
             inp="(temperature, humidity) only",
             blocks=["Standardise 2 features",
                     "Multinomial logistic\nregression",
                     "Decision over 9 classes"],
             p="27 parameters", acc="58.89 %",
             role="probe: how much sits in the weather?"),
        dict(x=83, name="MODEL C", title="Multimodal fusion",
             ec=SLATE, wash="#EFF3F8",
             inp="Leaf image  +  (temp, humidity)",
             blocks=["EfficientNet-B0 -> 512",
                     "Env MLP  2 -> 64 -> 32",
                     "Concat 544 -> 256 -> 128 -> 9"],
             p="4.84 M parameters", acc="99.54 %",
             role="proposed: does the second modality pay?"),
    ]

    top, bot, w = 69.0, 13.0, 30.0
    for c in cols:
        x = c["x"]
        ax.add_patch(FancyBboxPatch((x - w / 2, bot), w, top - bot,
                     boxstyle="round,pad=0,rounding_size=2.2",
                     fc=c["wash"], ec=c["ec"], lw=1.8, zorder=1))
        ax.text(x, top - 3.6, c["name"], ha="center", fontsize=9,
                color=c["ec"], fontweight="bold", zorder=3)
        ax.text(x, top - 8.2, c["title"], ha="center", fontsize=13.5,
                color=INK, fontweight="bold", zorder=3)
        ax.text(x, top - 12.0, c["role"], ha="center", fontsize=8.6,
                color=GREY, style="italic", zorder=3)

        ax.text(x, top - 19.0, c["acc"], ha="center", va="center", fontsize=22,
                color=c["ec"], fontweight="bold", zorder=3)
        ax.text(x, top - 23.4, "test accuracy   -   " + c["p"], ha="center",
                va="center", fontsize=8.3, color=GREY, zorder=3)

        ax.plot([x - 11, x + 11], [top - 26.6, top - 26.6], color=c["ec"],
                lw=1.0, alpha=0.4, zorder=2)

        ax.add_patch(FancyBboxPatch((x - w / 2 + 2.4, top - 34.0), w - 4.8, 4.8,
                     boxstyle="round,pad=0,rounding_size=1.4",
                     fc=PAPER, ec=c["ec"], lw=1.3, zorder=2))
        ax.text(x, top - 31.6, c["inp"], ha="center", va="center", fontsize=8.6,
                color=INK, zorder=3)

        yb = top - 36.0
        for b in c["blocks"]:
            h = 6.2 if "\n" in b else 5.0
            ax.add_patch(FancyBboxPatch((x - w / 2 + 2.4, yb - h), w - 4.8, h,
                         boxstyle="round,pad=0,rounding_size=1.2",
                         fc=PAPER, ec=LINE, lw=1.1, zorder=2))
            ax.text(x, yb - h / 2, b, ha="center", va="center", fontsize=8.8,
                    color=INK, zorder=3, linespacing=1.25)
            arrow(ax, (x, yb - h), (x, yb - h - 1.7), color=c["ec"], lw=1.2, ms=7)
            yb = yb - h - 1.7

    for x, c in ((17, FOREST), (50, AMBER), (83, SLATE)):
        arrow(ax, (x, bot), (x, 9.6), color=c)
    ax.plot([17, 83], [9.6, 9.6], color=INK, lw=1.8, zorder=1)
    arrow(ax, (50, 9.6), (50, 7.6), color=INK)

    box(ax, 50, 3.2, 78, 8.0,
        "Scored on the SAME 4,829 test rows, in the same order  ->  a paired comparison",
        "McNemar test on the discordant pairs   |   10,000-sample bootstrap CI "
        "on the accuracy difference",
        ec=INK, fc="#E9EEEA", fs=11, subfs=8.8)

    ax.set_ylim(-2, 100)
    save(fig, "arch_three_models.png")


# =================================================================
# 3.  WHERE TO FUSE
# =================================================================
def fig_fusion_options():
    fig, ax = canvas(12.4, 4.3)
    panels = [
        ("Early fusion", "#FBEFEF", CLAY,
         ["Environment appended", "to the pixel tensor", "as extra channels"],
         "Rejected - two scalars are\nswamped by 150,528 pixels"),
        ("Late fusion  (used)", "#EFF3F8", SLATE,
         ["Each modality encoded", "separately, concatenated", "before one shared head"],
         "Chosen - the head can learn\ncross-modal interactions"),
        ("Decision fusion", "#FBEFEF", CLAY,
         ["Two independent classifiers,", "probabilities averaged", "or weighted"],
         "Rejected - cannot represent\n'wet AND cool AND lesion'"),
    ]
    for i, (t, wash, col, lines, verdict) in enumerate(panels):
        x = 17.5 + i * 32.5
        ax.add_patch(FancyBboxPatch((x - 15, 20), 30, 68,
                     boxstyle="round,pad=0,rounding_size=2.2",
                     fc=wash, ec=col, lw=2.4 if i == 1 else 1.3, zorder=1))
        ax.text(x, 80, t, ha="center", fontsize=13, color=col, fontweight="bold")
        ax.text(x, 61, "\n".join(lines), ha="center", va="center", fontsize=9.8,
                color=INK, linespacing=1.7)
        ax.plot([x - 11, x + 11], [45, 45], color=col, lw=1.0, alpha=0.45)
        ax.text(x, 33, verdict, ha="center", va="center", fontsize=9.5,
                color=col, linespacing=1.6, fontweight="bold")
    ax.text(50, 8, "The fusion point is a design decision with a testable consequence, "
                   "not an implementation detail.",
            ha="center", fontsize=10, color=GREY, style="italic")
    save(fig, "arch_fusion_options.png")


# =================================================================
# 4.  DATA PIPELINE
# =================================================================
def fig_pipeline():
    fig, ax = canvas(13.0, 3.2)
    steps = [
        ("Raw corpus", "9 PlantifyDr\nclass folders", FOREST),
        ("Env synthesis", "N(mu_c, sigma_c)\nper class", AMBER),
        ("dataset.csv", "32,191 rows\npath|temp|hum|label", INK),
        ("Stratified split", "70 / 15 / 15\nseed 42, on disk", INK),
        ("Augment (train)", "flip, rotate 20 deg,\njitter, resized crop", FOREST),
        ("Batched tensors", "image [B,3,224,224]\nenv [B,2] scaled", SLATE),
    ]
    n = len(steps)
    span = 100.0 / n
    for i, (t, s, c) in enumerate(steps):
        x = span / 2 + i * span
        w = span - 3.4
        box(ax, x, 62, w, 50, t, s, ec=c, fc=PAPER, fs=10.5, subfs=8.0)
        ax.text(x - w / 2 + 1.8, 62 + 21.5, str(i + 1), fontsize=9,
                color=c, fontweight="bold", ha="left", va="center", zorder=4)
        if i < n - 1:
            arrow(ax, (x + w / 2, 62), (x + span - w / 2, 62), color=GREY)
    ax.text(50, 18, "Environment is generated once from the label and then frozen - "
                    "every model and every ablation sees the same values.",
            ha="center", fontsize=9.8, color=GREY, style="italic")
    ax.set_ylim(10, 95)
    save(fig, "arch_pipeline.png")


# =================================================================
# 5.  TWO-PHASE TRAINING
# =================================================================
def fig_training():
    fig, ax = canvas(12.4, 4.4)
    ax.add_patch(FancyBboxPatch((4, 42), 40, 40,
                 boxstyle="round,pad=0,rounding_size=2", fc="#F2F8F3",
                 ec=FOREST, lw=1.6, zorder=1))
    ax.add_patch(FancyBboxPatch((52, 42), 44, 40,
                 boxstyle="round,pad=0,rounding_size=2", fc="#EFF3F8",
                 ec=SLATE, lw=1.6, zorder=1))
    ax.text(24, 75, "PHASE 1   -   epochs 1-5", ha="center", fontsize=11.5,
            color=FOREST, fontweight="bold")
    ax.text(74, 75, "PHASE 2   -   epochs 6-30", ha="center", fontsize=11.5,
            color=SLATE, fontweight="bold")
    ax.text(24, 61, "Backbone FROZEN\nhead + env branch only\nLR = 1e-4",
            ha="center", va="center", fontsize=10.2, color=INK, linespacing=1.7)
    ax.text(74, 61, "Full fine-tune, discriminative LRs\nbackbone 1e-5  |  head 1e-4\n"
                    "ReduceLROnPlateau, early stop (patience 7)",
            ha="center", va="center", fontsize=10.2, color=INK, linespacing=1.7)
    ax.text(24, 48, "stops the random head from\nwrecking pretrained filters",
            ha="center", va="center", fontsize=8.8, color=GREY, style="italic",
            linespacing=1.4)
    ax.text(74, 48, "best checkpoint = epoch 15,\n99.65 % validation accuracy",
            ha="center", va="center", fontsize=8.8, color=GREY, style="italic",
            linespacing=1.4)
    arrow(ax, (44.6, 62), (51.4, 62), color=INK, lw=2.2, ms=12)

    ax.text(50, 30, "Loss  =  class-weighted, label-smoothed cross-entropy    "
                    "( eps = 0.1,   w_c proportional to 1 / n_c )",
            ha="center", fontsize=10.5, color=INK)
    ax.text(50, 21, "AdamW, weight decay 1e-4   |   batch 32   |   "
                    "seed 42 across Python, NumPy and PyTorch",
            ha="center", fontsize=9.6, color=GREY)
    ax.text(50, 9, "The test partition is read exactly once, after model selection "
                   "is complete.",
            ha="center", fontsize=10.2, color=CLAY, fontweight="bold")
    ax.set_ylim(4, 92)
    save(fig, "arch_training.png")


# =================================================================
# 6.  THE MIMICRY PROBLEM
# =================================================================
def fig_mimicry():
    fig, ax = canvas(12.4, 4.6)
    rng = np.random.default_rng(7)

    ax.text(25, 95, "In pixel space", ha="center", fontsize=12.5,
            color=INK, fontweight="bold")
    ax.text(75, 95, "In environmental space", ha="center", fontsize=12.5,
            color=INK, fontweight="bold")

    def blob(cx, cy, sx, sy, col, n=120, rot=0):
        a = rng.normal(0, sx, n)
        b = rng.normal(0, sy, n)
        th = np.deg2rad(rot)
        X = cx + a * np.cos(th) - b * np.sin(th)
        Y = cy + a * np.sin(th) + b * np.cos(th)
        ax.scatter(X, Y, s=9, color=col, alpha=0.5, edgecolors="none", zorder=2)

    blob(23, 52, 6.5, 9, CLAY, rot=20)
    blob(28, 57, 6.5, 9, "#D98324", rot=20)
    ax.add_patch(Ellipse((25.5, 54.5), 30, 34, angle=20, fill=False,
                         ec=GREY, lw=1.4, ls="--", zorder=3))
    ax.text(25.5, 24, "potato late blight  and\ntomato late blight overlap",
            ha="center", fontsize=9.6, color=GREY, linespacing=1.5)
    ax.text(25.5, 11, "same pathogen (Phytophthora infestans),\nsame lesion morphology",
            ha="center", fontsize=9, color=CLAY, style="italic", linespacing=1.5)

    blob(66, 64, 5.5, 7, CLAY)
    blob(85, 42, 5.5, 7, "#D98324")
    ax.add_patch(Ellipse((66, 64), 26, 32, fill=False, ec=CLAY, lw=1.4,
                         ls="--", zorder=3))
    ax.add_patch(Ellipse((85, 42), 26, 32, fill=False, ec="#D98324", lw=1.4,
                         ls="--", zorder=3))
    ax.text(64, 84, "potato:  15 C / 90 % RH", ha="center", fontsize=9,
            color=CLAY, fontweight="bold")
    ax.text(87, 22, "tomato:  18 C / 95 % RH", ha="center", fontsize=9,
            color="#D98324", fontweight="bold")
    ax.text(75, 10, "different host, different documented optimum",
            ha="center", fontsize=9.6, color=GREY)
    ax.text(75, 3, "a separable axis the pixels do not have",
            ha="center", fontsize=9.6, color=SLATE, fontweight="bold")

    ax.plot([50, 50], [4, 92], color=LINE, lw=1.2)
    ax.set_xlim(4, 100)
    ax.set_ylim(0, 100)
    save(fig, "concept_mimicry.png")


# =================================================================
# 7.  SHORTCUT LEARNING
# =================================================================
def fig_shortcut():
    fig, ax = canvas(12.4, 5.0)
    box(ax, 13, 70, 24, 22, "Two routes\nto the label",
        "the optimiser takes\nwhichever is cheaper", ec=INK, fc="#E9EEEA", fs=11)
    box(ax, 47, 87, 32, 17, "Pixels: lesion morphology",
        "expensive - the backbone\nmust specialise",
        ec=FOREST, fc=PAPER, fs=10.5, subfs=8.6)
    box(ax, 47, 55, 32, 17, "Environment: two scalars",
        "cheap - almost linearly\ndecodable from the label",
        ec=AMBER, fc="#FBF0DA", fs=10.5, subfs=8.6)
    arrow(ax, (25.2, 74), (30.9, 85), color=FOREST, rad=-0.12)
    arrow(ax, (25.2, 66), (30.9, 57), color=AMBER, rad=0.12, lw=2.8)

    box(ax, 81, 71, 28, 32, "Consequence",
        "remove the environment and\nthe fusion model scores 93.93 %\n\n"
        "the image-only baseline scores\n99.42 % on the very same rows",
        ec=CLAY, fc="#FBEFEF", fs=11.5, subfs=8.8)
    arrow(ax, (63.2, 58), (68.0, 66), color=AMBER, rad=-0.12)

    ax.text(50, 36, "Diagnosis: shortcut learning. The environmental branch does not sit "
                    "on top of a fully-trained image branch -",
            ha="center", fontsize=10.6, color=INK)
    ax.text(50, 29, "it partially substitutes for one. That is why the end-to-end gain "
                    "over the baseline is small.",
            ha="center", fontsize=10.6, color=INK)
    ax.add_patch(FancyBboxPatch((7, 8), 86, 13,
                 boxstyle="round,pad=0,rounding_size=2", fc="#F2F8F3",
                 ec=FOREST, lw=1.8, zorder=1))
    ax.text(50, 14.5, "Fix: environmental dropout - randomly zero the env input during "
                      "training, forcing the image branch to stay competent alone.",
            ha="center", va="center", fontsize=10.4, color=FOREST, fontweight="bold")
    ax.set_ylim(4, 100)
    save(fig, "concept_shortcut.png")


if __name__ == "__main__":
    fig_architecture()
    fig_three_models()
    fig_fusion_options()
    fig_pipeline()
    fig_training()
    fig_mimicry()
    fig_shortcut()
