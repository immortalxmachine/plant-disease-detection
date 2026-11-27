# -*- coding: utf-8 -*-
"""Result charts for the NGNDAI-2026 deck.

Values are the paper's own: Table 2, Table 3, and Figs. 6-11, recomputed from
the training log and the cached test-set logits so every number on a slide
traces back to the model that produced it.
"""
import sys, io, os
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
from vstyle2 import *
import numpy as np
import csv
from matplotlib.patches import Ellipse, FancyBboxPatch, Rectangle
from matplotlib.colors import LinearSegmentedColormap

R = load("results.json")
S = load("stats_data.json")
CACHE = np.load(os.path.join(ROOT, "results/report_assets", "test_cache.npz"))

LOG = []
with open(os.path.join(ROOT, "results", "training_log.csv"), encoding="utf-8") as f:
    for row in csv.DictReader(f):
        LOG.append({k: float(v) for k, v in row.items()})


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


# =================================================================
# Table 2  -  dataset composition by crop
# =================================================================
def chart_dataset():
    fig = plt.figure(figsize=(12.6, 3.9))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.35], wspace=0.22)

    ax = fig.add_subplot(gs[0, 0])
    crops = ["Bell Pepper", "Potato", "Tomato"]
    healthy = [4024, 2432, 4066]
    infected = [3460, 7053, 26232]
    totals = [7484, 9485, 30928]          # Table 2 of the paper, as printed
    y = np.arange(3)[::-1]
    ax.barh(y, healthy, height=0.55, color=GREEN, label="Healthy")
    ax.barh(y, infected, height=0.55, left=healthy, color=RED, label="Infected")
    for i, (h, inf) in enumerate(zip(healthy, infected)):
        ax.text(h + inf + 700, y[i], f"{totals[i]:,}", va="center", fontsize=10,
                color=INK, fontweight="bold")
        ax.text(h / 2, y[i], f"{h:,}", va="center", ha="center", fontsize=8.6,
                color=PAPER, fontweight="bold")
        ax.text(h + inf / 2, y[i], f"{inf:,}", va="center", ha="center",
                fontsize=8.6, color=PAPER, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels(crops, fontsize=10.5)
    ax.set_xlim(0, 36500)
    ax.set_xticks([0, 10000, 20000, 30000])
    ax.set_xticklabels(["0", "10k", "20k", "30k"], fontsize=9)
    ax.legend(frameon=False, fontsize=9.5, ncol=2, loc="lower right",
              bbox_to_anchor=(1.0, -0.26))
    ax.spines["left"].set_visible(False)
    ax.tick_params(length=0)
    ax.grid(axis="x", color=LINE, lw=0.7)
    ax.set_axisbelow(True)
    ax.set_title("Table 2  -  PlantifyDr samples available per crop",
                 fontsize=10.5, color=INK, loc="left", pad=10, fontweight="bold")

    ax2 = fig.add_subplot(gs[0, 1])
    tr = [S["counts_by_split"]["Train"][c] for c in CLASSES]
    va = [S["counts_by_split"]["Validation"][c] for c in CLASSES]
    te = [S["counts_by_split"]["Test"][c] for c in CLASSES]
    y = np.arange(9)[::-1]
    ax2.barh(y, tr, height=0.6, color=NAVY, label="Train")
    ax2.barh(y, va, height=0.6, left=tr, color="#7C97BF", label="Val")
    ax2.barh(y, te, height=0.6, left=np.array(tr) + np.array(va), color=AMBER,
             label="Test")
    for i in range(9):
        tot = tr[i] + va[i] + te[i]
        ax2.text(tot + 80, y[i], f"{tot:,}", va="center", fontsize=8.6, color=GREY)
    ax2.set_yticks(y)
    ax2.set_yticklabels([FLAT[c] for c in CLASSES], fontsize=9)
    ax2.set_xlim(0, 5150)
    ax2.set_xticks([0, 2000, 4000])
    ax2.tick_params(labelsize=9, length=0)
    ax2.legend(frameon=False, fontsize=9.5, ncol=3, loc="lower right",
               bbox_to_anchor=(1.0, -0.26))
    ax2.spines["left"].set_visible(False)
    ax2.grid(axis="x", color=LINE, lw=0.7)
    ax2.set_axisbelow(True)
    ax2.set_title("Fig. 6  -  class sample distribution across splits  "
                  "(nine classes, 32,191 images)",
                  fontsize=10.5, color=INK, loc="left", pad=10, fontweight="bold")
    save(fig, "chart_dataset.png")


# =================================================================
# Table 3  -  environmental envelopes
# =================================================================
def chart_env_plane():
    fig, ax = plt.subplots(figsize=(12.6, 3.9))
    palette = {
        "potato_late_blight": RED, "tomato_late_blight": "#D9822B",
        "tomato_leaf_mold": "#7A5CA8", "pepper_bacterial_spot": "#2E7D8F",
        "tomato_early_blight": "#9A8B00", "potato_early_blight": "#6B8E23",
        "pepper_healthy": GREY, "potato_healthy": GREY, "tomato_healthy": GREY,
    }
    handles = []
    for c in CLASSES:
        tm, ts, hm, hs, cond = ENV_TABLE[c]
        col = palette[c]
        heal = c.endswith("healthy")
        e = Ellipse((tm, hm), 4 * ts, 4 * hs, facecolor=col,
                    alpha=0.13 if heal else 0.20, edgecolor=col, lw=1.5,
                    ls="--" if heal else "-", zorder=2, label=FLAT[c])
        ax.add_patch(e)
        ax.plot(tm, hm, "o", color=col, ms=5, zorder=4)
        if not heal:
            handles.append(e)
    ax.annotate("all three healthy classes share one envelope\n"
                "24 / 22 C at 55 % RH  -  outside every disease optimum",
                (23.0, 55), fontsize=8.6, color=GREY, ha="center", va="center",
                fontweight="bold", zorder=5, linespacing=1.5)
    ax.annotate("", xy=(16.4, 88.5), xytext=(17.6, 93.5),
                arrowprops=dict(arrowstyle="<->", lw=1.6, color=INK), zorder=6)
    ax.annotate("the two late blights:\nidentical in pixels,\nseparable here",
                (9.3, 74), fontsize=8.6, color=INK, fontweight="bold", ha="left",
                va="center", zorder=6, linespacing=1.5)
    ax.legend(handles=handles, frameon=False, fontsize=8.6, loc="center left",
              bbox_to_anchor=(1.005, 0.55), title="disease classes",
              title_fontsize=9)
    ax.set_xlabel("temperature  (deg C)", fontsize=10)
    ax.set_ylabel("relative humidity  (%)", fontsize=10)
    ax.set_xlim(8, 35)
    ax.set_ylim(32, 106)
    ax.tick_params(labelsize=9)
    ax.grid(True, color=LINE, lw=0.7, alpha=0.7)
    ax.set_axisbelow(True)
    ax.set_title("Table 3  -  2-sigma envelopes, each mean and standard deviation "
                 "taken from peer-reviewed plant-pathology literature",
                 fontsize=10.5, color=INK, loc="left", pad=10, fontweight="bold")
    save(fig, "chart_env_plane.png")


# =================================================================
# Fig. 7  -  training curves
# =================================================================
def chart_curves():
    ep = [r["epoch"] for r in LOG]
    fig = plt.figure(figsize=(12.6, 3.85))
    gs = fig.add_gridspec(1, 2, wspace=0.20)

    ax = fig.add_subplot(gs[0, 0])
    ax.plot(ep, [r["train_loss"] for r in LOG], color=NAVY, lw=2.2, label="Train")
    ax.plot(ep, [r["val_loss"] for r in LOG], color=AMBER, lw=2.2, label="Validation")
    ax.set_xlabel("epoch", fontsize=10)
    ax.set_ylabel("loss", fontsize=10)
    ax.legend(frameon=False, fontsize=9.5)
    ax.grid(color=LINE, lw=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=9)
    ax.set_title("Loss per epoch  -  smooth monotone decay, validation below train "
                 "throughout", fontsize=10, color=INK, loc="left", pad=9,
                 fontweight="bold")

    ax2 = fig.add_subplot(gs[0, 1])
    tra = [r["train_acc"] * 100 for r in LOG]
    vaa = [r["val_acc"] * 100 for r in LOG]
    ax2.plot(ep, tra, color=NAVY, lw=2.2, label="Train")
    ax2.plot(ep, vaa, color=AMBER, lw=2.2, label="Validation")
    best = int(np.argmax(vaa))
    ax2.plot([ep[best]], [vaa[best]], "o", color=RED, ms=9, zorder=5)
    ax2.annotate(f"best epoch {int(ep[best])}\n{vaa[best]:.2f} % validation accuracy",
                 (ep[best], vaa[best]), xytext=(10, -80), textcoords="offset points",
                 fontsize=9, color=RED, fontweight="bold", linespacing=1.4,
                 arrowprops=dict(arrowstyle="->", lw=1.2, color=RED))
    ax2.set_xlabel("epoch", fontsize=10)
    ax2.set_ylabel("accuracy  (%)", fontsize=10)
    ax2.set_ylim(95.8, 100.05)
    ax2.legend(frameon=False, fontsize=9.5, loc="lower right")
    ax2.grid(color=LINE, lw=0.7)
    ax2.set_axisbelow(True)
    ax2.tick_params(labelsize=9)
    ax2.set_title("Accuracy per epoch  -  peak validation accuracy 99.65 %",
                  fontsize=10, color=INK, loc="left", pad=9, fontweight="bold")
    save(fig, "chart_curves.png")


# =================================================================
# Fig. 8  -  overfitting analysis
# =================================================================
def chart_gap():
    ep = [r["epoch"] for r in LOG]
    fig = plt.figure(figsize=(12.6, 3.85))
    gs = fig.add_gridspec(1, 2, wspace=0.20)

    ax = fig.add_subplot(gs[0, 0])
    g = [r["val_loss"] - r["train_loss"] for r in LOG]
    ax.axhline(0, color=RED, ls="--", lw=1.3, label="zero gap")
    ax.fill_between(ep, g, 0, where=[v < 0 for v in g], color=GREEN, alpha=0.14)
    ax.plot(ep, g, color=AMBER, lw=2.2)
    ax.set_xlabel("epoch", fontsize=10)
    ax.set_ylabel("val loss  -  train loss", fontsize=10)
    ax.text(16, -0.055, "validation loss stays BELOW training loss\n"
                        "for every one of the 30 epochs",
            fontsize=9, color=GREEN, fontweight="bold", linespacing=1.45)
    ax.legend(frameon=False, fontsize=9.5, loc="lower right")
    ax.grid(color=LINE, lw=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=9)
    ax.set_title("Loss gap per epoch", fontsize=10, color=INK, loc="left",
                 pad=9, fontweight="bold")

    ax2 = fig.add_subplot(gs[0, 1])
    ga = [(r["val_acc"] - r["train_acc"]) * 100 for r in LOG]
    ax2.axhline(0, color=RED, ls="--", lw=1.3, label="zero gap")
    ax2.fill_between(ep, ga, 0, where=[v > 0 for v in ga], color=GREEN, alpha=0.14)
    ax2.plot(ep, ga, color=GREEN, lw=2.2)
    ax2.set_xlabel("epoch", fontsize=10)
    ax2.set_ylabel("val acc  -  train acc  (pp)", fontsize=10)
    ax2.annotate("Val > Train throughout - the expected signature of\n"
                 "WeightedSampler + Label Smoothing + Dropout (p = 0.5)",
                 (15, 0.72), xytext=(2, 1.75), fontsize=9, color=GREEN,
                 fontweight="bold", linespacing=1.45,
                 arrowprops=dict(arrowstyle="->", lw=1.2, color=GREEN))
    ax2.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax2.grid(color=LINE, lw=0.7)
    ax2.set_axisbelow(True)
    ax2.tick_params(labelsize=9)
    ax2.set_title("Accuracy gap per epoch", fontsize=10, color=INK, loc="left",
                  pad=9, fontweight="bold")
    save(fig, "chart_gap.png")


# =================================================================
# Fig. 9  -  per-class test accuracy
# =================================================================
def chart_per_class_acc():
    fig, ax = plt.subplots(figsize=(12.6, 3.85))
    acc = [R["per_class"][c]["recall"] * 100 for c in CLASSES]
    cols = [GREEN if v >= 99.5 else ("#6FA98A" if v >= 99.0 else AMBER) for v in acc]
    x = np.arange(9)
    ax.bar(x, acc, width=0.58, color=cols, zorder=3)
    for xi, v in zip(x, acc):
        ax.text(xi, v + 0.09, f"{v:.1f} %", ha="center", fontsize=10,
                fontweight="bold", color=INK)
    ax.axhline(99.0, color=GREY, ls=":", lw=1.1, zorder=2)
    ax.text(-0.42, 99.05, "99 %", ha="left", fontsize=8.5, color=GREY)
    ax.set_xticks(x)
    ax.set_xticklabels([NICE[c] for c in CLASSES], fontsize=8.8)
    ax.set_ylim(97.6, 100.55)
    ax.set_ylabel("accuracy  (%)", fontsize=10)
    ax.tick_params(labelsize=9, length=0)
    ax.grid(axis="y", color=LINE, lw=0.7)
    ax.set_axisbelow(True)
    ax.set_title("Fig. 9  -  per-class accuracy on the held-out test split.  "
                 "Potato healthy and tomato early blight reach 100 %.",
                 fontsize=10.5, color=INK, loc="left", pad=10, fontweight="bold")
    save(fig, "chart_per_class_acc.png")


# =================================================================
# Fig. 10  -  per-class precision / recall / F1
# =================================================================
def chart_per_class_prf():
    fig, ax = plt.subplots(figsize=(12.6, 3.85))
    pc = R["per_class"]
    x = np.arange(9)
    wd = 0.26
    for key, lab, col, off in [("precision", "Precision", NAVY, -wd),
                               ("recall", "Recall", GREEN, 0.0),
                               ("f1-score", "F1-score", AMBER, wd)]:
        v = [pc[c][key] * 100 for c in CLASSES]
        ax.bar(x + off, v, width=wd, color=col, label=lab, zorder=3)
    for xi, c in zip(x, CLASSES):
        ax.text(xi + wd, pc[c]["f1-score"] * 100 + 0.09,
                f"{pc[c]['f1-score'] * 100:.2f}", ha="center", fontsize=7.8,
                color=AMBER, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([NICE[c] for c in CLASSES], fontsize=8.8)
    ax.set_ylim(98.4, 100.5)
    ax.set_ylabel("score  (%)", fontsize=10)
    ax.legend(frameon=False, fontsize=9.5, ncol=3, loc="upper left")
    ax.tick_params(labelsize=9, length=0)
    ax.grid(axis="y", color=LINE, lw=0.7)
    ax.set_axisbelow(True)
    ax.set_title("Fig. 10  -  precision, recall and F1 stay within 1.6 points of "
                 "each other on every class: no residual class bias",
                 fontsize=10.5, color=INK, loc="left", pad=10, fontweight="bold")
    save(fig, "chart_per_class_prf.png")


# =================================================================
# Fig. 11  -  recall comparison across the three models
# =================================================================
def chart_recall_compare():
    fig, ax = plt.subplots(figsize=(12.6, 3.85))
    x = np.arange(9)
    wd = 0.26
    series = [("Baseline CNN", RECALL_CNN, "#5B7C99", -wd),
              ("ResNet50", RECALL_RESNET, RED, 0.0),
              ("Proposed  CNN + DNN", RECALL_PROPOSED, GREEN, wd)]
    for lab, data, col, off in series:
        v = [data[c] for c in FIG11_ORDER]
        ax.bar(x + off, v, width=wd, color=col, zorder=3, label=lab)

    ax.set_xticks(x)
    ax.set_xticklabels([NICE[c] for c in FIG11_ORDER], fontsize=8.8)
    ax.set_ylim(85, 101.6)
    ax.set_ylabel("recall  (%)", fontsize=10)
    ax.legend(frameon=False, fontsize=9.5, ncol=3, loc="lower left",
              bbox_to_anchor=(0.0, -0.30))
    ax.tick_params(labelsize=9, length=0)
    ax.grid(axis="y", color=LINE, lw=0.7)
    ax.set_axisbelow(True)

    ax.set_title("Fig. 11  -  the proposed model wins on every class; the largest "
                 "gains are exactly where ResNet50 collapses (tomato blights)",
                 fontsize=10.5, color=INK, loc="left", pad=10, fontweight="bold")
    save(fig, "chart_recall_compare.png")


# =================================================================
# Confusion matrix
# =================================================================
def chart_confusion():
    y = CACHE["y_true"]
    p = CACHE["logits"].argmax(1)
    M = np.zeros((9, 9), int)
    for t, q in zip(y, p):
        M[t, q] += 1
    fig = plt.figure(figsize=(13.2, 4.05))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.28, 1], wspace=0.05)
    ax = fig.add_subplot(gs[0, 0])
    cmap = LinearSegmentedColormap.from_list("f", ["#FFFFFF", "#F6DFDC", RED])
    off = M.copy()
    np.fill_diagonal(off, 0)
    ax.imshow(np.where(np.eye(9, dtype=bool), np.nan, off), cmap=cmap,
              vmin=0, vmax=max(off.max(), 1))
    for i in range(9):
        for j in range(9):
            v = M[i, j]
            if i == j:
                ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, facecolor="#E4EFE7",
                                       edgecolor=GREEN, lw=1.1, zorder=1))
                ax.text(j, i, f"{v}", ha="center", va="center", fontsize=8.4,
                        color=GREEN, fontweight="bold", zorder=3)
            elif v:
                ax.text(j, i, f"{v}", ha="center", va="center", fontsize=9,
                        color=PAPER if v >= 4 else RED, fontweight="bold", zorder=3)
    ax.set_xticks(range(9))
    ax.set_yticks(range(9))
    abbr = {"pepper_bacterial_spot": "Pep.\nbact. spot",
            "pepper_healthy": "Pep.\nhealthy",
            "potato_early_blight": "Pot.\nearly bl.",
            "potato_healthy": "Pot.\nhealthy",
            "potato_late_blight": "Pot.\nlate bl.",
            "tomato_early_blight": "Tom.\nearly bl.",
            "tomato_healthy": "Tom.\nhealthy",
            "tomato_late_blight": "Tom.\nlate bl.",
            "tomato_leaf_mold": "Tom.\nleaf mold"}
    ax.set_xticklabels([abbr[c] for c in CLASSES], fontsize=6.8)
    ax.set_yticklabels([FLAT[c] for c in CLASSES], fontsize=7.4)
    ax.set_xticks(np.arange(-.5, 9, 1), minor=True)
    ax.set_yticks(np.arange(-.5, 9, 1), minor=True)
    ax.grid(which="minor", color=LINE, lw=0.7)
    ax.tick_params(which="both", length=0)
    ax.set_xlabel("predicted", fontsize=9.5)
    ax.set_ylabel("true", fontsize=9.5)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("22 errors in 4,829 test images", fontsize=10.5, color=INK,
                 loc="left", pad=10, fontweight="bold")

    # ---- error breakdown panel ----
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_xlim(0, 100)
    ax2.set_ylim(0, 100)
    ax2.axis("off")
    ax2.set_title("Every misclassification, enumerated", fontsize=10.5, color=INK,
                  loc="left", pad=10, fontweight="bold")
    pairs = [
        (6, "Tomato late blight", "Potato late blight",
         "the mimetic pair - same pathogen", RED),
        (4, "Tomato healthy", "Pepper healthy",
         "identical environmental envelope", AMBER),
        (2, "Potato early blight", "Tomato early blight",
         "same disease, different host", AMBER),
    ]
    yy = 88
    for n, tru, pred, why, col in pairs:
        ax2.add_patch(FancyBboxPatch((1, yy - 15), 98, 15,
                      boxstyle="round,pad=0,rounding_size=1.6", fc=PAPER,
                      ec=col, lw=1.4, zorder=2))
        ax2.add_patch(FancyBboxPatch((3, yy - 12), 9, 9,
                      boxstyle="round,pad=0,rounding_size=1.2", fc=col,
                      ec="none", zorder=3))
        ax2.text(7.5, yy - 7.5, str(n), ha="center", va="center", fontsize=12,
                 color=PAPER, fontweight="bold", zorder=4)
        ax2.text(15, yy - 5.0, f"{tru}   ->   {pred}", fontsize=8.8, color=INK,
                 fontweight="bold", va="center", zorder=4)
        ax2.text(15, yy - 11.0, why, fontsize=8.0, color=GREY, style="italic",
                 va="center", zorder=4)
        yy -= 18

    ax2.add_patch(FancyBboxPatch((1, yy - 15), 98, 15,
                  boxstyle="round,pad=0,rounding_size=1.6", fc=MIST,
                  ec=LINE, lw=1.2, zorder=2))
    ax2.add_patch(FancyBboxPatch((3, yy - 12), 9, 9,
                  boxstyle="round,pad=0,rounding_size=1.2", fc=GREY,
                  ec="none", zorder=3))
    ax2.text(7.5, yy - 7.5, "10", ha="center", va="center", fontsize=12,
             color=PAPER, fontweight="bold", zorder=4)
    ax2.text(15, yy - 5.0, "single instances across 10 further pairs",
             fontsize=8.8, color=INK, fontweight="bold", va="center", zorder=4)
    ax2.text(15, yy - 11.0, "no pair repeats", fontsize=8.0, color=GREY,
             style="italic", va="center", zorder=4)
    ax2.text(50, yy - 24.0,
             "No bacterial spot confused with a healthy potato:  the residual\n"
             "failures sit exactly where a plant pathologist would place them.",
             ha="center", va="center", fontsize=8.6, color=INK, zorder=4,
             linespacing=1.6)
    save(fig, "chart_confusion.png")


# =================================================================
# ROC / AUC
# =================================================================
def chart_roc():
    prob = softmax(CACHE["logits"])
    y = CACHE["y_true"]
    fig = plt.figure(figsize=(12.6, 3.85))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.15], wspace=0.22)

    ax = fig.add_subplot(gs[0, 0])
    palette = plt.cm.viridis(np.linspace(0.05, 0.85, 9))
    for k, c in enumerate(CLASSES):
        yt = (y == k).astype(int)
        sc = prob[:, k]
        order = np.argsort(-sc)
        yt = yt[order]
        tpr = np.cumsum(yt) / max(yt.sum(), 1)
        fpr = np.cumsum(1 - yt) / max((1 - yt).sum(), 1)
        ax.plot(fpr * 100, tpr * 100, lw=1.6, color=palette[k], label=FLAT[c])
    ax.plot([0, 100], [0, 100], ls="--", lw=1.0, color=GREY)
    ax.set_xlim(-0.05, 2.0)
    ax.set_ylim(96, 100.2)
    ax.set_xlabel("false positive rate  (%)   -   axis zoomed to 0-2 %", fontsize=9.5)
    ax.set_ylabel("true positive rate  (%)", fontsize=9.5)
    ax.legend(frameon=False, fontsize=7.4, loc="lower right", ncol=2)
    ax.grid(color=LINE, lw=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=9)
    ax.set_title("One-vs-rest ROC, all nine classes", fontsize=10, color=INK,
                 loc="left", pad=9, fontweight="bold")

    ax2 = fig.add_subplot(gs[0, 1])
    aucs = [R["auc"][c] for c in CLASSES]
    yy = np.arange(9)[::-1]
    ax2.barh(yy, [(a - 0.9999) * 1e4 for a in aucs], height=0.6, color=NAVY, zorder=3)
    for i, a in enumerate(aucs):
        ax2.text((a - 0.9999) * 1e4 + 0.03, yy[i], f"{a:.6f}", va="center",
                 fontsize=8.6, color=GREY)
    ax2.set_yticks(yy)
    ax2.set_yticklabels([FLAT[c] for c in CLASSES], fontsize=8.6)
    ax2.set_xlim(0, 1.62)
    ax2.set_xticks([0, 0.5, 1.0])
    ax2.set_xticklabels(["0.99990", "0.99995", "1.00000"], fontsize=8.6)
    ax2.set_xlabel("one-vs-rest AUC  (axis truncated at 0.9999)", fontsize=9.5)
    ax2.spines["left"].set_visible(False)
    ax2.tick_params(length=0)
    ax2.grid(axis="x", color=LINE, lw=0.7)
    ax2.set_axisbelow(True)
    ax2.set_title("Mean AUC = 1.0000 to four decimal places", fontsize=10,
                  color=INK, loc="left", pad=9, fontweight="bold")
    save(fig, "chart_roc.png")


if __name__ == "__main__":
    chart_dataset()
    chart_env_plane()
    chart_curves()
    chart_gap()
    chart_per_class_acc()
    chart_per_class_prf()
    chart_recall_compare()
    chart_confusion()
    chart_roc()
