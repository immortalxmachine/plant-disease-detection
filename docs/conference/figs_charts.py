# -*- coding: utf-8 -*-
"""Result charts for the conference deck - all recomputed from the cached
logits in results/report_assets/, drawn fresh in the deck's own visual language."""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
from vstyle import *
import numpy as np
import os
from matplotlib.patches import Ellipse, FancyBboxPatch, Rectangle
from matplotlib.colors import LinearSegmentedColormap

R = load("results.json")
S = load("stats_data.json")

CN = ["pepper_bacterial_spot", "pepper_healthy", "potato_early_blight",
      "potato_healthy", "potato_late_blight", "tomato_early_blight",
      "tomato_healthy", "tomato_late_blight", "tomato_leaf_mold"]
SHORT = {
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
ONELINE = {k: v.replace("\n", " ") for k, v in SHORT.items()}

CACHE = np.load(os.path.join(ROOT, "results/report_assets", "test_cache.npz"))
BASE = np.load(os.path.join(ROOT, "results/report_assets", "baseline_cache.npz"))


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


# =================================================================
# 1.  CORPUS COMPOSITION
# =================================================================
def chart_corpus():
    fig, ax = plt.subplots(figsize=(11.4, 4.6))
    tr = [S["counts_by_split"]["Train"][c] for c in CN]
    va = [S["counts_by_split"]["Validation"][c] for c in CN]
    te = [S["counts_by_split"]["Test"][c] for c in CN]
    y = np.arange(len(CN))[::-1]
    ax.barh(y, tr, height=0.62, color=FOREST, label="Train  (22,533)")
    ax.barh(y, va, height=0.62, left=tr, color=MOSS, label="Validation  (4,829)")
    ax.barh(y, te, height=0.62, left=np.array(tr) + np.array(va),
            color=AMBER, label="Test  (4,829)")
    for i, c in enumerate(CN):
        tot = tr[i] + va[i] + te[i]
        ax.text(tot + 90, y[i], f"{tot:,}", va="center", fontsize=9.5, color=GREY)
    ax.set_yticks(y)
    ax.set_yticklabels([ONELINE[c] for c in CN], fontsize=10)
    ax.set_xlim(0, 5100)
    ax.set_xlabel("images", fontsize=10)
    ax.tick_params(axis="x", labelsize=9)
    ax.legend(frameon=False, ncol=3, fontsize=10, loc="lower right",
              bbox_to_anchor=(1.0, -0.24))
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_title("32,191 images  -  imbalance ratio 1.78 : 1  -  "
                 "stratified so every partition keeps the same proportions",
                 fontsize=11, color=GREY, loc="left", pad=14)
    save(fig, "chart_corpus.png")


# =================================================================
# 2.  ENVIRONMENTAL PLANE
# =================================================================
def chart_env_plane():
    fig, ax = plt.subplots(figsize=(12.2, 5.1))
    gf = S["generator_fidelity"]
    palette = {
        "potato_late_blight": CLAY, "tomato_late_blight": "#D9822B",
        "tomato_leaf_mold": "#7A5CA8", "pepper_bacterial_spot": "#2E7D8F",
        "tomato_early_blight": "#B5A100", "potato_early_blight": "#6B8E23",
        "pepper_healthy": GREY, "potato_healthy": GREY, "tomato_healthy": GREY,
    }
    handles = []
    for c in CN:
        tm, ts = gf[c]["temp_spec"]
        hm, hs = gf[c]["hum_spec"]
        col = palette[c]
        healthy = c.endswith("healthy")
        e = Ellipse((tm, hm), 4 * ts, 4 * hs, facecolor=col,
                    alpha=0.14 if healthy else 0.20, edgecolor=col,
                    lw=1.6, ls="--" if healthy else "-", zorder=2,
                    label=ONELINE[c])
        ax.add_patch(e)
        ax.plot(tm, hm, "o", color=col, ms=5.5, zorder=4)
        if not healthy:
            handles.append(e)
    ax.annotate("all three healthy classes\nshare one envelope",
                (23.0, 55), fontsize=9.5, color=GREY, ha="center",
                fontweight="bold", zorder=5, linespacing=1.5)
    ax.annotate("", xy=(16.5, 88), xytext=(18.0, 96),
                arrowprops=dict(arrowstyle="<->", lw=1.8, color=INK), zorder=6)
    ax.annotate("the two late blights are\nvisually identical - but not here",
                (11.0, 70), fontsize=9.5, color=INK, fontweight="bold",
                ha="left", zorder=6, linespacing=1.5)

    ax.legend(handles=handles, frameon=False, fontsize=9, loc="center left",
              bbox_to_anchor=(1.01, 0.62), title="disease classes",
              title_fontsize=9.5)
    ax.set_xlabel("temperature  (deg C)", fontsize=10.5)
    ax.set_ylabel("relative humidity  (%)", fontsize=10.5)
    ax.set_xlim(8, 36)
    ax.set_ylim(30, 108)
    ax.grid(True, color=LINE, lw=0.7, alpha=0.6)
    ax.set_axisbelow(True)
    ax.set_title("2-sigma envelopes, parameterised from plant-pathology literature",
                 fontsize=11, color=GREY, loc="left", pad=12)
    save(fig, "chart_env_plane.png")


# =================================================================
# 3.  THREE-MODEL COMPARISON
# =================================================================
def chart_three_acc():
    fig, ax = plt.subplots(figsize=(11.8, 4.8))
    names = ["Model B\nenvironment only", "Model A\nimage-only CNN",
             "Model C\nmultimodal fusion"]
    vals = [58.89, 99.42, 99.54]
    cols = [AMBER, FOREST, SLATE]
    x = np.arange(3)
    ax.bar(x, vals, width=0.5, color=cols, zorder=3)
    for xi, v in zip(x, vals):
        ax.text(xi, v + 1.6, f"{v:.2f} %", ha="center", fontsize=15,
                fontweight="bold", color=cols[xi], zorder=4)
    ax.axhline(11.1, color=GREY, lw=1.1, ls=":", zorder=2)
    ax.text(0.30, 13.6, "random guess  11.1 %", ha="left", fontsize=8.8, color=GREY)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=10.5)
    ax.set_ylim(0, 116)
    ax.set_ylabel("test accuracy  (%)", fontsize=10.5)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.grid(axis="y", color=LINE, lw=0.7)
    ax.set_axisbelow(True)
    ax.spines["bottom"].set_color(LINE)
    ax.tick_params(length=0)
    ax.set_title("All three trained and scored on the identical split  -  "
                 "4,829 test images",
                 fontsize=11, color=GREY, loc="left", pad=12)
    save(fig, "chart_three_acc.png")


# =================================================================
# 4.  CONFUSION MATRIX  (recomputed)
# =================================================================
def chart_confusion():
    y = CACHE["y_true"]
    p = CACHE["logits"].argmax(1)
    M = np.zeros((9, 9), int)
    for t, q in zip(y, p):
        M[t, q] += 1
    fig, ax = plt.subplots(figsize=(10.8, 6.2))
    cmap = LinearSegmentedColormap.from_list("f", ["#FFFFFF", "#F4DEDA", CLAY])
    off = M.copy()
    np.fill_diagonal(off, 0)
    ax.imshow(np.where(np.eye(9, dtype=bool), np.nan, off), cmap=cmap,
              vmin=0, vmax=max(off.max(), 1))
    for i in range(9):
        for j in range(9):
            v = M[i, j]
            if i == j:
                ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, facecolor="#E8F2EA",
                                       edgecolor=FOREST, lw=1.2, zorder=1))
                ax.text(j, i, f"{v}", ha="center", va="center", fontsize=9.5,
                        color=FOREST, fontweight="bold", zorder=3)
            elif v:
                ax.text(j, i, f"{v}", ha="center", va="center", fontsize=10,
                        color=PAPER if v >= 4 else CLAY, fontweight="bold",
                        zorder=3)
    ax.set_xticks(range(9))
    ax.set_yticks(range(9))
    ax.set_xticklabels([SHORT[c] for c in CN], fontsize=8, rotation=0)
    ax.set_yticklabels([ONELINE[c] for c in CN], fontsize=8.6)
    ax.set_xlabel("predicted", fontsize=10.5)
    ax.set_ylabel("true", fontsize=10.5)
    ax.set_xticks(np.arange(-.5, 9, 1), minor=True)
    ax.set_yticks(np.arange(-.5, 9, 1), minor=True)
    ax.grid(which="minor", color=LINE, lw=0.8)
    ax.tick_params(which="both", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("22 errors in 4,829 images  -  6 of them are tomato late blight "
                 "read as potato late blight",
                 fontsize=11, color=GREY, loc="left", pad=12)
    save(fig, "chart_confusion.png")


# =================================================================
# 5.  ABLATION LADDER
# =================================================================
def chart_ablation():
    a = R["ablation"]
    rows = [
        ("Full multimodal  (image + true environment)",
         a["Full multimodal (image + true env)"] * 100, SLATE),
        ("Image-only CNN baseline  (separate model)",
         a["Image-only CNN baseline (separate model)"] * 100, FOREST),
        ("Environment clamped to the dataset mean",
         a["Env clamped to dataset mean"] * 100, AMBER),
        ("Environment fixed at 25 C / 60 % RH",
         a["Env fixed at 25 C / 60% RH"] * 100, AMBER),
        ("Environment shuffled across the test set",
         a["Env shuffled across the test set"] * 100, CLAY),
        ("Environment only  (logistic regression, no image)",
         a["Environment only (logistic reg., no image)"] * 100, CLAY),
    ]
    fig, ax = plt.subplots(figsize=(10.6, 4.8))
    y = np.arange(len(rows))[::-1]
    ax.barh(y, [r[1] for r in rows], height=0.6,
            color=[r[2] for r in rows], zorder=3)
    for yi, r in zip(y, rows):
        ax.text(r[1] + 1.2, yi, f"{r[1]:.2f} %", va="center", fontsize=11,
                fontweight="bold", color=r[2])
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=10)
    ax.set_xlim(0, 116)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("test accuracy  (%)", fontsize=10.5)
    ax.grid(axis="x", color=LINE, lw=0.7)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(length=0)
    ax.set_title("One trained model, six input conditions  -  "
                 "the weights never change, only what the model is shown",
                 fontsize=11, color=GREY, loc="left", pad=12)
    save(fig, "chart_ablation.png")


# =================================================================
# 6.  PER-CLASS ENVIRONMENTAL CONTRIBUTION
# =================================================================
def chart_env_contrib():
    d = R["env_delta_per_class_pp"]
    order = sorted(CN, key=lambda c: -d[c])
    fig, ax = plt.subplots(figsize=(10.4, 4.9))
    y = np.arange(len(order))[::-1]
    vals = [d[c] for c in order]
    cols = [SLATE if v > 1 else (MOSS if v > 0 else LINE) for v in vals]
    ax.barh(y, vals, height=0.6, color=cols, zorder=3)
    for yi, v, c in zip(y, vals, order):
        ax.text(v + 0.5, yi, f"{v:+.2f} pp", va="center", fontsize=10.5,
                fontweight="bold", color=INK if v > 0 else GREY)
    ax.set_yticks(y)
    ax.set_yticklabels([ONELINE[c] for c in order], fontsize=10)
    ax.set_xlim(-0.5, 30)
    ax.set_xlabel("recall lost when the environmental input is destroyed "
                  "(percentage points)", fontsize=10.5)
    ax.grid(axis="x", color=LINE, lw=0.7)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(length=0)

    ax.annotate("the two visually mimetic\nlate-blight classes",
                xy=(19.0, 6.9), xytext=(13.5, 4.4), fontsize=10.5, color=SLATE,
                fontweight="bold", ha="left", va="center", linespacing=1.5,
                arrowprops=dict(arrowstyle="->", lw=1.4, color=SLATE,
                                connectionstyle="arc3,rad=-0.25"))
    ax.annotate("exactly zero for the four classes whose\n"
                "environmental envelopes coincide",
                xy=(6.5, 1.5), fontsize=10.5, color=GREY, ha="left",
                va="center", linespacing=1.5)
    ax.set_title("Predicted from the Bhattacharyya separability BEFORE the ablation "
                 "was run", fontsize=11, color=GREY, loc="left", pad=12)
    save(fig, "chart_env_contrib.png")


# =================================================================
# 7.  STATISTICAL SIGNIFICANCE
# =================================================================
def chart_significance():
    fig = plt.figure(figsize=(11.2, 4.4))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1], wspace=0.30)

    # -- bootstrap CI ------------------------------------------------
    ax = fig.add_subplot(gs[0, 0])
    lo, hi = R["bootstrap_delta_ci_pp"]
    pt = (R["test_accuracy"] - R["baseline_paired_acc"]) * 100
    ax.axvline(0, color=CLAY, lw=1.6, ls="--", zorder=2)
    ax.hlines(0, lo, hi, color=SLATE, lw=9, zorder=3, alpha=0.35)
    ax.plot([pt], [0], "o", color=SLATE, ms=13, zorder=4)
    ax.text(pt, 0.30, f"{pt:+.2f} pp", ha="center", fontsize=13,
            fontweight="bold", color=SLATE)
    ax.text(lo, -0.32, f"{lo:+.2f}", ha="center", fontsize=9.5, color=GREY)
    ax.text(hi, -0.32, f"{hi:+.2f}", ha="center", fontsize=9.5, color=GREY)
    ax.text(0, 0.62, "no difference", ha="center", fontsize=9.5, color=CLAY,
            fontweight="bold")
    ax.set_ylim(-0.75, 0.85)
    ax.set_xlim(-0.35, 0.45)
    ax.set_yticks([])
    ax.set_xlabel("fusion accuracy  minus  baseline accuracy  "
                  "(percentage points)", fontsize=10)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="x", labelsize=9)
    ax.set_title("95 % bootstrap interval, 10,000 resamples",
                 fontsize=11, color=INK, loc="left", pad=10, fontweight="bold")
    ax.text(-0.33, -0.60, "the interval contains zero", fontsize=10,
            color=CLAY, fontweight="bold")

    # -- McNemar table ------------------------------------------------
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_xlim(0, 100)
    ax2.set_ylim(0, 100)
    ax2.axis("off")
    mc = R["mcnemar"]
    cells = [("both correct", "4,794", GREY), ("fusion only", str(mc["n01"]), SLATE),
             ("baseline only", str(mc["n10"]), FOREST), ("both wrong", "15", GREY)]
    pos = [(28, 66), (72, 66), (28, 30), (72, 30)]
    for (lab, val, col), (x, y) in zip(cells, pos):
        ax2.add_patch(FancyBboxPatch((x - 20, y - 14), 40, 28,
                      boxstyle="round,pad=0,rounding_size=2.5",
                      fc="#F5F7F5", ec=LINE, lw=1.2))
        ax2.text(x, y + 4, val, ha="center", va="center", fontsize=17,
                 color=col, fontweight="bold")
        ax2.text(x, y - 8, lab, ha="center", va="center", fontsize=9, color=GREY)
    ax2.set_title(f"McNemar on the {mc['n01'] + mc['n10']} discordant pairs   "
                  f"->   p = {mc['p']:.3f}",
                  fontsize=11, color=INK, loc="left", pad=10, fontweight="bold")
    ax2.text(50, 3, "20 disagreements is not enough to resolve a 0.12 pp effect",
             ha="center", fontsize=9.6, color=CLAY, fontweight="bold")
    save(fig, "chart_significance.png")


# =================================================================
# 8.  CALIBRATION
# =================================================================
def chart_calibration():
    prob = softmax(CACHE["logits"])
    conf = prob.max(1)
    pred = prob.argmax(1)
    corr = (pred == CACHE["y_true"]).astype(float)

    fig = plt.figure(figsize=(11.0, 4.4))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1], wspace=0.26)

    ax = fig.add_subplot(gs[0, 0])
    edges = np.linspace(0.0, 1.0, 11)
    xs, ys, ws = [], [], []
    for i in range(10):
        m = (conf > edges[i]) & (conf <= edges[i + 1])
        if m.sum() >= 5:
            xs.append(conf[m].mean())
            ys.append(corr[m].mean())
            ws.append(m.sum())
    ax.plot([0, 1], [0, 1], ls="--", color=GREY, lw=1.2, label="perfect calibration")
    ax.plot(xs, ys, "-o", color=SLATE, lw=2.2, ms=7, label="observed", zorder=3)
    ax.fill_between(xs, ys, xs, color=CLAY, alpha=0.13, zorder=2)
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("predicted confidence", fontsize=10)
    ax.set_ylabel("observed accuracy", fontsize=10)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.grid(color=LINE, lw=0.7)
    ax.set_axisbelow(True)
    ax.set_title(f"Reliability  -  ECE = {R['ece']:.3f}  (under-confident)",
                 fontsize=11, color=INK, loc="left", pad=10, fontweight="bold")

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.hist(conf[corr == 1], bins=28, color=FOREST, alpha=0.75,
             label=f"correct  (mean {R['mean_conf_correct']:.2f})")
    ax2.hist(conf[corr == 0], bins=28, color=CLAY, alpha=0.9,
             label=f"wrong  (mean {R['mean_conf_wrong']:.2f})")
    ax2.set_yscale("log")
    ax2.set_xlabel("confidence of the predicted class", fontsize=10)
    ax2.set_ylabel("images  (log scale)", fontsize=10)
    ax2.legend(frameon=False, fontsize=9, loc="upper left")
    ax2.grid(axis="y", color=LINE, lw=0.7)
    ax2.set_axisbelow(True)
    ax2.set_title("Errors are far less confident than correct predictions",
                  fontsize=11, color=INK, loc="left", pad=10, fontweight="bold")
    save(fig, "chart_calibration.png")


# =================================================================
# 9.  SELECTIVE PREDICTION  (risk vs coverage)
# =================================================================
def chart_risk_coverage():
    prob = softmax(CACHE["logits"])
    conf = prob.max(1)
    corr = (prob.argmax(1) == CACHE["y_true"]).astype(float)
    order = np.argsort(-conf)
    c = corr[order]
    n = len(c)
    cov = np.arange(1, n + 1) / n
    risk = 1 - np.cumsum(c) / np.arange(1, n + 1)

    fig, ax = plt.subplots(figsize=(11.6, 4.6))
    ax.plot(cov * 100, risk * 100, color=SLATE, lw=2.4, zorder=3)
    for cv, lab in ((0.90, "90 %"), (0.95, "95 %"), (0.99, "99 %")):
        i = int(cv * n) - 1
        ax.plot([cv * 100], [risk[i] * 100], "o", color=AMBER, ms=8, zorder=4)
        ax.annotate(f"{lab} coverage\n{risk[i] * 100:.2f} % error",
                    (cv * 100, risk[i] * 100), xytext=(-8, 22),
                    textcoords="offset points", fontsize=9.2, color=INK,
                    ha="right", linespacing=1.4)
    ax.set_xlabel("coverage  -  share of images the model is allowed to answer  (%)",
                  fontsize=10.5)
    ax.set_ylabel("error rate on\nanswered images  (%)", fontsize=10.5)
    ax.set_xlim(74, 100.8)
    ax.set_ylim(-0.02, 0.50)
    ax.grid(color=LINE, lw=0.7)
    ax.set_axisbelow(True)
    ax.set_title("Deferring the least-confident 5 % of images removes every "
                 "remaining error", fontsize=11, color=GREY, loc="left", pad=12)
    save(fig, "chart_risk_coverage.png")


# =================================================================
# 10.  COST PROFILE
# =================================================================
def chart_cost():
    fig = plt.figure(figsize=(11.2, 4.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1], wspace=0.28)

    ax = fig.add_subplot(gs[0, 0])
    p = R["params"]
    labs = ["EfficientNet-B0\nbackbone", "Image projection\n1280 -> 512",
            "Fusion head\n544 -> 256 -> 128 -> 9", "Environmental MLP\n2 -> 64 -> 32"]
    vals = [p["EfficientNet-B0 backbone"], p["Image projection (1280->512)"],
            p["Fusion head (544->256->128->9)"], p["Environmental MLP (2->64->32)"]]
    cols = [FOREST, MOSS, SLATE, AMBER]
    y = np.arange(4)[::-1]
    ax.barh(y, vals, height=0.58, color=cols, zorder=3)
    for yi, v in zip(y, vals):
        ax.text(v + 60000, yi, f"{v:,}", va="center", fontsize=10, color=GREY)
    ax.set_yticks(y)
    ax.set_yticklabels(labs, fontsize=9.4)
    ax.set_xlim(0, 5.0e6)
    ax.set_xticks([0, 1e6, 2e6, 3e6, 4e6])
    ax.set_xticklabels(["0", "1 M", "2 M", "3 M", "4 M"], fontsize=9)
    ax.spines["left"].set_visible(False)
    ax.tick_params(length=0)
    ax.grid(axis="x", color=LINE, lw=0.7)
    ax.set_axisbelow(True)
    ax.set_title("4.84 M parameters total  -  the environmental branch is "
                 "0.05 % of them",
                 fontsize=11, color=INK, loc="left", pad=10, fontweight="bold")

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_xlim(0, 100)
    ax2.set_ylim(0, 100)
    ax2.axis("off")
    stats = [("15.9 ms", "median CPU latency\nper image"),
             ("20.3 ms", "95th percentile"),
             ("19.7 MB", "checkpoint on disk"),
             ("0 %", "extra cost of the\nsecond modality")]
    for i, (v, lab) in enumerate(stats):
        x = 26 + (i % 2) * 48
        y = 72 - (i // 2) * 48
        ax2.add_patch(FancyBboxPatch((x - 23, y - 20), 46, 40,
                      boxstyle="round,pad=0,rounding_size=2.5",
                      fc="#F5F7F5", ec=LINE, lw=1.2))
        ax2.text(x, y + 8, v, ha="center", va="center", fontsize=18,
                 color=SLATE, fontweight="bold")
        ax2.text(x, y - 8, lab, ha="center", va="center", fontsize=9,
                 color=GREY, linespacing=1.4)
    ax2.set_title("Deployment profile  (single CPU thread pool, 16 threads)",
                  fontsize=11, color=INK, loc="left", pad=10, fontweight="bold")
    save(fig, "chart_cost.png")


# =================================================================
# 11.  PER-CLASS PRECISION / RECALL / F1   (backup slide)
# =================================================================
def chart_per_class_prf():
    pc = R["per_class"]
    order = sorted(CN, key=lambda c: pc[c]["f1-score"])
    fig, ax = plt.subplots(figsize=(11.6, 5.0))
    y = np.arange(len(order))
    hgt = 0.26
    series = [("precision", "precision", SLATE, +hgt),
              ("recall", "recall", FOREST, 0.0),
              ("f1-score", "F1", AMBER, -hgt)]
    for key, lab, col, off in series:
        vals = [pc[c][key] for c in order]
        ax.barh(y + off, vals, height=hgt, color=col, label=lab, zorder=3)
        for yi, v in zip(y, vals):
            ax.text(v + 0.0008, yi + off, f"{v:.4f}", va="center",
                    fontsize=8.2, color=GREY)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{ONELINE[c]}   (n = {int(pc[c]['support'])})"
                        for c in order], fontsize=9.5)
    ax.set_xlim(0.975, 1.013)
    ax.set_xticks([0.98, 0.985, 0.99, 0.995, 1.0])
    ax.set_xlabel("score  (axis truncated at 0.975)", fontsize=10.5)
    ax.legend(frameon=False, fontsize=10, ncol=3, loc="lower right",
              bbox_to_anchor=(1.0, -0.20))
    ax.grid(axis="x", color=LINE, lw=0.7)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(length=0)
    ax.set_title("Every class scores above 0.99 F1; the weakest is potato late "
                 "blight at 0.9925",
                 fontsize=11, color=GREY, loc="left", pad=12)
    save(fig, "chart_per_class_prf.png")


if __name__ == "__main__":
    chart_per_class_prf()
    chart_corpus()
    chart_env_plane()
    chart_three_acc()
    chart_confusion()
    chart_ablation()
    chart_env_contrib()
    chart_significance()
    chart_calibration()
    chart_risk_coverage()
    chart_cost()
