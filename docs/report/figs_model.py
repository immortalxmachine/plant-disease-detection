"""
Figures 9-30: training dynamics, test-set performance, ablations, calibration,
representation geometry, robustness and cost.

WHY THIS BLOCK IS STRUCTURED THIS WAY
-------------------------------------
Accuracy alone is not evidence. A 9-class problem at 99% can be produced by a
leak, by an easy split, or by a model that is right for the wrong reason. So
the chapter is ordered as a chain of falsifiable checks:

  1. Did it train properly?              (curves, LR, generalisation gap)
  2. Where exactly does it fail?         (confusion, per-class, error taxonomy)
  3. Are its probabilities trustworthy?  (ROC, PR, calibration, ECE)
  4. Is the environmental branch doing
     any work at all?                    (three ablations + env-only model)
  5. Is the gain over the baseline real
     or sampling noise?                  (paired McNemar, bootstrap CI)
  6. What has it actually learned?       (t-SNE, sensitivity sweep, Grad-CAM)
  7. What does it cost to run?           (parameters, latency, throughput)

Every figure below answers exactly one of those questions.
"""
# -- run from anywhere: project root is the cwd, src/ is importable --
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
_sys.path.insert(0, _os.path.join(_ROOT, "src"))
_os.chdir(_ROOT)

import os, json, time
import numpy as np, pandas as pd, torch
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from sklearn.metrics import (confusion_matrix, classification_report, roc_curve, auc,
                             precision_recall_curve, average_precision_score,
                             accuracy_score, f1_score, precision_score, recall_score,
                             cohen_kappa_score, matthews_corrcoef, log_loss)
from sklearn.preprocessing import label_binarize
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from figstyle import *
from config import CLASS_NAMES, NUM_CLASSES, TEMP_MEAN, TEMP_STD, HUMIDITY_MEAN, HUMIDITY_STD

OUT = "results/report_assets"
CN = CLASS_NAMES
R = {}                      # every scalar that ends up quoted in the report
softmax = lambda z: np.exp(z - z.max(1, keepdims=True)) / np.exp(z - z.max(1, keepdims=True)).sum(1, keepdims=True)

cache = np.load(f"{OUT}/test_cache.npz")
img_feat, env_feat = cache["img_feat"], cache["env_feat"]
logits, y_true = cache["logits"], cache["y_true"]
env_norm, temp, hum = cache["env_norm"], cache["temperature"], cache["humidity"]
probs = softmax(logits)
y_pred = logits.argmax(1)
N = len(y_true)
log = pd.read_csv("results/training_log.csv")
meta = json.load(open(f"{OUT}/inference_meta.json"))
print(f"loaded cache: N={N}")


# =============================================================================
# 1.  DID IT TRAIN PROPERLY?
# =============================================================================

# -- FIG 9  Training curves ---------------------------------------------------
# WHY: the single most informative diagnostic in supervised learning. We are
# looking for three things: loss falling monotonically, val tracking train
# rather than diverging, and the best epoch not sitting at the very last epoch
# (which would mean the budget was cut short).
fig, ax = plt.subplots(1, 2, figsize=(13.6, 5.2))
ax[0].plot(log.epoch, log.train_loss, color=GREEN, lw=2.2, marker="o", ms=3.5, label="Train")
ax[0].plot(log.epoch, log.val_loss, color=BLUE, lw=2.2, marker="s", ms=3.5, label="Validation")
be = int(log.val_acc.idxmax()) + 1
ax[0].axvline(be, color=RED, ls="--", lw=1.4)
ax[0].set_xlabel("Epoch (phase 2)"); ax[0].set_ylabel("Label-smoothed cross-entropy")
ax[0].set_title("Loss"); ax[0].legend()
ax[1].plot(log.epoch, log.train_acc * 100, color=GREEN, lw=2.2, marker="o", ms=3.5, label="Train")
ax[1].plot(log.epoch, log.val_acc * 100, color=BLUE, lw=2.2, marker="s", ms=3.5, label="Validation")
ax[1].axvline(be, color=RED, ls="--", lw=1.4)
ax[1].annotate(f"best epoch {be}\nval {log.val_acc.max()*100:.2f}%",
               (be, log.val_acc.max() * 100), textcoords="offset points", xytext=(-88, -34),
               fontsize=9, color=RED, weight="bold")
ax[1].set_xlabel("Epoch (phase 2)"); ax[1].set_ylabel("Accuracy (%)")
ax[1].set_title("Accuracy"); ax[1].legend(loc="lower right"); ax[1].set_ylim(95.5, 100.2)
fig.suptitle("Phase-2 fine-tuning dynamics over 30 epochs", fontsize=13.5, weight="bold")
save(fig, "fig09_training_curves")
R["best_epoch"] = be
R["best_val_acc"] = float(log.val_acc.max())
R["final_train_acc"] = float(log.train_acc.iloc[-1])
R["final_val_loss"] = float(log.val_loss.iloc[-1])

# -- FIG 10  LR schedule and the generalisation gap ---------------------------
# WHY: the cosine schedule is the reason the curves flatten rather than
# oscillate at the end. Plotting the gap (val_acc - train_acc) on the same axis
# shows the gap is NEGATIVE throughout -- validation beats training -- which is
# the signature of heavy augmentation plus dropout, not of overfitting.
fig, ax1 = plt.subplots(figsize=(12, 5.2))
ax1.plot(log.epoch, log.lr, color=PURPLE, lw=2.4, marker="o", ms=3.5)
ax1.set_yscale("log"); ax1.set_xlabel("Epoch"); ax1.set_ylabel("Learning rate (head, log scale)", color=PURPLE)
ax1.tick_params(axis="y", colors=PURPLE)
ax2 = ax1.twinx(); ax2.grid(False)
gap = (log.val_acc - log.train_acc) * 100
ax2.bar(log.epoch, gap, color=[GREEN_MID if g >= 0 else RED for g in gap], alpha=0.55, width=0.65)
ax2.axhline(0, color=INK, lw=1)
ax2.set_ylabel("Validation - Train accuracy (pp)", color=GREEN)
ax2.tick_params(axis="y", colors=GREEN)
ax1.set_title("Cosine-annealed learning rate and the generalisation gap\n"
              "(gap above zero = validation outperforms training = no overfitting)")
save(fig, "fig10_lr_and_gap")
R["mean_gap_pp"] = float(gap.mean())


# =============================================================================
# 2.  WHERE EXACTLY DOES IT FAIL?
# =============================================================================
cm = confusion_matrix(y_true, y_pred, labels=range(NUM_CLASSES))
cmn = cm / cm.sum(1, keepdims=True)

# -- FIG 11  Confusion matrix, raw counts and row-normalised ------------------
# WHY: raw counts show the absolute size of each error pocket; the normalised
# view makes small classes comparable to large ones. Reporting only one of the
# two is how error concentration in a minority class gets hidden.
fig, axes = plt.subplots(1, 2, figsize=(16.5, 7.2))
for ax, mat, fmt, ttl, cmap in [(axes[0], cm, "d", "Raw counts", "Greens"),
                                (axes[1], cmn * 100, ".1f", "Row-normalised (% of true class)", "Greens")]:
    im = ax.imshow(mat, cmap=cmap)
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            v = mat[i, j]
            if v > 0:
                ax.text(j, i, format(v, fmt), ha="center", va="center", fontsize=8,
                        color="white" if v > mat.max() * 0.5 else INK,
                        weight="bold" if i == j else "normal")
    ax.set_xticks(range(NUM_CLASSES)); ax.set_xticklabels([SHORT[c] for c in CN], fontsize=7.2, rotation=45, ha="right")
    ax.set_yticks(range(NUM_CLASSES)); ax.set_yticklabels([PRETTY[c] for c in CN], fontsize=7.8)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(ttl); ax.grid(False)
fig.suptitle(f"Confusion matrix on the held-out test set (n = {N:,})", fontsize=14, weight="bold")
save(fig, "fig11_confusion_matrix")

# -- FIG 12  Per-class precision / recall / F1 --------------------------------
# WHY: a macro average can hide one weak class. This is the figure that tells
# the reader whether the headline number is uniform or carried by easy classes.
rep = classification_report(y_true, y_pred, target_names=CN, output_dict=True, zero_division=0, digits=4)
P = [rep[c]["precision"] for c in CN]; Rc = [rep[c]["recall"] for c in CN]; F = [rep[c]["f1-score"] for c in CN]
x = np.arange(NUM_CLASSES); w = 0.26
fig, ax = plt.subplots(figsize=(13.5, 5.8))
for off, vals, col, lab in [(-w, P, GREEN, "Precision"), (0, Rc, BLUE, "Recall"), (w, F, AMBER, "F1")]:
    b = ax.bar(x + off, vals, w, color=col, label=lab, edgecolor="white", linewidth=0.6)
    ax.bar_label(b, fmt="%.3f", fontsize=6.6, padding=2, rotation=90)
ax.set_xticks(x); ax.set_xticklabels([SHORT[c] for c in CN], fontsize=8)
ax.set_ylim(0.95, 1.012); ax.set_ylabel("Score"); ax.legend(ncol=3, loc="lower right")
ax.set_title("Per-class precision, recall and F1 (test set)")
save(fig, "fig12_per_class_prf")
R["per_class"] = {c: {k: round(rep[c][k], 4) for k in ("precision", "recall", "f1-score", "support")} for c in CN}

# -- FIG 13  Error taxonomy ---------------------------------------------------
# WHY: 44 errors out of 4,829 is a small enough set to enumerate exhaustively
# rather than summarise. Naming every confusion pair converts "99.1% accurate"
# into an actionable list of the model's actual weaknesses.
err = [(i, j, cm[i, j]) for i in range(NUM_CLASSES) for j in range(NUM_CLASSES) if i != j and cm[i, j] > 0]
err.sort(key=lambda t: -t[2])
fig, ax = plt.subplots(figsize=(12.5, max(4.6, 0.42 * len(err))))
labels = [f"{PRETTY[CN[i]]}  ->  {PRETTY[CN[j]]}" for i, j, _ in err]
vals = [c for _, _, c in err]
cols = [RED if v >= max(vals) * 0.6 else (AMBER if v >= max(vals) * 0.3 else GRAY) for v in vals]
b = ax.barh(range(len(err)), vals, color=cols, edgecolor="white")
ax.bar_label(b, fmt="%d", fontsize=8.5, padding=3)
ax.set_yticks(range(len(err))); ax.set_yticklabels(labels, fontsize=8.2)
ax.invert_yaxis(); ax.set_xlabel("Misclassified images")
ax.set_title(f"Complete error taxonomy - every confusion pair the model produced\n"
             f"({int(cm.sum() - np.trace(cm))} errors in {N:,} test images)")
save(fig, "fig13_error_taxonomy")
R["n_errors"] = int(cm.sum() - np.trace(cm))
R["error_pairs"] = [{"true": CN[i], "pred": CN[j], "n": int(c)} for i, j, c in err]

# -- FIG 14  Radar of per-class F1 --------------------------------------------
# WHY: a radar makes uniformity legible at a glance -- a perfectly regular
# nonagon means no class is being carried by the others.
from math import pi
ang = [n / NUM_CLASSES * 2 * pi for n in range(NUM_CLASSES)] + [0]
fig = plt.figure(figsize=(8.4, 8.4)); ax = plt.subplot(polar=True)
vals = F + [F[0]]
ax.plot(ang, vals, color=GREEN, lw=2.4); ax.fill(ang, vals, color=GREEN, alpha=0.22)
ax.set_xticks(ang[:-1]); ax.set_xticklabels([SHORT[c] for c in CN], fontsize=8.2)
lo = min(0.97, min(F) - 0.01)
ax.set_ylim(lo, 1.0)
ax.set_yticks(np.linspace(lo, 1.0, 4)); ax.set_yticklabels([f"{v:.3f}" for v in np.linspace(lo, 1.0, 4)], fontsize=7.5)
ax.set_title("Per-class F1 uniformity", pad=26)
save(fig, "fig14_radar_f1")


# =============================================================================
# 3.  ARE ITS PROBABILITIES TRUSTWORTHY?
# =============================================================================
Yb = label_binarize(y_true, classes=range(NUM_CLASSES))

# -- FIG 15  ROC and Precision-Recall, one-vs-rest ----------------------------
# WHY: accuracy is measured at the argmax threshold only. ROC/PR sweep every
# threshold, which is what matters if the system is ever deployed with an
# abstain option or a triage cut-off.
fig, axes = plt.subplots(1, 2, figsize=(15, 6.4))
aucs, aps = {}, {}
for i, c in enumerate(CN):
    fpr, tpr, _ = roc_curve(Yb[:, i], probs[:, i]); aucs[c] = auc(fpr, tpr)
    axes[0].plot(fpr, tpr, color=CLASS_COLORS[c], lw=1.7, label=f"{PRETTY[c]} ({aucs[c]:.4f})")
    pr, rc, _ = precision_recall_curve(Yb[:, i], probs[:, i]); aps[c] = average_precision_score(Yb[:, i], probs[:, i])
    axes[1].plot(rc, pr, color=CLASS_COLORS[c], lw=1.7, label=f"{PRETTY[c]} ({aps[c]:.4f})")
axes[0].plot([0, 1], [0, 1], ls="--", color=GRAY, lw=1)
axes[0].set_xlim(-0.004, 0.09); axes[0].set_ylim(0.90, 1.004)
axes[0].set_xlabel("False positive rate"); axes[0].set_ylabel("True positive rate")
axes[0].set_title("ROC, one-vs-rest (zoomed to the top-left corner)")
axes[0].legend(fontsize=7.4, loc="lower right", title="AUC", title_fontsize=8)
axes[1].set_xlim(0.90, 1.004); axes[1].set_ylim(0.90, 1.004)
axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision")
axes[1].set_title("Precision-Recall, one-vs-rest (zoomed)")
axes[1].legend(fontsize=7.4, loc="lower left", title="Average precision", title_fontsize=8)
save(fig, "fig15_roc_pr")
R["auc"] = {c: round(float(aucs[c]), 6) for c in CN}
R["ap"] = {c: round(float(aps[c]), 6) for c in CN}
R["macro_auc"] = float(np.mean(list(aucs.values())))

# -- FIG 16  Confidence separation and calibration ----------------------------
# WHY: a model can be accurate and still badly calibrated -- 99% confident on
# everything, including its mistakes. The reliability diagram and ECE test
# whether the softmax number can be read as a probability. This matters more
# than accuracy for a field tool, where the confidence score is what decides
# whether a farmer acts on the prediction.
conf = probs.max(1)
ok = y_pred == y_true
bins = np.linspace(0, 1, 16)
acc_b, conf_b, cnt_b = [], [], []
for lo, hi in zip(bins[:-1], bins[1:]):
    m = (conf > lo) & (conf <= hi)
    if m.sum():
        acc_b.append(ok[m].mean()); conf_b.append(conf[m].mean()); cnt_b.append(m.sum())
    else:
        acc_b.append(np.nan); conf_b.append((lo + hi) / 2); cnt_b.append(0)
cnt_b = np.array(cnt_b, float)
ece = float(np.nansum(cnt_b / cnt_b.sum() * np.abs(np.array(acc_b) - np.array(conf_b))))
fig, axes = plt.subplots(1, 3, figsize=(16, 4.9))
axes[0].hist(conf[ok], bins=40, color=GREEN, alpha=.85, label=f"Correct (n={ok.sum():,})")
axes[0].set_yscale("log"); axes[0].set_xlabel("Top-1 softmax confidence"); axes[0].set_ylabel("Images (log)")
axes[0].hist(conf[~ok], bins=40, color=RED, alpha=.9, label=f"Wrong (n={(~ok).sum()})")
axes[0].legend(fontsize=8.5); axes[0].set_title("Confidence separation")
axes[1].bar(bins[:-1] + 1/30, acc_b, width=1/15.8, color=GREEN, alpha=.85, edgecolor="white")
axes[1].plot([0, 1], [0, 1], ls="--", color=RED, lw=1.6)
axes[1].set_xlabel("Mean predicted confidence"); axes[1].set_ylabel("Observed accuracy")
axes[1].set_title(f"Reliability diagram\nECE = {ece:.4f}")
cov, risk = [], []
order = np.argsort(-conf)
for k in range(50, N + 1, 50):
    sel = order[:k]; cov.append(k / N); risk.append(1 - ok[sel].mean())
axes[2].plot(np.array(cov) * 100, np.array(risk) * 100, color=BLUE, lw=2.4)
axes[2].set_xlabel("Coverage (% of images answered)"); axes[2].set_ylabel("Selective risk (% wrong)")
axes[2].set_title("Risk-coverage: abstain on low confidence")
fig.suptitle("Is the confidence score trustworthy?", fontsize=13.5, weight="bold")
save(fig, "fig16_calibration")
R["ece"] = ece
R["mean_conf_correct"] = float(conf[ok].mean()); R["mean_conf_wrong"] = float(conf[~ok].mean())
for target in (0.99, 0.95, 0.90):
    k = int(target * N); R[f"risk_at_cov_{int(target*100)}"] = float(1 - ok[order[:k]].mean())


# =============================================================================
# 4.  IS THE ENVIRONMENTAL BRANCH DOING ANY WORK?
# =============================================================================
# The fusion head is a pure function of (img_feat, env_feat), so we can re-run
# it under counterfactual environmental inputs without touching the CNN.
from model import PlantDiseaseModel
m = PlantDiseaseModel()
m.load_state_dict(torch.load("models/best_model.pth", map_location="cpu")["state_dict"])
m.eval()

def head(img_f, env_f):
    with torch.no_grad():
        return m.fusion_head(torch.tensor(img_f), torch.tensor(env_f)).numpy()

def envbranch(env_in):
    with torch.no_grad():
        return m.env_branch(torch.tensor(env_in, dtype=torch.float32)).numpy()

rng = np.random.default_rng(42)
variants = {}
variants["Full multimodal\n(image + true env)"] = logits
variants["Env clamped to\ndataset mean"] = head(img_feat, envbranch(np.zeros((N, 2), np.float32)))
perm = rng.permutation(N)
variants["Env shuffled across\nthe test set"] = head(img_feat, env_feat[perm])
variants["Env fixed at\n25 C / 60% RH"] = head(img_feat, envbranch(
    np.stack([(np.array([25.0, 60.0]) - np.array([TEMP_MEAN, HUMIDITY_MEAN])) /
              np.array([TEMP_STD, HUMIDITY_STD])] * N).astype(np.float32)))

# Env-only reference: multinomial logistic regression on (temp, humidity) fit on
# the TRAIN split only. WHY: it bounds from below how much class information the
# two environmental scalars carry on their own, with no image involved at all.
trdf = pd.read_csv(f"{OUT}/split_train.csv")
lr_env = LogisticRegression(max_iter=2000)
lr_env.fit(trdf[["temperature", "humidity"]].values, trdf["label_idx"].values)
env_only_pred = lr_env.predict(np.c_[temp, hum])
env_only_acc = accuracy_score(y_true, env_only_pred)

base = np.load(f"{OUT}/baseline_cache.npz") if os.path.exists(f"{OUT}/baseline_cache.npz") else None

# -- FIG 17  Ablation ladder --------------------------------------------------
# WHY: this is the decisive experiment of the whole project. If accuracy is
# unchanged when the environmental input is destroyed, the env branch is
# decorative and the architecture's central claim fails. The ladder reports
# that test honestly, whichever way it comes out.
names, accs = [], []
for k, lg in variants.items():
    names.append(k); accs.append(accuracy_score(y_true, lg.argmax(1)))
names.append("Environment only\n(logistic reg., no image)"); accs.append(env_only_acc)
if base is not None:
    names.append("Image-only CNN baseline\n(separate model)")
    accs.append(accuracy_score(y_true, base["logits"].argmax(1)))
fig, ax = plt.subplots(figsize=(13, 6))
cols = [GREEN, BLUE, AMBER, PURPLE, GRAY, RED][:len(names)]
b = ax.bar(range(len(names)), np.array(accs) * 100, color=cols, edgecolor="white", width=0.66)
ax.bar_label(b, fmt="%.2f%%", fontsize=10, padding=4, weight="bold")
ax.set_xticks(range(len(names))); ax.set_xticklabels(names, fontsize=8.6)
ax.set_ylabel("Test accuracy (%)"); ax.set_ylim(0, 108)
ax.axhline(accs[0] * 100, color=GREEN, ls=":", lw=1.4)
ax.set_title("Ablation ladder - what happens when the environmental signal is removed\n"
             "(all rows scored on the identical 4,829-image test split)")
save(fig, "fig17_ablation_ladder")
R["ablation"] = {n.replace("\n", " "): float(a) for n, a in zip(names, accs)}
R["env_only_acc"] = float(env_only_acc)

# -- FIG 18  Per-class effect of removing the environmental input -------------
# WHY: an aggregate ablation can average away a real effect. If env matters at
# all it should matter MOST on the classes whose environmental envelopes are
# far apart but whose lesions look alike -- the late-blight pair. This figure
# tests that specific, falsifiable prediction.
full_pc = np.array([ (y_pred[y_true == i] == i).mean() for i in range(NUM_CLASSES)])
zero_pred = variants["Env clamped to\ndataset mean"].argmax(1)
zero_pc = np.array([ (zero_pred[y_true == i] == i).mean() for i in range(NUM_CLASSES)])
d = (full_pc - zero_pc) * 100
fig, ax = plt.subplots(figsize=(13, 5.4))
b = ax.bar(range(NUM_CLASSES), d, color=[GREEN_MID if v >= 0 else RED for v in d], edgecolor="white")
ax.bar_label(b, fmt="%+.2f", fontsize=8.5, padding=3)
ax.axhline(0, color=INK, lw=1.1)
ax.set_xticks(range(NUM_CLASSES)); ax.set_xticklabels([SHORT[c] for c in CN], fontsize=8)
ax.set_ylabel("Recall change (pp)")
ax.set_title("Per-class recall attributable to the environmental input\n"
             "(true env minus env clamped to the dataset mean)")
save(fig, "fig18_env_contribution_per_class")
R["env_delta_per_class_pp"] = {c: round(float(v), 3) for c, v in zip(CN, d)}

# -- FIG 19  What the environment alone can and cannot separate ---------------
# WHY: makes the ceiling of the env branch concrete. The decision regions show
# that env alone cleanly isolates the blights but collapses the three healthy
# classes into one region -- which is precisely why env is a COMPLEMENT to the
# image branch and not a replacement for it.
tt = np.linspace(2, 40, 320); hh = np.linspace(20, 100, 320)
TT, HH = np.meshgrid(tt, hh)
Z = lr_env.predict(np.c_[TT.ravel(), HH.ravel()]).reshape(TT.shape)
fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.3))
axes[0].contourf(TT, HH, Z, levels=np.arange(-0.5, NUM_CLASSES), alpha=0.30,
                 colors=[CLASS_COLORS[c] for c in CN])
for i, c in enumerate(CN):
    mm = y_true == i
    axes[0].scatter(temp[mm], hum[mm], s=6, alpha=0.45, color=CLASS_COLORS[c], edgecolors="none")
axes[0].set_xlabel("Temperature (degrees C)"); axes[0].set_ylabel("Relative humidity (%)")
axes[0].set_title(f"Decision regions of an environment-only classifier\n(test accuracy {env_only_acc*100:.2f}%)")
axes[0].legend(handles=[Patch(color=CLASS_COLORS[c], label=PRETTY[c]) for c in CN], fontsize=7.2, loc="lower left", ncol=2)
cme = confusion_matrix(y_true, env_only_pred, labels=range(NUM_CLASSES))
cmen = cme / cme.sum(1, keepdims=True) * 100
im = axes[1].imshow(cmen, cmap="Oranges")
for i in range(NUM_CLASSES):
    for j in range(NUM_CLASSES):
        if cmen[i, j] > 0.5:
            axes[1].text(j, i, f"{cmen[i,j]:.0f}", ha="center", va="center", fontsize=7.5,
                         color="white" if cmen[i, j] > 55 else INK)
axes[1].set_xticks(range(NUM_CLASSES)); axes[1].set_xticklabels([SHORT[c] for c in CN], fontsize=7, rotation=45, ha="right")
axes[1].set_yticks(range(NUM_CLASSES)); axes[1].set_yticklabels([PRETTY[c] for c in CN], fontsize=7.5)
axes[1].set_title("Environment-only confusion (% of true class)"); axes[1].grid(False)
axes[1].set_xlabel("Predicted"); axes[1].set_ylabel("True")
save(fig, "fig19_env_only_model")

# -- FIG 20  Environmental sensitivity of a single prediction -----------------
# WHY: the ablations are population-level. This is the per-image view: hold one
# leaf fixed, sweep the whole (temperature, humidity) plane, and watch the
# predicted class change. It shows the decision surface the fused model
# actually implements, and how strongly a single image can be overridden.
def sweep(idx, ax, ax2):
    fi = np.repeat(img_feat[idx:idx+1], len(tt) * len(hh), axis=0)
    grid = np.c_[(TT.ravel() - TEMP_MEAN) / TEMP_STD, (HH.ravel() - HUMIDITY_MEAN) / HUMIDITY_STD].astype(np.float32)
    out = []
    for s in range(0, len(grid), 8192):
        out.append(head(fi[s:s+8192], envbranch(grid[s:s+8192])))
    lg = np.concatenate(out)
    pr = softmax(lg)
    zz = lg.argmax(1).reshape(TT.shape)
    ax.contourf(TT, HH, zz, levels=np.arange(-0.5, NUM_CLASSES), alpha=0.55,
                colors=[CLASS_COLORS[c] for c in CN])
    ax.scatter([temp[idx]], [hum[idx]], s=140, marker="*", color="white", edgecolors=INK, linewidths=1.4, zorder=6)
    ax.set_title(f"True: {PRETTY[CN[y_true[idx]]]}\nat the observed reading (star): {PRETTY[CN[y_pred[idx]]]}", fontsize=9.5)
    ax.set_xlabel("Temperature (degrees C)"); ax.set_ylabel("Relative humidity (%)")
    m2 = ax2.imshow(pr.max(1).reshape(TT.shape), extent=[2, 40, 20, 100], origin="lower",
                    aspect="auto", cmap="viridis", vmin=0, vmax=1)
    ax2.scatter([temp[idx]], [hum[idx]], s=140, marker="*", color="white", edgecolors=INK, linewidths=1.4)
    ax2.set_title("Top-1 confidence over the same sweep", fontsize=9.5)
    ax2.set_xlabel("Temperature (degrees C)"); ax2.grid(False)
    return m2, float((zz != y_true[idx]).mean())

pick = [int(np.where(y_true == CN.index("potato_late_blight"))[0][0]),
        int(np.where(y_true == CN.index("tomato_late_blight"))[0][0])]
fig, axes = plt.subplots(2, 2, figsize=(14.5, 11.8))
flip = {}
for r, idx in enumerate(pick):
    mp, fr = sweep(idx, axes[r, 0], axes[r, 1]); flip[CN[y_true[idx]]] = fr
axes[0, 0].set_xlabel(""); axes[0, 1].set_xlabel("")
fig.colorbar(mp, ax=axes[:, 1], shrink=0.55, label="max softmax", pad=0.03)
axes[1, 0].legend(handles=[Patch(color=CLASS_COLORS[c], alpha=.6, label=PRETTY[c]) for c in CN],
                  fontsize=7.2, loc="upper center", bbox_to_anchor=(0.55, -0.16), ncol=3)
fig.subplots_adjust(hspace=0.40, top=0.90, bottom=0.17)
fig.suptitle("Environmental sensitivity - one leaf held fixed, the whole climate plane swept",
             fontsize=13.5, weight="bold", y=0.965)
save(fig, "fig20_env_sensitivity")
R["sweep_flip_fraction"] = {k: round(v, 4) for k, v in flip.items()}


# =============================================================================
# 5.  IS THE GAIN OVER THE BASELINE REAL?
# =============================================================================
if base is not None:
    bl_pred = base["logits"].argmax(1)
    bl_ok = bl_pred == y_true
    n01 = int((~bl_ok & ok).sum())     # baseline wrong, multimodal right
    n10 = int((bl_ok & ~ok).sum())     # baseline right, multimodal wrong
    from scipy.stats import binomtest, chi2
    mcnemar_p = binomtest(min(n01, n10), n01 + n10, 0.5).pvalue if (n01 + n10) else 1.0
    stat = (abs(n01 - n10) - 1) ** 2 / (n01 + n10) if (n01 + n10) else 0.0

    # Bootstrap CI: WHY -- a 0.3 pp difference on 4,829 images may be noise.
    # Resampling the test set 10,000 times gives the interval the point
    # estimate should always be reported with.
    bs = rng.integers(0, N, size=(10000, N))
    d_bs = np.array([ok[b_].mean() - bl_ok[b_].mean() for b_ in bs])
    ci = np.percentile(d_bs, [2.5, 97.5])
    acc_bs = np.percentile(np.array([ok[b_].mean() for b_ in bs]), [2.5, 97.5])

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    bl_f1 = [f1_score(y_true == i, bl_pred == i) for i in range(NUM_CLASSES)]
    xx = np.arange(NUM_CLASSES)
    axes[0].bar(xx - 0.2, np.array(bl_f1), 0.4, color=GRAY, label="Image-only baseline")
    axes[0].bar(xx + 0.2, np.array(F), 0.4, color=GREEN, label="Multimodal fusion")
    axes[0].set_xticks(xx); axes[0].set_xticklabels([SHORT[c] for c in CN], fontsize=7.2)
    axes[0].set_ylim(0.95, 1.005); axes[0].set_ylabel("F1"); axes[0].legend(fontsize=8.5)
    axes[0].set_title("Per-class F1, paired on the same test split")
    axes[1].bar([0, 1], [n01, n10], color=[GREEN, RED], width=0.5)
    axes[1].set_xticks([0, 1])
    axes[1].set_xticklabels(["Baseline wrong,\nfusion right", "Baseline right,\nfusion wrong"], fontsize=9)
    axes[1].set_ylabel("Images")
    axes[1].set_title(f"McNemar discordant pairs\nchi-sq = {stat:.2f},  p = {mcnemar_p:.2e}")
    for i, v in enumerate([n01, n10]):
        axes[1].text(i, v + 0.4, str(v), ha="center", fontsize=11, weight="bold")
    axes[2].hist(d_bs * 100, bins=60, color=BLUE, alpha=.85)
    axes[2].axvline(0, color=RED, ls="--", lw=1.6)
    axes[2].axvline(ci[0] * 100, color=INK, ls=":", lw=1.3); axes[2].axvline(ci[1] * 100, color=INK, ls=":", lw=1.3)
    axes[2].set_xlabel("Accuracy difference, fusion - baseline (pp)")
    axes[2].set_ylabel("Bootstrap resamples")
    axes[2].set_title(f"10,000-sample bootstrap\n95% CI = [{ci[0]*100:+.2f}, {ci[1]*100:+.2f}] pp")
    fig.suptitle("Is the multimodal gain statistically real?", fontsize=13.5, weight="bold")
    save(fig, "fig21_paired_significance")
    R["baseline_paired_acc"] = float(bl_ok.mean())
    R["mcnemar"] = {"n01": n01, "n10": n10, "chi2": float(stat), "p": float(mcnemar_p)}
    R["bootstrap_delta_ci_pp"] = [float(ci[0] * 100), float(ci[1] * 100)]
    R["bootstrap_acc_ci"] = [float(acc_bs[0]), float(acc_bs[1])]


# =============================================================================
# 6.  WHAT HAS IT ACTUALLY LEARNED?
# =============================================================================

# -- FIG 22  Representation geometry ------------------------------------------
# WHY: t-SNE of the 512-d image embedding shows whether the CNN has carved the
# classes apart on its own, and where the remaining overlap sits. Comparing it
# to the 32-d env embedding shows the two modalities are separating DIFFERENT
# things -- the formal justification for fusing them rather than picking one.
sub = rng.choice(N, size=min(2600, N), replace=False)
ts_img = TSNE(n_components=2, perplexity=32, init="pca", random_state=42, max_iter=1000).fit_transform(img_feat[sub])
ts_env = TSNE(n_components=2, perplexity=32, init="pca", random_state=42, max_iter=1000).fit_transform(env_feat[sub])
fused = np.hstack([img_feat, env_feat])
ts_fus = TSNE(n_components=2, perplexity=32, init="pca", random_state=42, max_iter=1000).fit_transform(fused[sub])
fig, axes = plt.subplots(1, 3, figsize=(17, 5.9))
for ax, ts, ttl in [(axes[0], ts_img, "Image embedding (512-d)"),
                    (axes[1], ts_env, "Environmental embedding (32-d)"),
                    (axes[2], ts_fus, "Fused representation (544-d)")]:
    for i, c in enumerate(CN):
        mm = y_true[sub] == i
        ax.scatter(ts[mm, 0], ts[mm, 1], s=7, alpha=0.62, color=CLASS_COLORS[c], edgecolors="none", label=PRETTY[c])
    ax.set_title(ttl); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
axes[2].legend(fontsize=7, markerscale=1.8, loc="upper right")
fig.suptitle("t-SNE of the learned representations (2,600 test images)", fontsize=13.5, weight="bold")
save(fig, "fig22_tsne")

# -- FIG 23  The images the model got wrong -----------------------------------
# WHY: aggregate metrics never show WHY an error happened. Displaying the
# actual failures with their true label, prediction and confidence lets a
# domain reader judge whether the model failed on genuinely ambiguous leaves
# or on something a human would have called easily.
from PIL import Image
tix = pd.read_csv(f"{OUT}/test_index.csv")
wrong = np.where(~ok)[0]
wrong = wrong[np.argsort(-conf[wrong])][:15]
fig, axes = plt.subplots(3, 5, figsize=(14.5, 9.6))
for a, wi in zip(axes.ravel(), wrong):
    try:
        a.imshow(Image.open(tix.image_path.iloc[wi]).convert("RGB").resize((240, 240)))
    except Exception:
        a.text(.5, .5, "n/a", ha="center")
    a.set_xticks([]); a.set_yticks([]); a.grid(False)
    a.set_title(f"true {PRETTY[CN[y_true[wi]]]}\npred {PRETTY[CN[y_pred[wi]]]}  ({conf[wi]*100:.1f}%)\n"
                f"{temp[wi]:.1f}C / {hum[wi]:.0f}%RH", fontsize=7.6, color=RED)
for a in axes.ravel()[len(wrong):]:
    a.axis("off")
fig.suptitle("The 15 most confident mistakes on the test set", fontsize=13.5, weight="bold")
save(fig, "fig23_confident_errors")


# =============================================================================
# 7.  WHAT DOES IT COST TO RUN?
# =============================================================================

# -- FIG 24  Parameter budget and measured latency ----------------------------
# WHY: a field-deployable claim has to be paid for in parameters and
# milliseconds. This figure shows the env branch costs ~0.01% of the parameter
# budget -- the cheapest possible place to buy the accuracy it returns.
groups = {"EfficientNet-B0 backbone": sum(p.numel() for p in m.image_branch.backbone.parameters()),
          "Image projection (1280->512)": sum(p.numel() for p in m.image_branch.projection.parameters()),
          "Environmental MLP (2->64->32)": sum(p.numel() for p in m.env_branch.parameters()),
          "Fusion head (544->256->128->9)": sum(p.numel() for p in m.fusion_head.parameters())}
total = sum(groups.values())
lat = []
xi = torch.randn(1, 3, 224, 224); ei = torch.randn(1, 2)
with torch.no_grad():
    for _ in range(5):
        m(xi, ei)
    for _ in range(40):
        t0 = time.perf_counter(); m(xi, ei); lat.append((time.perf_counter() - t0) * 1000)
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
b = axes[0].barh(list(groups), list(groups.values()), color=[GREEN, GREEN_MID, AMBER, BLUE])
axes[0].bar_label(b, labels=[f"{v:,}  ({v/total*100:.2f}%)" for v in groups.values()], fontsize=8, padding=4)
axes[0].set_xscale("log"); axes[0].set_xlabel("Parameters (log scale)")
axes[0].set_title(f"Parameter budget - {total:,} total")
axes[0].tick_params(axis="y", labelsize=8)
axes[1].hist(lat, bins=22, color=BLUE, alpha=.85)
axes[1].axvline(np.median(lat), color=RED, ls="--", lw=1.6)
axes[1].set_xlabel("Latency (ms), batch size 1, CPU"); axes[1].set_ylabel("Runs")
axes[1].set_title(f"Single-image latency\nmedian {np.median(lat):.1f} ms  |  p95 {np.percentile(lat,95):.1f} ms")
axes[2].bar(["Model file\n(FP32)", "Backbone\nactivations", "Batch of 32\ninput tensor"],
            [os.path.getsize("models/best_model.pth") / 1e6, total * 4 / 1e6, 32 * 3 * 224 * 224 * 4 / 1e6],
            color=[GREEN, AMBER, BLUE])
axes[2].set_ylabel("Megabytes"); axes[2].set_title("Memory footprint")
fig.suptitle("Deployment cost", fontsize=13.5, weight="bold")
save(fig, "fig24_cost")
R["params"] = {k: int(v) for k, v in groups.items()}
R["params_total"] = int(total)
R["env_branch_param_share_pct"] = float(groups["Environmental MLP (2->64->32)"] / total * 100)
R["latency_ms_median"] = float(np.median(lat)); R["latency_ms_p95"] = float(np.percentile(lat, 95))
R["batch_throughput_img_per_s"] = meta["img_per_sec"]
R["model_file_mb"] = os.path.getsize("models/best_model.pth") / 1e6


# =============================================================================
# Headline scalars
# =============================================================================
R["test_accuracy"] = float(accuracy_score(y_true, y_pred))
R["macro_f1"] = float(f1_score(y_true, y_pred, average="macro"))
R["weighted_f1"] = float(f1_score(y_true, y_pred, average="weighted"))
R["macro_precision"] = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
R["macro_recall"] = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
R["cohen_kappa"] = float(cohen_kappa_score(y_true, y_pred))
R["mcc"] = float(matthews_corrcoef(y_true, y_pred))
R["test_log_loss"] = float(log_loss(y_true, probs, labels=list(range(NUM_CLASSES))))
R["top2_accuracy"] = float(np.mean([y_true[i] in np.argsort(-probs[i])[:2] for i in range(N)]))
R["top3_accuracy"] = float(np.mean([y_true[i] in np.argsort(-probs[i])[:3] for i in range(N)]))
R["n_test"] = int(N)
R["inference_meta"] = meta
json.dump(R, open(f"{OUT}/results.json", "w"), indent=2)
print(json.dumps({k: v for k, v in R.items() if not isinstance(v, (dict, list))}, indent=2))
print("model figures complete")
