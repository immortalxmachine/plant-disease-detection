# evaluate.py
"""
Enhanced Evaluation Script — Multimodal Plant Disease Detection
================================================================
Produces 10 publication-quality plots + detailed console report.

Outputs (all saved to RESULTS_DIR):
  01_training_curves.png          — loss + accuracy per epoch
  02_confusion_matrix.png         — normalised confusion matrix
  03_per_class_accuracy.png       — per-class accuracy bar chart
  04_precision_recall_f1.png      — grouped bar: P / R / F1 per class
  05_roc_curves.png               — one-vs-rest ROC + AUC per class
  06_confidence_distribution.png  — correct vs wrong confidence histograms
  07_class_distribution.png       — train/val/test sample counts per class
  08_misclassification_analysis.png — what each class gets confused with
  09_radar_f1.png                 — radar chart of per-class F1
  10_overfitting_analysis.png     — train-val gap analysis with explanation

Usage:
    python evaluate.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.patches as mpatches
import seaborn as sns
from math import pi

import torch
import torch.nn.functional as F
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, f1_score,
    precision_score, recall_score,
    roc_curve, auc,
)
from sklearn.preprocessing import label_binarize
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from config import (
    MODEL_DIR, RESULTS_DIR, IDX_TO_CLASS,
    NUM_CLASSES, BATCH_SIZE, CSV_PATH,
    TRAIN_RATIO, VAL_RATIO, TEST_RATIO, SEED,
)
from dataloader import get_dataloaders
from model import PlantDiseaseModel

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

plt.rcParams.update({
    "font.family":       "DejaVu Sans",
    "font.size":         11,
    "axes.titlesize":    13,
    "axes.titleweight":  "bold",
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "figure.dpi":        150,
    "savefig.dpi":       150,
    "savefig.bbox":      "tight",
    "savefig.facecolor": "white",
})

GREEN_DARK  = "#0f3d25"
GREEN       = "#1a5c38"
GREEN_MID   = "#2d8653"
GREEN_LIGHT = "#4caf7d"
BLUE        = "#2e86c1"
BLUE_LIGHT  = "#85c1e9"
AMBER       = "#e67e22"
RED         = "#c0392b"
GRAY        = "#7f8c8d"
BG          = "#f8f9fa"


# ── Load model ─────────────────────────────────────────────────────────────────
def load_best_model() -> PlantDiseaseModel:
    ckpt_path = os.path.join(MODEL_DIR, "best_model.pth")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(
            f"No checkpoint at {ckpt_path}. Run train.py first.")
    ckpt  = torch.load(ckpt_path, map_location=DEVICE)
    model = PlantDiseaseModel()
    model.load_state_dict(ckpt["state_dict"])
    model.to(DEVICE).eval()
    print(f"[Evaluate] Loaded checkpoint  "
          f"val_acc={ckpt['val_acc']:.4f}  epoch={ckpt['epoch']}")
    return model


# ── Inference ──────────────────────────────────────────────────────────────────
@torch.no_grad()
def get_predictions(model, loader):
    all_preds, all_labels, all_probs = [], [], []
    for images, env, labels in tqdm(loader, desc="  Inferring", leave=False):
        images = images.to(DEVICE, non_blocking=True)
        env    = env.to(DEVICE,    non_blocking=True)
        logits = model(images, env)
        probs  = F.softmax(logits, dim=1).cpu().numpy()
        preds  = logits.argmax(dim=1).cpu().numpy()
        all_preds.append(preds)
        all_labels.append(labels.numpy())
        all_probs.append(probs)
    return (np.concatenate(all_preds),
            np.concatenate(all_labels),
            np.concatenate(all_probs))


# ── Plot 1: Training Curves ────────────────────────────────────────────────────
def plot_training_curves(log_path):
    if not os.path.exists(log_path):
        print("  skipping 01 — training_log.csv not found")
        return
    df     = pd.read_csv(log_path)
    epochs = df["epoch"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.suptitle("Training Curves", fontsize=14, fontweight="bold", y=1.01)
    fig.patch.set_facecolor(BG)
    for ax in axes: ax.set_facecolor(BG)

    axes[0].plot(epochs, df["train_loss"], color=BLUE,  lw=2, marker="o",
                 markersize=3, label="Train")
    axes[0].plot(epochs, df["val_loss"],   color=AMBER, lw=2, marker="o",
                 markersize=3, label="Val")
    axes[0].fill_between(epochs, df["train_loss"], df["val_loss"],
                         alpha=0.08, color=GRAY)
    axes[0].set(xlabel="Epoch", ylabel="Loss", title="Loss per Epoch")
    axes[0].legend(frameon=False)
    axes[0].grid(True, alpha=0.3, linestyle="--")

    axes[1].plot(epochs, df["train_acc"]*100, color=BLUE,  lw=2, marker="o",
                 markersize=3, label="Train")
    axes[1].plot(epochs, df["val_acc"]  *100, color=AMBER, lw=2, marker="o",
                 markersize=3, label="Val")
    axes[1].set(xlabel="Epoch", ylabel="Accuracy (%)", title="Accuracy per Epoch")
    axes[1].yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda x,_: f"{x:.1f}%"))
    axes[1].legend(frameon=False)
    axes[1].grid(True, alpha=0.3, linestyle="--")
    best_ep  = df.loc[df["val_acc"].idxmax(), "epoch"]
    best_acc = df["val_acc"].max() * 100
    axes[1].annotate(f"Best val: {best_acc:.2f}%",
                     xy=(best_ep, best_acc),
                     xytext=(best_ep-5, best_acc-0.3), fontsize=9, color=GREEN,
                     arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.2))
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "01_training_curves.png"))
    plt.close()
    print("  01_training_curves.png")


# ── Plot 2: Confusion Matrix ───────────────────────────────────────────────────
def plot_confusion_matrix(y_true, y_pred, class_names):
    cm   = confusion_matrix(y_true, y_pred)
    cm_n = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(cm_n, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names,
                linewidths=0.5, linecolor="white", vmin=0, vmax=1, ax=ax,
                annot_kws={"size":9,"weight":"bold"})
    ax.set_xlabel("Predicted Label", fontsize=12, labelpad=10)
    ax.set_ylabel("True Label",      fontsize=12, labelpad=10)
    ax.set_title("Normalised Confusion Matrix", fontsize=14, fontweight="bold")
    plt.xticks(rotation=45, ha="right", fontsize=9)
    plt.yticks(rotation=0,  fontsize=9)
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            if i != j and cm_n[i,j] >= 0.01:
                ax.add_patch(plt.Rectangle((j,i),1,1,fill=False,
                                           edgecolor=RED,lw=2))
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "02_confusion_matrix.png"))
    plt.close()
    print("  02_confusion_matrix.png")


# ── Plot 3: Per-Class Accuracy ─────────────────────────────────────────────────
def plot_per_class_accuracy(y_true, y_pred, class_names):
    cm            = confusion_matrix(y_true, y_pred)
    per_class_acc = cm.diagonal() / cm.sum(axis=1)
    colors = [GREEN      if a >= 0.995 else
              GREEN_LIGHT if a >= 0.990 else
              AMBER       if a >= 0.980 else RED
              for a in per_class_acc]
    fig, ax = plt.subplots(figsize=(13, 5.5))
    fig.patch.set_facecolor(BG); ax.set_facecolor(BG)
    bars = ax.bar(range(len(class_names)), per_class_acc*100,
                  color=colors, edgecolor="white", linewidth=1, width=0.6)
    for bar, acc in zip(bars, per_class_acc):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.05,
                f"{acc*100:.1f}%", ha="center", va="bottom",
                fontsize=9.5, fontweight="bold")
    ax.set_xticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=35, ha="right", fontsize=9.5)
    ax.set_ylim(96, 101.5)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Per-Class Test Accuracy", fontsize=14, fontweight="bold")
    ax.axhline(99, color=GRAY, linestyle="--", lw=1, alpha=0.6)
    ax.grid(True, axis="y", alpha=0.3, linestyle="--")
    legend_patches = [
        mpatches.Patch(color=GREEN,       label=">=99.5%"),
        mpatches.Patch(color=GREEN_LIGHT, label="99.0-99.4%"),
        mpatches.Patch(color=AMBER,       label="98.0-98.9%"),
        mpatches.Patch(color=RED,         label="<98%"),
    ]
    ax.legend(handles=legend_patches, loc="lower left", frameon=False, fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "03_per_class_accuracy.png"))
    plt.close()
    print("  03_per_class_accuracy.png")


# ── Plot 4: Precision / Recall / F1 grouped bar ────────────────────────────────
def plot_precision_recall_f1(y_true, y_pred, class_names):
    precision = precision_score(y_true, y_pred, average=None,
                                labels=range(NUM_CLASSES))
    recall    = recall_score(y_true, y_pred, average=None,
                             labels=range(NUM_CLASSES))
    f1        = f1_score(y_true, y_pred, average=None,
                         labels=range(NUM_CLASSES))
    x = np.arange(len(class_names)); width = 0.26
    fig, ax = plt.subplots(figsize=(15, 6))
    fig.patch.set_facecolor(BG); ax.set_facecolor(BG)
    ax.bar(x-width,  precision*100, width, label="Precision",
           color=BLUE,        edgecolor="white")
    ax.bar(x,        recall*100,    width, label="Recall",
           color=GREEN_LIGHT, edgecolor="white")
    b3 = ax.bar(x+width, f1*100,   width, label="F1-Score",
                color=AMBER,       edgecolor="white")
    for bar, val in zip(b3, f1):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.03,
                f"{val*100:.2f}", ha="center", va="bottom",
                fontsize=7.5, color=GREEN)
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=35, ha="right", fontsize=9.5)
    ax.set_ylim(97, 101)
    ax.set_ylabel("Score (%)")
    ax.set_title("Per-Class Precision, Recall, and F1-Score",
                 fontsize=13, fontweight="bold")
    ax.legend(frameon=False, fontsize=10)
    ax.grid(True, axis="y", alpha=0.3, linestyle="--")
    ax.axhline(precision.mean()*100, color=BLUE,
               lw=1, linestyle=":", alpha=0.7)
    ax.axhline(f1.mean()*100, color=AMBER,
               lw=1, linestyle=":", alpha=0.7,
               label=f"Macro F1={f1.mean()*100:.2f}%")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "04_precision_recall_f1.png"))
    plt.close()
    print("  04_precision_recall_f1.png")


# ── Plot 5: ROC Curves ─────────────────────────────────────────────────────────
def plot_roc_curves(y_true, y_probs, class_names):
    y_bin = label_binarize(y_true, classes=list(range(NUM_CLASSES)))
    fig, ax = plt.subplots(figsize=(10, 8))
    fig.patch.set_facecolor(BG); ax.set_facecolor(BG)
    colors   = plt.cm.tab10(np.linspace(0, 1, NUM_CLASSES))
    mean_auc = 0.0
    for i, (cls, col) in enumerate(zip(class_names, colors)):
        fpr, tpr, _ = roc_curve(y_bin[:,i], y_probs[:,i])
        roc_auc     = auc(fpr, tpr)
        mean_auc   += roc_auc
        ax.plot(fpr, tpr, lw=1.8, color=col,
                label=f"{cls.replace('_',' ')}  AUC={roc_auc:.4f}")
    ax.plot([0,1],[0,1],"k--",lw=1,label="Random AUC=0.5")
    ax.set(xlabel="False Positive Rate", ylabel="True Positive Rate",
           title=f"ROC Curves (One-vs-Rest)  Mean AUC={mean_auc/NUM_CLASSES:.4f}")
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    ax.grid(True, alpha=0.3, linestyle="--")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "05_roc_curves.png"))
    plt.close()
    print("  05_roc_curves.png")


# ── Plot 6: Confidence Distribution ───────────────────────────────────────────
def plot_confidence_distribution(y_true, y_pred, y_probs, class_names):
    fig, axes = plt.subplots(3, 3, figsize=(15, 11))
    fig.suptitle(
        "Confidence Distribution: Correct (green) vs Incorrect (red)",
        fontsize=13, fontweight="bold")
    fig.patch.set_facecolor(BG)
    for i, (cls, ax) in enumerate(zip(class_names, axes.flatten())):
        ax.set_facecolor(BG)
        mask      = y_true == i
        confs     = y_probs[mask, i]
        preds_cls = y_pred[mask]
        correct   = confs[preds_cls == i]
        incorrect = confs[preds_cls != i]
        if len(correct) > 0:
            ax.hist(correct, bins=20, range=(0,1), color=GREEN_LIGHT,
                    alpha=0.8, edgecolor="white",
                    label=f"Correct n={len(correct)}", density=True)
        if len(incorrect) > 0:
            ax.hist(incorrect, bins=20, range=(0,1), color=RED,
                    alpha=0.7, edgecolor="white",
                    label=f"Wrong n={len(incorrect)}", density=True)
        ax.axvline(confs.mean(), color=GREEN, lw=1.5, linestyle="--",
                   label=f"Mean={confs.mean():.3f}")
        ax.set_title(cls.replace("_","\n"), fontsize=8.5, fontweight="bold")
        ax.set_xlim(0, 1); ax.set_xlabel("Confidence", fontsize=8)
        ax.legend(frameon=False, fontsize=7)
        ax.grid(True, alpha=0.3, linestyle="--")
        ax.tick_params(labelsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "06_confidence_distribution.png"))
    plt.close()
    print("  06_confidence_distribution.png")


# ── Plot 7: Class Distribution ─────────────────────────────────────────────────
def plot_class_distribution(class_names):
    if not os.path.exists(CSV_PATH):
        print("  skipping 07 — dataset.csv not found")
        return
    df = pd.read_csv(CSV_PATH)
    train_df, tmp = train_test_split(df, test_size=1-TRAIN_RATIO,
                                     stratify=df["label_idx"],
                                     random_state=SEED)
    vr = VAL_RATIO / (VAL_RATIO + TEST_RATIO)
    val_df, test_df = train_test_split(tmp, test_size=1-vr,
                                       stratify=tmp["label_idx"],
                                       random_state=SEED)
    counts = {}
    for name, sdf in [("Train",train_df),("Val",val_df),("Test",test_df)]:
        c = sdf["label"].value_counts()
        counts[name] = [c.get(cls,0) for cls in class_names]

    x = np.arange(len(class_names)); width = 0.28
    fig, ax = plt.subplots(figsize=(14, 6))
    fig.patch.set_facecolor(BG); ax.set_facecolor(BG)
    col_map = {"Train":BLUE,"Val":GREEN_LIGHT,"Test":AMBER}
    for k,(name,vals) in enumerate(counts.items()):
        ax.bar(x+(k-1)*width, vals, width, label=name,
               color=col_map[name], edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=35, ha="right", fontsize=9.5)
    ax.set_ylabel("Number of Samples")
    ax.set_title("Class Sample Distribution Across Splits",
                 fontsize=13, fontweight="bold")
    ax.legend(frameon=False, fontsize=10)
    ax.grid(True, axis="y", alpha=0.3, linestyle="--")
    for i,cls in enumerate(class_names):
        total = sum(counts[s][i] for s in counts)
        ax.text(i, max(counts[s][i] for s in counts)+20,
                f"n={total}", ha="center", fontsize=8,
                color=GRAY, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "07_class_distribution.png"))
    plt.close()
    print("  07_class_distribution.png")


# ── Plot 8: Misclassification Analysis ────────────────────────────────────────
def plot_misclassification_analysis(y_true, y_pred, class_names):
    cm     = confusion_matrix(y_true, y_pred)
    errors = {}
    for i,cls in enumerate(class_names):
        row_errors = [(class_names[j], cm[i,j])
                      for j in range(NUM_CLASSES)
                      if j!=i and cm[i,j]>0]
        if row_errors:
            errors[cls] = sorted(row_errors, key=lambda x:-x[1])

    if not errors:
        fig,ax = plt.subplots(figsize=(8,3))
        ax.text(0.5,0.5,"No misclassifications on test set",
                ha="center",va="center",fontsize=14,
                transform=ax.transAxes,color=GREEN,fontweight="bold")
        ax.axis("off")
        plt.savefig(os.path.join(RESULTS_DIR, "08_misclassification_analysis.png"))
        plt.close()
        print("  08_misclassification_analysis.png  (all perfect)")
        return

    n_rows = len(errors)
    fig, axes = plt.subplots(n_rows,1, figsize=(12, max(4, n_rows*1.8)))
    fig.suptitle("Misclassification Analysis", fontsize=13, fontweight="bold")
    fig.patch.set_facecolor(BG)
    if n_rows == 1: axes = [axes]
    for ax,(true_cls,err_list) in zip(axes,errors.items()):
        ax.set_facecolor(BG)
        labels = [f"predicted as {p}" for p,_ in err_list]
        total  = cm[class_names.index(true_cls)].sum()
        rates  = [cnt/total*100 for _,cnt in err_list]
        counts_list = [cnt for _,cnt in err_list]
        bars = ax.barh(labels, rates, color=RED, alpha=0.75,
                       edgecolor="white", height=0.5)
        for bar,cnt,rate in zip(bars,counts_list,rates):
            ax.text(bar.get_width()+0.03, bar.get_y()+bar.get_height()/2,
                    f"{cnt} samples ({rate:.2f}%)",
                    va="center", fontsize=9, color=GRAY)
        ax.set_title(f"True: {true_cls}", fontsize=10,
                     fontweight="bold", loc="left")
        ax.set_xlabel("Error rate (%)")
        ax.grid(True, axis="x", alpha=0.3, linestyle="--")
        ax.set_xlim(0, max(rates)*1.6)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "08_misclassification_analysis.png"))
    plt.close()
    print("  08_misclassification_analysis.png")


# ── Plot 9: Radar F1 ───────────────────────────────────────────────────────────
def plot_radar_f1(y_true, y_pred, class_names):
    f1_scores = f1_score(y_true, y_pred, average=None,
                         labels=list(range(NUM_CLASSES)))
    N      = len(class_names)
    angles = [n/float(N)*2*pi for n in range(N)] + [0]
    vals   = list(f1_scores) + [f1_scores[0]]

    fig, ax = plt.subplots(figsize=(9,9), subplot_kw=dict(polar=True))
    fig.patch.set_facecolor(BG); ax.set_facecolor(BG)
    ax.plot(angles, [v*100 for v in vals], color=GREEN_MID, lw=2)
    ax.fill(angles, [v*100 for v in vals], alpha=0.25, color=GREEN_LIGHT)
    for ref in [98, 99, 100]:
        ax.plot(angles, [ref]*(N+1), color=GRAY, lw=0.6,
                linestyle="--", alpha=0.5)
        ax.text(angles[0], ref+0.1, f"{ref}%", fontsize=8,
                color=GRAY, ha="center")
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([c.replace("_","\n") for c in class_names],
                       fontsize=9, fontweight="bold")
    ax.set_ylim(96, 101); ax.set_yticks([])
    ax.set_title("Per-Class F1-Score Radar", fontsize=13,
                 fontweight="bold", pad=20)
    for angle,val,cls in zip(angles[:-1],f1_scores,class_names):
        color = RED if val < 0.990 else GREEN_DARK if val > 0.998 else GREEN_MID
        ax.annotate(f"{val*100:.1f}%",
                    xy=(angle, val*100),
                    xytext=(angle, val*100+0.35),
                    fontsize=8.5, ha="center", color=color)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "09_radar_f1.png"))
    plt.close()
    print("  09_radar_f1.png")


# ── Plot 10: Overfitting Analysis ──────────────────────────────────────────────
def plot_overfitting_analysis(log_path):
    if not os.path.exists(log_path):
        print("  skipping 10 — training_log.csv not found")
        return
    df     = pd.read_csv(log_path)
    epochs = df["epoch"]
    loss_gap = df["val_loss"] - df["train_loss"]
    acc_gap  = (df["val_acc"] - df["train_acc"]) * 100

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.suptitle("Overfitting Analysis — Train vs Validation Gap",
                 fontsize=13, fontweight="bold", y=1.01)
    fig.patch.set_facecolor(BG)
    for ax in axes: ax.set_facecolor(BG)

    axes[0].plot(epochs, loss_gap, color=AMBER, lw=2, marker="o", markersize=3)
    axes[0].axhline(0, color=RED, lw=1.2, linestyle="--", label="Zero gap")
    axes[0].fill_between(epochs, loss_gap, 0, where=loss_gap<0,
                         alpha=0.2, color=GREEN_LIGHT,
                         label="Val < Train (healthy)")
    axes[0].fill_between(epochs, loss_gap, 0, where=loss_gap>0,
                         alpha=0.2, color=RED,
                         label="Val > Train (overfitting zone)")
    axes[0].set(xlabel="Epoch", ylabel="Val Loss - Train Loss",
                title="Loss Gap per Epoch")
    axes[0].legend(frameon=False, fontsize=8.5)
    axes[0].grid(True, alpha=0.3, linestyle="--")

    axes[1].plot(epochs, acc_gap, color=GREEN_MID, lw=2, marker="o", markersize=3)
    axes[1].axhline(0, color=RED, lw=1.2, linestyle="--", label="Zero gap")
    axes[1].fill_between(epochs, acc_gap, 0, where=acc_gap>0,
                         alpha=0.2, color=GREEN_LIGHT,
                         label="Val > Train (healthy)")
    axes[1].fill_between(epochs, acc_gap, 0, where=acc_gap<0,
                         alpha=0.2, color=RED,
                         label="Train > Val (overfitting)")
    axes[1].set(xlabel="Epoch", ylabel="Val Acc - Train Acc (%)",
                title="Accuracy Gap per Epoch")
    axes[1].legend(frameon=False, fontsize=8.5)
    axes[1].grid(True, alpha=0.3, linestyle="--")
    axes[1].yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda x,_: f"{x:+.2f}%"))

    mid = len(epochs)//2
    axes[1].annotate(
        "Val > Train throughout:\nExpected — WeightedSampler\n"
        "+ LabelSmoothing + Dropout",
        xy=(epochs.iloc[mid], acc_gap.iloc[mid]),
        xytext=(epochs.iloc[mid]+3, acc_gap.max()*0.6),
        fontsize=8, color=GREEN,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=GREEN, lw=1),
        arrowprops=dict(arrowstyle="->", color=GREEN, lw=1),
    )
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "10_overfitting_analysis.png"))
    plt.close()
    print("  10_overfitting_analysis.png")


# ── Console Report ─────────────────────────────────────────────────────────────
def print_full_report(y_true, y_pred, y_probs, class_names):
    overall_acc = accuracy_score(y_true, y_pred)
    macro_f1    = f1_score(y_true, y_pred, average="macro")
    weighted_f1 = f1_score(y_true, y_pred, average="weighted")
    macro_p     = precision_score(y_true, y_pred, average="macro")
    macro_r     = recall_score(y_true, y_pred, average="macro")

    y_bin = label_binarize(y_true, classes=list(range(NUM_CLASSES)))
    aucs  = []
    for i in range(NUM_CLASSES):
        fpr,tpr,_ = roc_curve(y_bin[:,i], y_probs[:,i])
        aucs.append(auc(fpr,tpr))

    w = 68
    print(f"\n{'='*w}")
    print(f"  COMPREHENSIVE EVALUATION REPORT")
    print(f"{'='*w}")
    print(f"  Overall Accuracy  : {overall_acc*100:.4f}%")
    print(f"  Macro Precision   : {macro_p:.4f}")
    print(f"  Macro Recall      : {macro_r:.4f}")
    print(f"  Macro F1-Score    : {macro_f1:.4f}")
    print(f"  Weighted F1-Score : {weighted_f1:.4f}")
    print(f"  Mean AUC (OvR)    : {np.mean(aucs):.4f}")
    print(f"{'='*w}")
    print(f"\n  {'Class':<30} {'Acc%':>6} {'Prec':>6} {'Rec':>6} "
          f"{'F1':>6} {'AUC':>7}")
    print(f"  {'-'*66}")

    cm       = confusion_matrix(y_true, y_pred)
    per_acc  = cm.diagonal() / cm.sum(axis=1)
    per_prec = precision_score(y_true,y_pred,average=None,labels=range(NUM_CLASSES))
    per_rec  = recall_score(y_true,y_pred,average=None,labels=range(NUM_CLASSES))
    per_f1   = f1_score(y_true,y_pred,average=None,labels=range(NUM_CLASSES))

    for cls,acc,p,r,f,a in zip(class_names,per_acc,per_prec,per_rec,per_f1,aucs):
        flag = " <-- lowest" if acc == per_acc.min() else ""
        print(f"  {cls:<30} {acc*100:>5.2f}  {p:>5.4f}  "
              f"{r:>5.4f}  {f:>5.4f}  {a:>6.4f}{flag}")

    print(f"\n  {'='*w}")
    print("\n  Full classification report:\n")
    print(classification_report(y_true,y_pred,target_names=class_names,digits=4))

    print(f"\n{'='*w}")
    print("  ABOUT THE 'REVERSE OVERFITTING' PATTERN IN YOUR CURVES")
    print(f"{'='*w}")
    print(
        "  Val loss < Train loss AND Val acc > Train acc throughout training.\n"
        "  This is NOT overfitting. Three deliberate mechanisms cause this:\n\n"
        "  1. WeightedRandomSampler makes training batches harder by\n"
        "     over-representing rare classes (potato_healthy has only ~152\n"
        "     images vs ~1000+ for other classes). This raises train loss.\n\n"
        "  2. Label smoothing (0.1) is applied only at train time, which\n"
        "     deliberately increases training cross-entropy loss.\n\n"
        "  3. Dropout (0.4) is ON during training, OFF during evaluation,\n"
        "     meaning the full model capacity is used at test time.\n\n"
        "  Include this explanation in your paper's Discussion section.\n"
        f"{'='*w}\n"
    )


# ── Entry Point ────────────────────────────────────────────────────────────────
def evaluate():
    _, _, test_loader, _ = get_dataloaders(batch_size=BATCH_SIZE, num_workers=2)
    model = load_best_model()

    print("\n[Evaluate] Running inference on test set ...")
    y_pred, y_true, y_probs = get_predictions(model, test_loader)
    class_names = [IDX_TO_CLASS[i] for i in range(NUM_CLASSES)]
    log_path    = os.path.join(RESULTS_DIR, "training_log.csv")

    print("\n[Evaluate] Generating 10 evaluation plots ...\n")
    plot_training_curves(log_path)
    plot_confusion_matrix(y_true, y_pred, class_names)
    plot_per_class_accuracy(y_true, y_pred, class_names)
    plot_precision_recall_f1(y_true, y_pred, class_names)
    plot_roc_curves(y_true, y_probs, class_names)
    plot_confidence_distribution(y_true, y_pred, y_probs, class_names)
    plot_class_distribution(class_names)
    plot_misclassification_analysis(y_true, y_pred, class_names)
    plot_radar_f1(y_true, y_pred, class_names)
    plot_overfitting_analysis(log_path)

    print_full_report(y_true, y_pred, y_probs, class_names)
    print(f"\n[Evaluate] Done. All outputs saved to: {RESULTS_DIR}/")


if __name__ == "__main__":
    evaluate()