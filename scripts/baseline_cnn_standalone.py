# baseline_cnn_standalone.py
"""
Standalone Image-Only CNN Baseline
====================================
100% independent from the main project.
Does NOT import anything from config.py, model.py, dataloader.py etc.

Just point it at the same PlantifyDr raw_images folder and run.

All outputs saved to:  results/baseline/
  baseline_training_curves.png
  baseline_confusion_matrix.png
  baseline_per_class_accuracy.png
  baseline_report.txt

Usage:
    python baseline_cnn_standalone.py
    
On Colab, add this cell:
    !python baseline_cnn_standalone.py
"""

# -- run from anywhere: project root is the cwd, src/ is importable --
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path.insert(0, _os.path.join(_ROOT, "src"))
_os.chdir(_ROOT)

import os
import copy
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
import torchvision.models as tvm
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, f1_score,
)
from tqdm import tqdm

# ─────────────────────────────────────────────────────────────────────────────
# ★  ONLY THING YOU NEED TO CHANGE
#    Point this to your raw_images folder (same one the main project uses)
# ─────────────────────────────────────────────────────────────────────────────
RAW_IMAGE_DIR = "data/raw_images"   # ← change if your path is different
                                    # On Colab:
                                    # "/content/drive/MyDrive/plant_disease_detection/data/raw_images"

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG  (completely independent — no import from config.py)
# ─────────────────────────────────────────────────────────────────────────────
OUTPUT_DIR   = "results/baseline"   # all outputs go here, separate from main project
IMAGE_SIZE   = 224
BATCH_SIZE   = 32                   # set to 64 on Colab GPU
NUM_EPOCHS   = 30
LR           = 1e-4
WEIGHT_DECAY = 1e-4
DROPOUT      = 0.4
FEAT_DIM     = 512
HIDDEN       = 256
TRAIN_RATIO  = 0.70
VAL_RATIO    = 0.15
TEST_RATIO   = 0.15
SEED         = 42                   # same seed = same train/val/test split as main project

os.makedirs(OUTPUT_DIR, exist_ok=True)
torch.manual_seed(SEED)
np.random.seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[Baseline CNN] Device: {DEVICE}")

# ── Disease map (same 9 classes as main project) ──────────────────────────────
DISEASE_MAP = {
    "Tomato___Early_blight":         "tomato_early_blight",
    "Tomato___Late_blight":          "tomato_late_blight",
    "Tomato___Leaf_Mold":            "tomato_leaf_mold",
    "Pepper,_bell___Bacterial_spot": "pepper_bacterial_spot",
    "Pepper,_bell___healthy":        "pepper_healthy",
    "Potato___Early_blight":         "potato_early_blight",
    "Potato___Late_blight":          "potato_late_blight",
    "Tomato___healthy":              "tomato_healthy",
    "Potato___healthy":              "potato_healthy",
}
CLASS_NAMES  = sorted(set(DISEASE_MAP.values()))
NUM_CLASSES  = len(CLASS_NAMES)
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASS_NAMES)}
IDX_TO_CLASS = {i: c for c, i in CLASS_TO_IDX.items()}
VALID_EXTS   = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — Build image-only dataframe (no env features)
# ─────────────────────────────────────────────────────────────────────────────

def build_image_dataframe():
    records = []
    folders = [d for d in os.listdir(RAW_IMAGE_DIR)
               if os.path.isdir(os.path.join(RAW_IMAGE_DIR, d))]

    print(f"\n[Step 1] Scanning {len(folders)} folders in {RAW_IMAGE_DIR}")
    for folder in sorted(folders):
        if folder not in DISEASE_MAP:
            print(f"  skip: {folder}")
            continue
        label = DISEASE_MAP[folder]
        idx   = CLASS_TO_IDX[label]
        path  = os.path.join(RAW_IMAGE_DIR, folder)
        imgs  = [f for f in os.listdir(path) if os.path.splitext(f)[1] in VALID_EXTS]
        print(f"  ✔  {folder:50s} → {label:30s} ({len(imgs)} images)")
        for img in imgs:
            records.append({
                "image_path": os.path.join(path, img),
                "label":      label,
                "label_idx":  idx,
            })

    df = pd.DataFrame(records).sample(frac=1, random_state=SEED).reset_index(drop=True)
    print(f"\n  Total: {len(df)} images across {NUM_CLASSES} classes")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — Dataset & DataLoaders (image only, no env)
# ─────────────────────────────────────────────────────────────────────────────

class ImageOnlyDataset(Dataset):
    def __init__(self, df, transform=None):
        self.df        = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row   = self.df.iloc[idx]
        image = Image.open(row["image_path"]).convert("RGB")
        if self.transform:
            image = self.transform(image)
        label = torch.tensor(int(row["label_idx"]), dtype=torch.long)
        return image, label


def get_transforms():
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ColorJitter(brightness=0.3, contrast=0.3,
                               saturation=0.3, hue=0.1),
        transforms.RandomRotation(30),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize(int(IMAGE_SIZE * 1.1)),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])
    return train_tf, eval_tf


def get_dataloaders(df):
    train_tf, eval_tf = get_transforms()

    train_df, tmp    = train_test_split(df, test_size=1 - TRAIN_RATIO,
                                        stratify=df["label_idx"], random_state=SEED)
    vr               = VAL_RATIO / (VAL_RATIO + TEST_RATIO)
    val_df, test_df  = train_test_split(tmp, test_size=1 - vr,
                                        stratify=tmp["label_idx"], random_state=SEED)

    print(f"\n[Step 2] Split → Train:{len(train_df)}  Val:{len(val_df)}  Test:{len(test_df)}")

    # Weighted sampler for class imbalance
    counts = train_df["label_idx"].value_counts().sort_index()
    cw     = 1.0 / counts.values.astype(float)
    sw     = cw[train_df["label_idx"].values]
    sampler = WeightedRandomSampler(torch.tensor(sw, dtype=torch.float64),
                                    len(train_df), replacement=True)

    train_loader = DataLoader(ImageOnlyDataset(train_df, train_tf),
                              batch_size=BATCH_SIZE, sampler=sampler,
                              num_workers=2, pin_memory=True)
    val_loader   = DataLoader(ImageOnlyDataset(val_df,   eval_tf),
                              batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=2, pin_memory=True)
    test_loader  = DataLoader(ImageOnlyDataset(test_df,  eval_tf),
                              batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=2, pin_memory=True)

    # Class weights tensor for loss
    ca   = df["label_idx"].value_counts().sort_index()
    cw2  = 1.0 / ca.values.astype(float)
    cw2  = cw2 / cw2.sum() * NUM_CLASSES
    return train_loader, val_loader, test_loader, torch.tensor(cw2, dtype=torch.float32)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — Image-Only CNN model (EfficientNet-B0 + classifier head)
#          No env branch. No fusion. Pure image classification.
# ─────────────────────────────────────────────────────────────────────────────

class ImageOnlyCNN(nn.Module):
    """
    Standard CNN plant disease classifier.
    EfficientNet-B0 backbone → projection → dense classifier.
    This is what most existing papers use — no environmental data.
    """
    def __init__(self, n_classes=NUM_CLASSES,
                 feat_dim=FEAT_DIM, hidden=HIDDEN, dropout=DROPOUT):
        super().__init__()

        # Pretrained backbone
        base = tvm.efficientnet_b0(weights=tvm.EfficientNet_B0_Weights.IMAGENET1K_V1)
        in_features      = base.classifier[1].in_features
        base.classifier  = nn.Identity()
        self.backbone    = base

        # Projection head
        self.projection = nn.Sequential(
            nn.Linear(in_features, feat_dim),
            nn.BatchNorm1d(feat_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

        # Classifier (same depth as main project's fusion head — fair comparison)
        self.classifier = nn.Sequential(
            nn.Linear(feat_dim, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.BatchNorm1d(hidden // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout / 2),
            nn.Linear(hidden // 2, n_classes),
        )

    def forward(self, x):
        features = self.backbone(x)
        features = self.projection(features)
        return self.classifier(features)

    def freeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad = False

    def unfreeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad = True

    def parameter_groups(self, lr_backbone=1e-5, lr_head=1e-4):
        bp = list(self.backbone.parameters())
        hp = list(self.projection.parameters()) + list(self.classifier.parameters())
        return [{"params": bp, "lr": lr_backbone},
                {"params": hp, "lr": lr_head}]


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 — Training loop
# ─────────────────────────────────────────────────────────────────────────────

def run_epoch(model, loader, criterion, optimizer, phase):
    is_train = phase == "train"
    model.train() if is_train else model.eval()
    loss_sum = correct = total = 0

    with torch.set_grad_enabled(is_train):
        for images, labels in tqdm(loader, desc=f"  {phase}", leave=False):
            images = images.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)
            logits = model(images)
            loss   = criterion(logits, labels)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()

            loss_sum += loss.item() * images.size(0)
            correct  += (logits.argmax(1) == labels).sum().item()
            total    += images.size(0)

    return loss_sum / total, correct / total


def train(model, train_loader, val_loader, class_weights):
    criterion = nn.CrossEntropyLoss(
        weight=class_weights.to(DEVICE), label_smoothing=0.1
    )
    history = {"train_loss": [], "val_loss": [],
               "train_acc":  [], "val_acc":  []}

    # ── Phase 1: warm up head only ────────────────────────────────────────
    print("\n[Phase 1] Backbone frozen — 5 warm-up epochs")
    model.freeze_backbone()
    opt_wu = AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                   lr=LR * 5, weight_decay=WEIGHT_DECAY)
    for ep in range(1, 6):
        tl, ta = run_epoch(model, train_loader, criterion, opt_wu, "train")
        vl, va = run_epoch(model, val_loader,   criterion, None,   "val")
        print(f"  Ep {ep:02d} | Train {ta:.4f} | Val {va:.4f}")

    # ── Phase 2: full fine-tune ───────────────────────────────────────────
    print(f"\n[Phase 2] Full fine-tune — up to {NUM_EPOCHS} epochs")
    model.unfreeze_backbone()
    optimizer  = AdamW(model.parameter_groups(lr_backbone=LR / 10, lr_head=LR),
                       weight_decay=WEIGHT_DECAY)
    scheduler  = CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS, eta_min=1e-7)
    best_val   = 0.0
    best_w     = None
    patience   = 0

    for ep in range(1, NUM_EPOCHS + 1):
        t0 = time.time()
        tl, ta = run_epoch(model, train_loader, criterion, optimizer, "train")
        vl, va = run_epoch(model, val_loader,   criterion, None,      "val")
        scheduler.step()
        elapsed = time.time() - t0

        history["train_loss"].append(tl)
        history["val_loss"].append(vl)
        history["train_acc"].append(ta)
        history["val_acc"].append(va)

        print(f"  Ep {ep:03d}/{NUM_EPOCHS} | "
              f"TL={tl:.4f} TA={ta:.4f} | "
              f"VL={vl:.4f} VA={va:.4f} | {elapsed:.0f}s")

        if va > best_val:
            best_val = va
            best_w   = copy.deepcopy(model.state_dict())
            patience = 0
            print(f"  ✅ Best val acc: {best_val:.4f}")
        else:
            patience += 1
            if patience >= 7:
                print(f"  Early stopping at epoch {ep}")
                break

    model.load_state_dict(best_w)
    return model, history


# ─────────────────────────────────────────────────────────────────────────────
# STEP 5 — Evaluate & save results
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(model, test_loader):
    model.eval()
    all_preds, all_labels = [], []
    for images, labels in tqdm(test_loader, desc="  Testing", leave=False):
        images = images.to(DEVICE)
        preds  = model(images).argmax(1).cpu().numpy()
        all_preds.append(preds)
        all_labels.append(labels.numpy())
    return np.concatenate(all_preds), np.concatenate(all_labels)


def save_training_curves(history):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Baseline CNN (Image Only) — Training Curves",
                 fontsize=13, fontweight="bold")
    epochs = range(1, len(history["val_acc"]) + 1)

    axes[0].plot(epochs, history["train_loss"], label="Train", marker="o", markersize=3)
    axes[0].plot(epochs, history["val_loss"],   label="Val",   marker="o", markersize=3)
    axes[0].set(xlabel="Epoch", ylabel="Loss", title="Loss")
    axes[0].legend(); axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, [a * 100 for a in history["train_acc"]],
                 label="Train", marker="o", markersize=3)
    axes[1].plot(epochs, [a * 100 for a in history["val_acc"]],
                 label="Val",   marker="o", markersize=3)
    axes[1].set(xlabel="Epoch", ylabel="Accuracy (%)", title="Accuracy")
    axes[1].legend(); axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "baseline_training_curves.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"  → {out}")


def save_confusion_matrix(y_true, y_pred):
    cm   = confusion_matrix(y_true, y_pred)
    cm_n = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(cm_n, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
                linewidths=0.5, ax=ax)
    ax.set(xlabel="Predicted", ylabel="True",
           title="Baseline CNN — Normalised Confusion Matrix")
    plt.xticks(rotation=45, ha="right", fontsize=9)
    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "baseline_confusion_matrix.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"  → {out}")


def save_per_class_accuracy(y_true, y_pred):
    cm          = confusion_matrix(y_true, y_pred)
    per_class   = cm.diagonal() / cm.sum(axis=1)
    colors      = ["#2ecc71" if a >= 0.8 else "#e67e22" if a >= 0.6
                   else "#e74c3c" for a in per_class]

    fig, ax = plt.subplots(figsize=(12, 5))
    bars = ax.bar(CLASS_NAMES, per_class * 100, color=colors, edgecolor="white")
    for bar, a in zip(bars, per_class):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.5,
                f"{a*100:.1f}%",
                ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_ylim(0, 115)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Baseline CNN (Image Only) — Per-Class Accuracy",
                 fontweight="bold")
    ax.axhline(80, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)
    plt.xticks(rotation=40, ha="right", fontsize=9)
    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "baseline_per_class_accuracy.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"  → {out}")


def save_report(y_true, y_pred):
    acc        = accuracy_score(y_true, y_pred)
    macro_f1   = f1_score(y_true, y_pred, average="macro")
    weighted_f1= f1_score(y_true, y_pred, average="weighted")
    report     = classification_report(y_true, y_pred,
                                       target_names=CLASS_NAMES, digits=4)

    lines = [
        "=" * 55,
        "  BASELINE CNN (IMAGE ONLY) — RESULTS",
        "  For comparison against: CNN + Environmental Features",
        "=" * 55,
        f"  Overall Accuracy : {acc*100:.2f}%",
        f"  Macro F1         : {macro_f1:.4f}",
        f"  Weighted F1      : {weighted_f1:.4f}",
        "",
        "Per-Class Report:",
        report,
        "=" * 55,
        "",
        "NOTE: Compare these numbers against your main model's",
        "results to quantify the contribution of environmental",
        "features. The delta between the two models is your",
        "key research finding.",
        "=" * 55,
    ]
    text = "\n".join(lines)
    out  = os.path.join(OUTPUT_DIR, "baseline_report.txt")
    with open(out, "w") as f:
        f.write(text)
    print(f"  → {out}")
    print("\n" + text)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("\n" + "=" * 55)
    print("  STANDALONE BASELINE CNN — Image Only")
    print("  No dependency on any existing project file")
    print("=" * 55)

    # Build dataframe
    df = build_image_dataframe()

    # DataLoaders
    train_loader, val_loader, test_loader, class_weights = get_dataloaders(df)

    # Model
    model = ImageOnlyCNN().to(DEVICE)
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n[Model] Total params: {total:,} | Trainable: {trainable:,}")

    # Train
    model, history = train(model, train_loader, val_loader, class_weights)

    # Save checkpoint
    ckpt_path = os.path.join(OUTPUT_DIR, "baseline_model.pth")
    torch.save({"state_dict": model.state_dict(),
                "val_acc":    max(history["val_acc"])}, ckpt_path)
    print(f"\n  Model saved → {ckpt_path}")

    # Evaluate on test set
    print("\n[Step 5] Evaluating on test set...")
    y_pred, y_true = evaluate(model, test_loader)

    # Save all outputs
    print("\n[Step 6] Saving results to results/baseline/ ...")
    save_training_curves(history)
    save_confusion_matrix(y_true, y_pred)
    save_per_class_accuracy(y_true, y_pred)
    save_report(y_true, y_pred)

    print(f"\n✅ Done. All files saved to: {OUTPUT_DIR}/")
    print("   Compare baseline_report.txt against your main model's results.")


if __name__ == "__main__":
    main()
