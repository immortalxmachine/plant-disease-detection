# generate_baseline_report.py
"""
Completes the ONE task that crashed in baseline_cnn_standalone_1.py:
  writing  results/baseline/baseline_report.txt

What crashed:
    save_report() tried to write Unicode characters (arrows, em-dashes)
    using Windows default cp1252 encoding -> UnicodeEncodeError.
    All 4 graphs were already saved before the crash.

What this file does:
    1. Reloads the trained checkpoint  (results/baseline/baseline_model.pth)
    2. Rescans raw_images/ to rebuild CLASS_NAMES  (same as training)
    3. Rebuilds the EXACT same test split using SEED=42  (identical to training)
    4. Runs one inference pass on the test set
    5. Writes baseline_report.txt with encoding='utf-8' and ascii-safe symbols

No retraining. Runs in ~2-5 minutes on CPU.
"""

# -- run from anywhere: project root is the cwd, src/ is importable --
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path.insert(0, _os.path.join(_ROOT, "src"))
_os.chdir(_ROOT)

import os
import warnings
import numpy as np
import pandas as pd
from PIL import Image, ImageFile

import torch
import torch.nn as nn
import torchvision.models as tvm
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, f1_score, precision_score, recall_score,
)
from tqdm import tqdm

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG  — must match exactly what baseline_cnn_standalone_1.py used
# ─────────────────────────────────────────────────────────────────────────────
RAW_IMAGE_DIR = "data/raw_images"
OUTPUT_DIR    = "results/baseline"
CHECKPOINT    = os.path.join(OUTPUT_DIR, "baseline_model.pth")
IMAGE_SIZE    = 224
BATCH_SIZE    = 16          # same as CPU run
TRAIN_RATIO   = 0.70
VAL_RATIO     = 0.15
TEST_RATIO    = 0.15
SEED          = 42          # CRITICAL — must match training seed for same split
FEAT_DIM      = 512
HIDDEN        = 256
DROPOUT       = 0.4
VALID_EXTS    = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(SEED)
np.random.seed(SEED)
print(f"[Report Generator] Device: {DEVICE}")

# ── Step 1: scan folders (rebuilds CLASS_NAMES identical to training) ─────────
print(f"\n[Step 1] Scanning '{RAW_IMAGE_DIR}' to rebuild class list ...")
folders = sorted([
    d for d in os.listdir(RAW_IMAGE_DIR)
    if os.path.isdir(os.path.join(RAW_IMAGE_DIR, d))
])
CLASS_NAMES  = folders
NUM_CLASSES  = len(CLASS_NAMES)
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASS_NAMES)}

records = []
for folder in CLASS_NAMES:
    idx  = CLASS_TO_IDX[folder]
    path = os.path.join(RAW_IMAGE_DIR, folder)
    imgs = [f for f in os.listdir(path) if os.path.splitext(f)[1] in VALID_EXTS]
    for img in imgs:
        records.append({"image_path": os.path.join(path, img), "label_idx": idx})

df = pd.DataFrame(records).sample(frac=1, random_state=SEED).reset_index(drop=True)
print(f"   {len(df):,} images  |  {NUM_CLASSES} classes: {CLASS_NAMES}")

# ── Step 2: rebuild EXACT same test split (SEED=42 guarantees this) ──────────
print("\n[Step 2] Rebuilding test split (SEED=42) ...")
_, tmp      = train_test_split(df, test_size=1 - TRAIN_RATIO,
                               stratify=df["label_idx"], random_state=SEED)
vr          = VAL_RATIO / (VAL_RATIO + TEST_RATIO)
_, test_df  = train_test_split(tmp, test_size=1 - vr,
                               stratify=tmp["label_idx"], random_state=SEED)
print(f"   Test set: {len(test_df):,} images")

# ── Dataset ───────────────────────────────────────────────────────────────────
class ImageOnlyDataset(Dataset):
    def __init__(self, df, transform=None):
        self.image_paths = df["image_path"].values
        self.labels      = df["label_idx"].values.astype("int64")
        self.transform   = transform
        self._bad        = set()

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        path = self.image_paths[idx]
        try:
            with Image.open(path) as raw:
                img = raw.convert("RGB")
                img.load()
        except Exception as e:
            if path not in self._bad:
                warnings.warn(f"[Dataset] bad image {path}: {e}")
                self._bad.add(path)
            img = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), (0, 0, 0))
        if self.transform:
            img = self.transform(img)
        return img, torch.tensor(int(self.labels[idx]), dtype=torch.long)

eval_tf = transforms.Compose([
    transforms.Resize(int(IMAGE_SIZE * 1.1)),
    transforms.CenterCrop(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
test_loader = DataLoader(
    ImageOnlyDataset(test_df, eval_tf),
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,      # single-process — safe on Windows low-RAM
    pin_memory=False,
)

# ── Step 3: reload model ──────────────────────────────────────────────────────
print(f"\n[Step 3] Loading checkpoint: {CHECKPOINT}")
if not os.path.exists(CHECKPOINT):
    raise FileNotFoundError(
        f"Checkpoint not found: {CHECKPOINT}\n"
        "Make sure baseline_cnn_standalone_1.py completed training first."
    )

class ImageOnlyCNN(nn.Module):
    def __init__(self, n_classes, feat_dim=FEAT_DIM, hidden=HIDDEN, dropout=DROPOUT):
        super().__init__()
        base            = tvm.efficientnet_b0(weights=None)   # no download needed
        in_features     = base.classifier[1].in_features
        base.classifier = nn.Identity()
        self.backbone   = base
        self.projection = nn.Sequential(
            nn.Linear(in_features, feat_dim), nn.BatchNorm1d(feat_dim),
            nn.ReLU(inplace=True), nn.Dropout(dropout),
        )
        self.classifier = nn.Sequential(
            nn.Linear(feat_dim, hidden),      nn.BatchNorm1d(hidden),
            nn.ReLU(inplace=True),            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),   nn.BatchNorm1d(hidden // 2),
            nn.ReLU(inplace=True),            nn.Dropout(dropout / 2),
            nn.Linear(hidden // 2, n_classes),
        )
    def forward(self, x):
        return self.classifier(self.projection(self.backbone(x)))

ckpt  = torch.load(CHECKPOINT, map_location=DEVICE)
model = ImageOnlyCNN(n_classes=NUM_CLASSES).to(DEVICE)
model.load_state_dict(ckpt["state_dict"])
print(f"   Loaded.  Best val acc from training: {ckpt.get('val_acc', 'N/A')}")

# ── Step 4: inference on test set ─────────────────────────────────────────────
print("\n[Step 4] Running inference on test set ...")

@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    all_preds, all_labels = [], []
    for images, labels in tqdm(loader, desc="  Evaluating"):
        images = images.to(DEVICE)
        preds  = model(images).argmax(1).cpu().numpy()
        all_preds.append(preds)
        all_labels.append(labels.numpy())
    return np.concatenate(all_preds), np.concatenate(all_labels)

y_pred, y_true = evaluate(model, test_loader)

# ── Step 5: write report (ascii-safe, explicit utf-8) ─────────────────────────
print("\n[Step 5] Writing report ...")

acc    = accuracy_score(y_true, y_pred)
mac_f1 = f1_score(       y_true, y_pred, average="macro",    zero_division=0)
wt_f1  = f1_score(       y_true, y_pred, average="weighted", zero_division=0)
mac_p  = precision_score(y_true, y_pred, average="macro",    zero_division=0)
wt_p   = precision_score(y_true, y_pred, average="weighted", zero_division=0)
mac_r  = recall_score(   y_true, y_pred, average="macro",    zero_division=0)
wt_r   = recall_score(   y_true, y_pred, average="weighted", zero_division=0)
report = classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=4)

lines = [
    "=" * 62,
    "  BASELINE CNN (IMAGE ONLY) -- RESULTS",
    f"  Dataset  : {RAW_IMAGE_DIR}  ({NUM_CLASSES} classes)",
    "  Model    : EfficientNet-B0 -> projection(512) -> classifier",
    "  Compare  : CNN + Environmental Features (main model)",
    "=" * 62,
    f"  Overall Accuracy    : {acc*100:.2f}%",
    "",
    f"  Macro   Precision   : {mac_p:.4f}",
    f"  Macro   Recall      : {mac_r:.4f}",
    f"  Macro   F1          : {mac_f1:.4f}",
    "",
    f"  Weighted Precision  : {wt_p:.4f}",
    f"  Weighted Recall     : {wt_r:.4f}",
    f"  Weighted F1         : {wt_f1:.4f}",
    "",
    "Per-Class Breakdown:",
    report,
    "=" * 62,
    "  Delta-metrics vs main model (fill in after running main model):",
    "    Delta Accuracy  = main_acc  - baseline_acc",
    "    Delta Macro F1  = main_f1   - baseline_f1",
    "    Delta Precision = main_prec - baseline_prec",
    "    Delta Recall    = main_rec  - baseline_rec",
    "=" * 62,
]
text = "\n".join(lines)

out = os.path.join(OUTPUT_DIR, "baseline_report.txt")
with open(out, "w", encoding="utf-8") as f:    # explicit utf-8 -- safe on Windows
    f.write(text)

print(f"\n   Saved -> {out}")
print("\n" + text)
print(f"\n[Done] baseline_report.txt written successfully.")
