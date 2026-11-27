# baseline_cnn_standalone_1.py
"""
Standalone Image-Only CNN Baseline  —  Folder-Based Dataset + CUDA
====================================================================
100% independent from the main project.
Does NOT import anything from config.py, model.py, dataloader.py etc.

Dataset : raw_images/<ClassName>/<image.jpg>  — auto-scans ALL subfolders.
          No CSV required. Works with the PlantifyDr folder layout (one subfolder per class).
Model   : EfficientNet-B0 (ImageNet pretrained) → projection head → classifier
          Pure image classification — no environmental branch, no fusion.

CUDA optimisations applied:
  ✔  torch.backends.cudnn.benchmark = True  — fastest cuDNN kernel per input size
  ✔  pin_memory=True  (CUDA) / False (CPU)  — fast CPU→GPU DMA transfer
  ✔  non_blocking=True on .to(DEVICE)       — overlaps H2D transfer with compute
  ✔  num_workers auto-scaled to CPU count   — keeps GPU fed without OOM
  ✔  torch.cuda.amp  (AMP / mixed-precision) — ~1.5–2× speedup on Ampere+
  ✔  GradScaler for AMP loss scaling        — prevents FP16 underflow

DataLoader robustness fixes (ported from main project dataloader.py):
  ✔  ImageFile.LOAD_TRUNCATED_IMAGES        — tolerates partial downloads
  ✔  img.load() inside with-block           — forces decode before file closes
  ✔  try/except → black tensor fallback     — one bad image never kills epoch
  ✔  persistent_workers=True                — no respawn freeze between phases
  ✔  prefetch_factor=2                      — tuned to worker count
  ✔  Pre-scan utility                       — warns about corrupt images early

All outputs saved to:  results/baseline/
  baseline_training_curves.png
  baseline_confusion_matrix.png
  baseline_per_class_accuracy.png
  baseline_per_class_precision_recall.png
  baseline_report.txt
  baseline_model.pth

Usage:
    python baseline_cnn_standalone_1.py

On Colab:
    !python baseline_cnn_standalone_1.py
"""

# -- run from anywhere: project root is the cwd, src/ is importable --
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path.insert(0, _os.path.join(_ROOT, "src"))
_os.chdir(_ROOT)

import os
import copy
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
import torchvision.models as tvm
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from PIL import Image, ImageFile
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, f1_score, precision_score, recall_score,
)
from tqdm import tqdm

# ── PIL robustness ─────────────────────────────────────────────────────────────
# Tolerate partially-downloaded images instead of crashing
ImageFile.LOAD_TRUNCATED_IMAGES = True
# Suppress DecompressionBomb warnings for large images
Image.MAX_IMAGE_PIXELS = None

# ─────────────────────────────────────────────────────────────────────────────
# ★  ONLY THING YOU MAY NEED TO CHANGE
#    Point RAW_IMAGE_DIR at your raw_images folder.
#    Every direct subfolder becomes one class — no mapping file needed.
# ─────────────────────────────────────────────────────────────────────────────
RAW_IMAGE_DIR = "data/raw_images"
# On Colab:
# RAW_IMAGE_DIR = "/content/drive/MyDrive/plant_disease/data/raw_images"

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG  (no import from config.py — fully standalone)
# ─────────────────────────────────────────────────────────────────────────────
OUTPUT_DIR   = "results/baseline"
IMAGE_SIZE   = 224
BATCH_SIZE   = 64       # overridden below: 16 on CPU, 64 on CUDA
NUM_EPOCHS   = 30
LR           = 1e-4
WEIGHT_DECAY = 1e-4
DROPOUT      = 0.4
FEAT_DIM     = 512
HIDDEN       = 256
TRAIN_RATIO  = 0.70
VAL_RATIO    = 0.15
TEST_RATIO   = 0.15
SEED         = 42       # same seed → same train/val/test split as main project
VALID_EXTS   = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}

os.makedirs(OUTPUT_DIR, exist_ok=True)
torch.manual_seed(SEED)
np.random.seed(SEED)

# ── CUDA setup ─────────────────────────────────────────────────────────────────
DEVICE    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_CUDA  = DEVICE.type == "cuda"
USE_AMP   = USE_CUDA   # mixed-precision only makes sense on GPU

if USE_CUDA:
    # Let cuDNN auto-tune the fastest convolution kernel for our fixed input size.
    # Costs a few extra seconds on the very first batch, saves time every batch after.
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False  # benchmark=True requires this

    gpu_name = torch.cuda.get_device_name(0)
    gpu_mem  = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"[Baseline CNN] Device : {gpu_name}  ({gpu_mem:.1f} GB VRAM)")
    print(f"               AMP    : {'enabled' if USE_AMP else 'disabled'}")
    print(f"               cuDNN  : benchmark=True, deterministic=False")
else:
    print(f"[Baseline CNN] Device : CPU  (no CUDA found — training will be slow)")
    print(f"               Tip    : set runtime to GPU in Colab for ~20× speedup")

# ── CPU RAM safety overrides ──────────────────────────────────────────────
# On CPU, each worker subprocess buffers its own prefetch data in RAM:
#   2 workers x 2 prefetch x 64 images x ~600 KB  ≈  150 MB consumed
#   BEFORE the model even initialises — enough to OOM a low-RAM machine:
#   RuntimeError: not enough memory: you tried to allocate N bytes
#
# Fix applied automatically when CUDA is unavailable:
#   num_workers=0  → single-process loading, zero subprocess RAM overhead
#   BATCH_SIZE=16  → 4x less data in flight per step; safe on any machine
# On CUDA these stay at 4 workers / batch 64 — GPU is the bottleneck.
if not USE_CUDA:
    NUM_WORKERS = 0
    BATCH_SIZE  = 16
    print("               Workers  : 0  (single-process, no subprocess RAM overhead)")
    print("               Batch sz : 16 (CPU-safe override; use 64 on GPU)")
else:
    NUM_WORKERS = 4
    print(f"               Workers  : {NUM_WORKERS}")
    print(f"               Batch sz : {BATCH_SIZE}")

# ── Dynamic class globals (populated in Step 1) ───────────────────────────────
CLASS_NAMES  = []
NUM_CLASSES  = 0
CLASS_TO_IDX = {}
IDX_TO_CLASS = {}


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — Auto-scan folder structure and build dataframe
#          Works with ANY folder layout: every subfolder = one class.
#          No hardcoded disease map, no CSV required.
# ─────────────────────────────────────────────────────────────────────────────

def build_image_dataframe() -> pd.DataFrame:
    """
    Scans RAW_IMAGE_DIR and treats every direct subfolder as a class.
    Folder name  →  class label  (sorted alphabetically for determinism).

    Folder structure expected:
        raw_images/
            Pepper,_bell___Bacterial_spot/  *.jpg
            Pepper,_bell___healthy/         *.jpg
            Potato__Early_blight/           *.jpg
            ...

    Returns a DataFrame with columns: image_path, label, label_idx
    and also populates the global CLASS_NAMES / NUM_CLASSES / CLASS_TO_IDX.
    """
    global CLASS_NAMES, NUM_CLASSES, CLASS_TO_IDX, IDX_TO_CLASS

    if not os.path.isdir(RAW_IMAGE_DIR):
        raise FileNotFoundError(
            f"RAW_IMAGE_DIR not found: '{RAW_IMAGE_DIR}'\n"
            f"  Update the RAW_IMAGE_DIR variable at the top of this script."
        )

    # Collect all class folder names (sorted for reproducibility)
    folders = sorted([
        d for d in os.listdir(RAW_IMAGE_DIR)
        if os.path.isdir(os.path.join(RAW_IMAGE_DIR, d))
    ])

    if not folders:
        raise RuntimeError(
            f"No subfolders found in '{RAW_IMAGE_DIR}'.\n"
            f"  Expected: raw_images/<ClassName>/<image.jpg>"
        )

    CLASS_NAMES  = folders
    NUM_CLASSES  = len(CLASS_NAMES)
    CLASS_TO_IDX = {c: i for i, c in enumerate(CLASS_NAMES)}
    IDX_TO_CLASS = {i: c for c, i in CLASS_TO_IDX.items()}

    print(f"\n[Step 1] Scanning '{RAW_IMAGE_DIR}'  —  {NUM_CLASSES} class folders found")
    records = []
    for folder in CLASS_NAMES:
        idx      = CLASS_TO_IDX[folder]
        path     = os.path.join(RAW_IMAGE_DIR, folder)
        imgs     = [f for f in os.listdir(path)
                    if os.path.splitext(f)[1] in VALID_EXTS]
        print(f"  [{idx:2d}] {folder:45s}  {len(imgs):5d} images")
        for img in imgs:
            records.append({
                "image_path": os.path.join(path, img),
                "label":      folder,
                "label_idx":  idx,
            })

    df = (pd.DataFrame(records)
            .sample(frac=1, random_state=SEED)
            .reset_index(drop=True))
    print(f"\n  Total: {len(df):,} images  |  {NUM_CLASSES} classes")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — Dataset & DataLoaders
#
# All robustness fixes from main project's dataloader.py:
#   ✔  Direct PIL open — no BytesIO middleman (memory leak fix)
#   ✔  img.load() inside with-block — forces decode while file is open
#   ✔  try/except in __getitem__ — bad image → black tensor, worker survives
#   ✔  persistent_workers=True — no respawn overhead between phases
#   ✔  pin_memory auto (True on CUDA) — fast DMA CPU→GPU transfer
#   ✔  non_blocking=True on .to(DEVICE) — H2D transfer overlaps compute
#   ✔  prefetch_factor=2 — keeps pipeline full without blowing RAM
#   ✔  Pre-scan before training — catches corrupt files early
# ─────────────────────────────────────────────────────────────────────────────

def _make_black_image(transform) -> torch.Tensor:
    """Black 224×224 fallback tensor for unreadable images."""
    img = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), color=(0, 0, 0))
    return transform(img) if transform else transforms.ToTensor()(img)


class ImageOnlyDataset(Dataset):
    """
    Returns (image_tensor, label) for each row in the DataFrame.
    No environmental features — pure image-only baseline.

    Robustness vs naive version:
      - Direct PIL open: no BytesIO, avoids holding raw bytes + decoded pixels
        in RAM at the same time (was the primary memory-leak source).
      - img.load() inside the 'with' block: forces pixel decode while the file
        handle is still open. Without this, PIL defers decoding until transform
        time — which is after the file closes — and some images throw:
        OSError: image file is truncated (N bytes not processed)
      - try/except: one corrupt file returns a black tensor and logs a warning
        once. The worker never crashes, the epoch never dies.
    """

    def __init__(self, df: pd.DataFrame, transform=None):
        self.image_paths = df["image_path"].values
        self.labels      = df["label_idx"].values.astype("int64")
        self.transform   = transform
        self._bad_paths  = set()   # warn once per bad path

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int):
        img_path = self.image_paths[idx]
        try:
            with Image.open(img_path) as raw:
                img = raw.convert("RGB")
                img.load()          # force decode inside the with-block
        except Exception as e:
            if img_path not in self._bad_paths:
                warnings.warn(
                    f"\n[Dataset] Unreadable image: {img_path}"
                    f"\n  {type(e).__name__}: {e}"
                    f"\n  → replaced with black tensor",
                    stacklevel=2,
                )
                self._bad_paths.add(img_path)
            return (_make_black_image(self.transform),
                    torch.tensor(int(self.labels[idx]), dtype=torch.long))

        if self.transform:
            img = self.transform(img)
        return img, torch.tensor(int(self.labels[idx]), dtype=torch.long)


def _scan_bad_images(df: pd.DataFrame, label: str = "dataset",
                     sample_size: int = 200) -> list:
    """
    Checks up to sample_size random images with img.verify() (header-only,
    fast). Prints corrupt files found. Call once before training starts.
    """
    sample = df.sample(min(sample_size, len(df)), random_state=SEED)
    bad    = []
    for path in sample["image_path"].values:
        try:
            with Image.open(path) as img:
                img.verify()
        except Exception as e:
            bad.append((path, str(e)))

    if bad:
        print(f"\n[DataLoader] ⚠  {len(bad)} unreadable images in {label} "
              f"sample ({sample_size} checked):")
        for p, r in bad[:5]:
            print(f"   {p}  →  {r}")
        if len(bad) > 5:
            print(f"   ... and {len(bad)-5} more")
        print("  Will be replaced with black tensors during training.\n")
    else:
        print(f"[DataLoader] ✅  Image scan OK — {sample_size} samples from "
              f"{label} all readable")
    return [p for p, _ in bad]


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


def get_dataloaders(df: pd.DataFrame):
    """
    Splits df 70/15/15, builds three DataLoaders and a class-weight tensor.

    CUDA-specific settings:
      pin_memory=True   — page-locks CPU tensors so DMA can transfer them
                          to GPU directly without an extra CPU copy.
                          Only safe/useful on CUDA; False on CPU avoids waste.
      num_workers=0 (CPU) / 4 (CUDA)
                        — On CPU, worker subprocesses each hold prefetch
                          buffers in RAM. With 2 workers + prefetch=2 + batch
                          64, that is ~150 MB consumed before model init,
                          causing OOM on low-RAM machines. num_workers=0 uses
                          single-process loading with zero subprocess overhead.
                          On CUDA, GPU is the bottleneck so 4 workers are safe.
      persistent_workers=True
                        — keeps worker processes alive between epochs.
                          Without this PyTorch respawns all workers at every
                          epoch boundary (re-imports module, re-reads df),
                          causing the 30–60s freeze seen at Phase 1 → Phase 2.
      prefetch_factor=2 — each worker pre-fetches 2 batches. More than 2
                          inflates RAM with no throughput benefit at batch=64.
    """
    train_tf, eval_tf = get_transforms()

    train_df, tmp   = train_test_split(df, test_size=1 - TRAIN_RATIO,
                                       stratify=df["label_idx"], random_state=SEED)
    vr              = VAL_RATIO / (VAL_RATIO + TEST_RATIO)
    val_df, test_df = train_test_split(tmp, test_size=1 - vr,
                                       stratify=tmp["label_idx"], random_state=SEED)

    print(f"\n[Step 2] Split → Train: {len(train_df):,}  "
          f"Val: {len(val_df):,}  Test: {len(test_df):,}")

    _scan_bad_images(train_df, label="train")

    # WeightedRandomSampler handles class imbalance in training
    counts  = train_df["label_idx"].value_counts().sort_index()
    cw      = 1.0 / counts.values.astype(float)
    sw      = cw[train_df["label_idx"].values]
    sampler = WeightedRandomSampler(
        torch.tensor(sw, dtype=torch.float64),
        num_samples=len(train_df),
        replacement=True,
    )

    _nw = NUM_WORKERS
    _pw = _nw > 0           # persistent_workers only valid when num_workers > 0
    _pf = 2 if _nw > 0 else None
    _pm = USE_CUDA          # pin_memory only beneficial with CUDA

    loader_kwargs = dict(
        num_workers=_nw,
        pin_memory=_pm,
        persistent_workers=_pw,
        prefetch_factor=_pf,
    )

    train_loader = DataLoader(
        ImageOnlyDataset(train_df, train_tf),
        batch_size=BATCH_SIZE,
        sampler=sampler,
        **loader_kwargs,
    )
    val_loader = DataLoader(
        ImageOnlyDataset(val_df, eval_tf),
        batch_size=BATCH_SIZE,
        shuffle=False,
        **loader_kwargs,
    )
    test_loader = DataLoader(
        ImageOnlyDataset(test_df, eval_tf),
        batch_size=BATCH_SIZE,
        shuffle=False,
        **loader_kwargs,
    )

    # Normalised inverse-frequency class weights for the loss function
    ca   = df["label_idx"].value_counts().sort_index()
    cw2  = 1.0 / ca.values.astype(float)
    cw2  = cw2 / cw2.sum() * NUM_CLASSES
    return train_loader, val_loader, test_loader, torch.tensor(cw2, dtype=torch.float32)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — Model  (EfficientNet-B0 backbone + projection + classifier)
#          No env branch. No fusion. Pure image classification.
# ─────────────────────────────────────────────────────────────────────────────

class ImageOnlyCNN(nn.Module):
    """
    EfficientNet-B0 → Linear projection (512d) → 3-layer classifier head.
    Identical head depth to the main project's fusion model for a fair
    parameter-count comparison.
    """

    def __init__(self, n_classes: int = 9,
                 feat_dim: int = FEAT_DIM,
                 hidden:   int = HIDDEN,
                 dropout: float = DROPOUT):
        super().__init__()

        base            = tvm.efficientnet_b0(
                              weights=tvm.EfficientNet_B0_Weights.IMAGENET1K_V1)
        in_features     = base.classifier[1].in_features  # 1280
        base.classifier = nn.Identity()
        self.backbone   = base

        self.projection = nn.Sequential(
            nn.Linear(in_features, feat_dim),
            nn.BatchNorm1d(feat_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.projection(self.backbone(x)))

    def freeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad = False

    def unfreeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad = True

    def parameter_groups(self, lr_backbone: float = 1e-5,
                         lr_head: float = 1e-4) -> list:
        bp = list(self.backbone.parameters())
        hp = (list(self.projection.parameters())
              + list(self.classifier.parameters()))
        return [{"params": bp, "lr": lr_backbone},
                {"params": hp, "lr": lr_head}]


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 — Training loop  (AMP / mixed-precision on CUDA)
# ─────────────────────────────────────────────────────────────────────────────

def run_epoch(model, loader, criterion, optimizer, phase, scaler=None):
    """
    One training or validation pass.

    AMP (automatic mixed precision):
      - Forward pass runs in FP16 inside autocast → ~2× faster on Ampere GPUs.
      - Loss is scaled up before backward, then unscaled before optimizer step
        to prevent FP16 gradient underflow (handled by GradScaler).
      - On CPU or when USE_AMP=False, autocast is a no-op and scaler is None.
    """
    is_train = phase == "train"
    model.train() if is_train else model.eval()
    loss_sum = correct = total = 0

    ctx = autocast(dtype=torch.float16) if (USE_AMP and is_train) else torch.no_grad() if not is_train else torch.enable_grad()

    with torch.set_grad_enabled(is_train):
        for images, labels in tqdm(loader, desc=f"  {phase}", leave=False):
            # non_blocking=True: CPU→GPU transfer overlaps with GPU compute
            # from the previous batch (only effective with pin_memory=True)
            images = images.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)

            if USE_AMP and is_train:
                with autocast(dtype=torch.float16):
                    logits = model(images)
                    loss   = criterion(logits, labels)
                optimizer.zero_grad(set_to_none=True)   # faster than zero_grad()
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(images)
                loss   = criterion(logits, labels)
                if is_train:
                    optimizer.zero_grad(set_to_none=True)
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
    # GradScaler for AMP — no-op on CPU (USE_AMP=False → scaler never used)
    scaler  = GradScaler() if USE_AMP else None
    history = {"train_loss": [], "val_loss": [],
               "train_acc":  [], "val_acc":  []}

    # ── Phase 1: warm up head only (backbone frozen) ──────────────────────
    print("\n[Phase 1] Backbone frozen — 5 warm-up epochs")
    model.freeze_backbone()
    opt_wu = AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                   lr=LR * 5, weight_decay=WEIGHT_DECAY)

    for ep in range(1, 6):
        tl, ta = run_epoch(model, train_loader, criterion, opt_wu, "train", scaler)
        vl, va = run_epoch(model, val_loader,   criterion, None,   "val")
        print(f"  Ep {ep:02d} | Train loss={tl:.4f} acc={ta:.4f} | "
              f"Val loss={vl:.4f} acc={va:.4f}")

    # ── Phase 2: full fine-tune ────────────────────────────────────────────
    print(f"\n[Phase 2] Full fine-tune — up to {NUM_EPOCHS} epochs  "
          f"(AMP: {'ON' if USE_AMP else 'OFF'})")
    model.unfreeze_backbone()
    optimizer = AdamW(model.parameter_groups(lr_backbone=LR / 10, lr_head=LR),
                      weight_decay=WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS, eta_min=1e-7)
    best_val  = 0.0
    best_w    = None
    patience  = 0

    for ep in range(1, NUM_EPOCHS + 1):
        t0 = time.time()
        tl, ta = run_epoch(model, train_loader, criterion, optimizer, "train", scaler)
        vl, va = run_epoch(model, val_loader,   criterion, None,      "val")
        scheduler.step()
        elapsed = time.time() - t0

        if USE_CUDA:
            vram = torch.cuda.memory_reserved() / 1024**3
            vram_str = f" | VRAM={vram:.1f}GB"
        else:
            vram_str = ""

        history["train_loss"].append(tl)
        history["val_loss"].append(vl)
        history["train_acc"].append(ta)
        history["val_acc"].append(va)

        print(f"  Ep {ep:03d}/{NUM_EPOCHS} | "
              f"TL={tl:.4f} TA={ta:.4f} | "
              f"VL={vl:.4f} VA={va:.4f} | {elapsed:.0f}s{vram_str}")

        if va > best_val:
            best_val = va
            best_w   = copy.deepcopy(model.state_dict())
            patience = 0
            print(f"  ✅ New best val acc: {best_val:.4f}")
        else:
            patience += 1
            if patience >= 7:
                print(f"  Early stopping at epoch {ep}  (patience=7)")
                break

    model.load_state_dict(best_w)
    return model, history


# ─────────────────────────────────────────────────────────────────────────────
# STEP 5 — Evaluate on test set
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(model, test_loader):
    model.eval()
    all_preds, all_labels = [], []
    for images, labels in tqdm(test_loader, desc="  Testing", leave=False):
        images = images.to(DEVICE, non_blocking=True)
        preds  = model(images).argmax(1).cpu().numpy()
        all_preds.append(preds)
        all_labels.append(labels.numpy())
    return np.concatenate(all_preds), np.concatenate(all_labels)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 6 — Save evaluation graphs and report
# ─────────────────────────────────────────────────────────────────────────────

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
    plt.savefig(out, dpi=150); plt.close()
    print(f"  → {out}")


def save_confusion_matrix(y_true, y_pred):
    cm   = confusion_matrix(y_true, y_pred)
    cm_n = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(max(10, NUM_CLASSES + 3),
                                    max(8, NUM_CLASSES + 1)))
    sns.heatmap(cm_n, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
                linewidths=0.5, ax=ax)
    ax.set(xlabel="Predicted", ylabel="True",
           title="Baseline CNN — Normalised Confusion Matrix")
    plt.xticks(rotation=45, ha="right", fontsize=9)
    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "baseline_confusion_matrix.png")
    plt.savefig(out, dpi=150); plt.close()
    print(f"  → {out}")


def save_per_class_accuracy(y_true, y_pred):
    cm        = confusion_matrix(y_true, y_pred)
    per_class = cm.diagonal() / cm.sum(axis=1)
    colors    = ["#2ecc71" if a >= 0.8 else "#e67e22" if a >= 0.6
                 else "#e74c3c" for a in per_class]

    fig, ax = plt.subplots(figsize=(max(12, NUM_CLASSES * 1.3), 5))
    bars = ax.bar(CLASS_NAMES, per_class * 100, color=colors, edgecolor="white")
    for bar, a in zip(bars, per_class):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{a*100:.1f}%", ha="center", va="bottom",
                fontsize=9, fontweight="bold")
    ax.set_ylim(0, 115)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Baseline CNN (Image Only) — Per-Class Accuracy", fontweight="bold")
    ax.axhline(80, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)
    plt.xticks(rotation=40, ha="right", fontsize=9)
    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "baseline_per_class_accuracy.png")
    plt.savefig(out, dpi=150); plt.close()
    print(f"  → {out}")


def save_per_class_precision_recall(y_true, y_pred):
    """
    Grouped bar chart: Precision (blue) vs Recall (orange) per class.
    Dashed lines mark macro averages for each metric.
    Key diagnostic: high precision + low recall = model is under-predicting
    that class. Low precision + high recall = too many false positives.
    """
    per_p = precision_score(y_true, y_pred, average=None, zero_division=0)
    per_r = recall_score(   y_true, y_pred, average=None, zero_division=0)
    mac_p = precision_score(y_true, y_pred, average="macro",  zero_division=0)
    mac_r = recall_score(   y_true, y_pred, average="macro",  zero_division=0)

    x      = np.arange(len(CLASS_NAMES))
    width  = 0.38
    fig, ax = plt.subplots(figsize=(max(14, NUM_CLASSES * 1.5), 6))

    bars_p = ax.bar(x - width / 2, per_p * 100, width,
                    label="Precision", color="#3498db", edgecolor="white", alpha=0.88)
    bars_r = ax.bar(x + width / 2, per_r * 100, width,
                    label="Recall",    color="#e67e22", edgecolor="white", alpha=0.88)

    for bar in bars_p:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.8,
                f"{h:.1f}", ha="center", va="bottom", fontsize=7.5, color="#2c3e50")
    for bar in bars_r:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.8,
                f"{h:.1f}", ha="center", va="bottom", fontsize=7.5, color="#2c3e50")

    ax.axhline(mac_p * 100, color="#2980b9", linestyle="--", linewidth=1.2,
               alpha=0.7, label=f"Macro Precision avg ({mac_p*100:.1f}%)")
    ax.axhline(mac_r * 100, color="#d35400", linestyle="--", linewidth=1.2,
               alpha=0.7, label=f"Macro Recall avg ({mac_r*100:.1f}%)")

    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_NAMES, rotation=40, ha="right", fontsize=9)
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 115)
    ax.set_title("Baseline CNN (Image Only) — Per-Class Precision & Recall",
                 fontweight="bold")
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "baseline_per_class_precision_recall.png")
    plt.savefig(out, dpi=150); plt.close()
    print(f"  → {out}")


def save_report(y_true, y_pred):
    acc        = accuracy_score(y_true, y_pred)
    mac_f1     = f1_score(       y_true, y_pred, average="macro",    zero_division=0)
    wt_f1      = f1_score(       y_true, y_pred, average="weighted", zero_division=0)
    mac_p      = precision_score(y_true, y_pred, average="macro",    zero_division=0)
    wt_p       = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    mac_r      = recall_score(   y_true, y_pred, average="macro",    zero_division=0)
    wt_r       = recall_score(   y_true, y_pred, average="weighted", zero_division=0)
    report     = classification_report(y_true, y_pred,
                                       target_names=CLASS_NAMES, digits=4)
    lines = [
        "=" * 62,
        "  BASELINE CNN (IMAGE ONLY) — RESULTS",
        f"  Dataset  : {RAW_IMAGE_DIR}  ({NUM_CLASSES} classes)",
        "  Model    : EfficientNet-B0 → projection(512) → classifier",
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
        "  Δ-metrics vs main model (fill in after running main model):",
        "    Δ Accuracy  = main_acc  - baseline_acc",
        "    Δ Macro F1  = main_f1   - baseline_f1",
        "    Δ Precision = main_prec - baseline_prec",
        "    Δ Recall    = main_rec  - baseline_rec",
        "=" * 62,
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
    print("\n" + "=" * 62)
    print("  STANDALONE BASELINE CNN — Image Only  (Folder-Based)")
    print(f"  Dataset   : {RAW_IMAGE_DIR}")
    print(f"  Model     : EfficientNet-B0  (ImageNet pretrained)")
    print(f"  Device    : {DEVICE}  |  AMP: {'ON' if USE_AMP else 'OFF'}")
    print(f"  Batch     : {BATCH_SIZE}  |  Workers: {NUM_WORKERS}")
    print("=" * 62)

    # Step 1 — scan folders → build dataframe (sets CLASS_NAMES / NUM_CLASSES)
    df = build_image_dataframe()

    # Step 2 — DataLoaders
    train_loader, val_loader, test_loader, class_weights = get_dataloaders(df)

    # Step 3 — Model
    model     = ImageOnlyCNN(n_classes=NUM_CLASSES).to(DEVICE)
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n[Model] EfficientNet-B0 → proj({FEAT_DIM}) → "
          f"cls({HIDDEN}→{HIDDEN//2}→{NUM_CLASSES})")
    print(f"        Total params: {total:,}  |  Trainable (Phase 1): {trainable:,}")

    # Step 4 — Train
    model, history = train(model, train_loader, val_loader, class_weights)

    ckpt_path = os.path.join(OUTPUT_DIR, "baseline_model.pth")
    torch.save({"state_dict": model.state_dict(),
                "class_names": CLASS_NAMES,
                "num_classes": NUM_CLASSES,
                "val_acc":     max(history["val_acc"])}, ckpt_path)
    print(f"\n  Checkpoint saved → {ckpt_path}")

    # Step 5 — Evaluate
    print("\n[Step 5] Evaluating on test set ...")
    y_pred, y_true = evaluate(model, test_loader)

    # Step 6 — Outputs
    print("\n[Step 6] Saving results ...")
    save_training_curves(history)
    save_confusion_matrix(y_true, y_pred)
    save_per_class_accuracy(y_true, y_pred)
    save_per_class_precision_recall(y_true, y_pred)
    save_report(y_true, y_pred)

    print(f"\n✅ Done. All outputs in: {OUTPUT_DIR}/")
    print("     baseline_training_curves.png")
    print("     baseline_confusion_matrix.png")
    print("     baseline_per_class_accuracy.png")
    print("     baseline_per_class_precision_recall.png")
    print("     baseline_report.txt")
    print("     baseline_model.pth")


if __name__ == "__main__":
    main()