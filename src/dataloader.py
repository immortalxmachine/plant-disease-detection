# dataloader.py
"""
PyTorch Dataset + DataLoader factory for the multimodal plant disease system.

FIXES APPLIED (PlantifyDr dataset compatibility):
  ✔  Memory leak — removed unnecessary io.BytesIO middleman
  ✔  Corrupt / truncated image handling — skips bad files gracefully
  ✔  Phase 2 memory blowup — num_workers reduced, persistent_workers added
  ✔  File handle leak — direct PIL open, no manual bytes reading
  ✔  Worker crash safety — __getitem__ catches all image errors with fallback
  ✔  Prefetch bottleneck — prefetch_factor tuned per num_workers

Each sample returns:
    image   : FloatTensor [3, 224, 224]
    env     : FloatTensor [2]   (normalised temperature, humidity)
    label   : LongTensor  []
"""

import os
import warnings
import numpy as np
import pandas as pd
from PIL import Image, ImageFile

import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from sklearn.model_selection import train_test_split

from config import (
    CSV_PATH, IMAGE_SIZE, BATCH_SIZE,
    TEMP_MEAN, TEMP_STD, HUMIDITY_MEAN, HUMIDITY_STD,
    TRAIN_RATIO, VAL_RATIO, TEST_RATIO, SEED,
    NUM_CLASSES,
)

# ── Allow PIL to load truncated/partial images instead of crashing ─────────────
# PlantifyDr has some images downloaded with partial bytes — this tolerates them
ImageFile.LOAD_TRUNCATED_IMAGES = True

# Suppress DecompressionBomb warnings for large images in the dataset
Image.MAX_IMAGE_PIXELS = None


# ── Augmentation pipelines ──────────────────────────────────────────────────────

def _train_transforms() -> transforms.Compose:
    return transforms.Compose([
        transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ColorJitter(brightness=0.3, contrast=0.3,
                               saturation=0.3, hue=0.1),
        transforms.RandomRotation(30),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std= [0.229, 0.224, 0.225]),
    ])


def _eval_transforms() -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize(int(IMAGE_SIZE * 1.1)),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std= [0.229, 0.224, 0.225]),
    ])


def _make_black_image(transform) -> torch.Tensor:
    """
    Returns a black 224x224 tensor when an image is unreadable.
    Safe fallback so one bad image never crashes the whole epoch.
    """
    img = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), color=(0, 0, 0))
    if transform:
        return transform(img)
    return transforms.ToTensor()(img)


# ── Dataset ───────────────────────────────────────────────────────────────────────

class PlantDiseaseDataset(Dataset):
    """
    Reads rows from a DataFrame and returns (image, env_features, label).

    Key fixes vs original:
      - Removed io.BytesIO middleman: PIL opens files directly
        (faster, avoids holding full file bytes + decoded pixels in RAM at once)
      - img.load() called inside the 'with' block to force-decode pixels
        while the file handle is still open (avoids deferred-decode issues
        with some PlantifyDr JPEG/PNG files that have unusual headers)
      - try/except in __getitem__: one bad image returns a black tensor
        instead of crashing the worker process and killing the epoch
    """

    def __init__(self, df: pd.DataFrame, transform=None):
        self.image_paths  = df["image_path"].values
        self.temperatures = df["temperature"].values.astype(np.float32)
        self.humidities   = df["humidity"].values.astype(np.float32)
        self.labels       = df["label_idx"].values.astype(np.int64)
        self.transform    = transform
        self._bad_paths   = set()   # warn once per bad path, no spam

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int):

        # ── image ──────────────────────────────────────────────────────────────
        img_path = self.image_paths[idx]
        try:
            # FIX: open directly — no BytesIO, no manual file.read()
            # This avoids holding the raw bytes AND the decoded pixels in RAM
            # simultaneously, which was the primary memory leak source.
            with Image.open(img_path) as raw:
                img = raw.convert("RGB")
                # FIX: force-decode pixel data INSIDE the with-block.
                # Without this PIL defers decoding until transform time,
                # which happens after the file is closed — some PlantifyDr
                # images fail at that point with OSError: image file truncated.
                img.load()

        except Exception as e:
            if img_path not in self._bad_paths:
                warnings.warn(
                    f"\n[DataLoader] Skipping unreadable image: {img_path}"
                    f"\n  Reason: {type(e).__name__}: {e}"
                    f"\n  Replaced with black tensor for this sample.",
                    stacklevel=2,
                )
                self._bad_paths.add(img_path)
            img   = _make_black_image(self.transform)
            env   = torch.tensor([0.0, 0.0], dtype=torch.float32)
            label = torch.tensor(int(self.labels[idx]), dtype=torch.long)
            return img, env, label

        if self.transform:
            img = self.transform(img)

        # ── environmental features (z-score normalised) ────────────────────────
        temp_norm     = (float(self.temperatures[idx]) - TEMP_MEAN)     / TEMP_STD
        humidity_norm = (float(self.humidities[idx])   - HUMIDITY_MEAN) / HUMIDITY_STD
        env   = torch.tensor([temp_norm, humidity_norm], dtype=torch.float32)
        label = torch.tensor(int(self.labels[idx]), dtype=torch.long)

        return img, env, label


# ── Split & loader factory ────────────────────────────────────────────────────────

def get_dataloaders(csv_path:   str  = CSV_PATH,
                    batch_size:  int  = BATCH_SIZE,
                    num_workers: int  = 2,
                    use_weighted_sampler: bool = True):
    """
    Returns (train_loader, val_loader, test_loader, class_weights_tensor).

    num_workers: default changed 4 → 2
      With 4 workers, each worker buffers prefetch_factor x batch_size images
      in its own process memory. On Colab (15 GB shared RAM):
        4 workers x 2 prefetch x 64 batch x ~0.6 MB/image ≈ 300 MB prefetch
      That is fine in Phase 1 (backbone frozen, small activations).
      In Phase 2 the full EfficientNet backbone unfreezes, roughly doubling
      GPU activation memory AND CPU↔GPU transfer buffers — this is what
      pushes Colab over the edge mid-epoch-1 of Phase 2.
      Reducing to 2 workers halves the prefetch footprint with no throughput
      loss because the GPU is never starved at batch_size=64.

    persistent_workers=True:
      Keeps worker processes alive between epochs.
      Without this, PyTorch respawns all workers at every epoch boundary —
      each respawn re-imports the dataset, re-reads CSV, re-builds transforms.
      This was causing the 30–60 second freeze observed at the
      Phase 1 → Phase 2 transition (5 warm-up epochs end, workers respawn,
      full backbone unfreezes, all at the same time).
    """
    df = pd.read_csv(csv_path)

    # Stratified 70 / 15 / 15 split
    train_df, tmp_df = train_test_split(
        df,
        test_size=1 - TRAIN_RATIO,
        stratify=df["label_idx"],
        random_state=SEED,
    )
    val_size_rel = VAL_RATIO / (VAL_RATIO + TEST_RATIO)
    val_df, test_df = train_test_split(
        tmp_df,
        test_size=1 - val_size_rel,
        stratify=tmp_df["label_idx"],
        random_state=SEED,
    )

    print(f"[DataLoader] Train: {len(train_df)}  |  Val: {len(val_df)}  |  Test: {len(test_df)}")

    # Scan a random sample for corrupt images before training starts
    _scan_bad_images(train_df, label="train")

    # Datasets
    train_ds = PlantDiseaseDataset(train_df, transform=_train_transforms())
    val_ds   = PlantDiseaseDataset(val_df,   transform=_eval_transforms())
    test_ds  = PlantDiseaseDataset(test_df,  transform=_eval_transforms())

    # Weighted sampler for class imbalance
    sampler = None
    if use_weighted_sampler:
        counts         = train_df["label_idx"].value_counts().sort_index()
        class_weights  = 1.0 / counts.values.astype(float)
        sample_weights = class_weights[train_df["label_idx"].values]
        sampler = WeightedRandomSampler(
            weights=torch.tensor(sample_weights, dtype=torch.float64),
            num_samples=len(train_df),
            replacement=True,
        )

    _pw = num_workers > 0   # persistent_workers requires num_workers > 0
    _pf = 2 if num_workers > 0 else None

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=(sampler is None),
        num_workers=num_workers,
        pin_memory=False,
        persistent_workers=_pw,
        prefetch_factor=_pf,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
        persistent_workers=_pw,
        prefetch_factor=_pf,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
        persistent_workers=_pw,
        prefetch_factor=_pf,
    )

    # Class weights tensor for the loss function
    counts_all           = df["label_idx"].value_counts().sort_index()
    cw                   = 1.0 / counts_all.values.astype(float)
    cw                   = cw / cw.sum() * NUM_CLASSES
    class_weights_tensor = torch.tensor(cw, dtype=torch.float32)

    return train_loader, val_loader, test_loader, class_weights_tensor


# ── Pre-scan utility ──────────────────────────────────────────────────────────────

def _scan_bad_images(df: pd.DataFrame, label: str = "dataset",
                     sample_size: int = 200) -> list:
    """
    Quickly samples up to `sample_size` images and tries to open each.
    Prints a warning listing any corrupt/missing files found.

    Uses img.verify() which only checks the file header — fast, no full decode.
    Call once before training starts to catch bad downloads early.
    Does NOT scan the full dataset (too slow for 10k+ images).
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
        print(f"\n[DataLoader] WARNING: Found {len(bad)} unreadable images "
              f"in {label} sample (out of {sample_size} checked):")
        for path, reason in bad[:5]:
            print(f"   {path}  →  {reason}")
        if len(bad) > 5:
            print(f"   ... and {len(bad)-5} more")
        print("  These will be silently replaced with black tensors "
              "during training.\n")
    else:
        print(f"[DataLoader] ✅  Image scan OK — "
              f"{sample_size} random samples from {label} all readable")

    return [p for p, _ in bad]