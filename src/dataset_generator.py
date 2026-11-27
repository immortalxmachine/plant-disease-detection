# dataset_generator.py
"""
Scans PlantifyDr images from RAW_IMAGE_DIR,
assigns research-based synthetic environmental features,
and writes data/dataset.csv.

Usage:
    python dataset_generator.py

Expected folder layout inside RAW_IMAGE_DIR:
    data/raw_images/
        Tomato___Early_blight/
            *.jpg / *.png
        Tomato___Late_blight/
            ...
        ...  (any PlantifyDr class folder)
"""

import os
import random
import numpy as np
import pandas as pd
from tqdm import tqdm

from config import (
    RAW_IMAGE_DIR, CSV_PATH,
    DISEASE_MAP, CLASS_TO_IDX, ENV_PARAMS,
    TEMP_MEAN, TEMP_STD, HUMIDITY_MEAN, HUMIDITY_STD,
    SEED,
)

# ── reproducibility ──────────────────────────────────────────────────────────
random.seed(SEED)
np.random.seed(SEED)

VALID_EXTS = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def _sample_env(label: str) -> tuple[float, float]:
    """
    Sample temperature & humidity from Gaussian distributions
    centred on research-based values for *label*.
    Values are clipped to physically plausible ranges:
      temperature : 0 – 45 °C
      humidity    : 20 – 100 %
    """
    p = ENV_PARAMS[label]
    temp     = _clamp(np.random.normal(*p["temp"]),     0,  45)
    humidity = _clamp(np.random.normal(*p["humidity"]), 20, 100)
    return round(temp, 2), round(humidity, 2)


def build_dataset() -> pd.DataFrame:
    records = []

    if not os.path.isdir(RAW_IMAGE_DIR):
        raise FileNotFoundError(
            f"RAW_IMAGE_DIR not found: {RAW_IMAGE_DIR}\n"
            "Please place PlantifyDr class folders inside data/raw_images/"
        )

    found_classes = [
        d for d in os.listdir(RAW_IMAGE_DIR)
        if os.path.isdir(os.path.join(RAW_IMAGE_DIR, d))
    ]

    if not found_classes:
        raise RuntimeError(
            "No class folders found inside data/raw_images/.\n"
            "Download PlantifyDr from Kaggle and extract it there.\n"
            "See README.md for instructions."
        )

    print(f"\n[Dataset Generator] Found {len(found_classes)} folders in raw_images/")
    mapped = 0

    for folder_name in sorted(found_classes):
        if folder_name not in DISEASE_MAP:
            print(f"  ⚠  Skipping unmapped folder: {folder_name}")
            continue

        label     = DISEASE_MAP[folder_name]
        label_idx = CLASS_TO_IDX[label]
        folder_path = os.path.join(RAW_IMAGE_DIR, folder_name)

        images = [
            f for f in os.listdir(folder_path)
            if os.path.splitext(f)[1] in VALID_EXTS
        ]

        print(f"  ✔  {folder_name:45s} → {label:30s}  ({len(images)} images)")

        for img_file in tqdm(images, desc=f"    {label}", leave=False):
            img_path        = os.path.join(folder_path, img_file)
            temp, humidity  = _sample_env(label)
            records.append({
                "image_path": img_path,
                "label":      label,
                "label_idx":  label_idx,
                "temperature": temp,
                "humidity":    humidity,
            })
        mapped += 1

    if not records:
        raise RuntimeError("No records built — check DISEASE_MAP keys match your folder names.")

    df = pd.DataFrame(records).sample(frac=1, random_state=SEED).reset_index(drop=True)
    df.to_csv(CSV_PATH, index=False)

    print(f"\n[Dataset Generator] ✅  Saved {len(df)} records → {CSV_PATH}")
    print("\nClass distribution:")
    print(df["label"].value_counts().to_string())
    return df


if __name__ == "__main__":
    build_dataset()
