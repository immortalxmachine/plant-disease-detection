# config.py
# Central configuration for the Plant Disease Detection System

import os

# ─────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # project root (parent of src/)
DATA_DIR        = os.path.join(BASE_DIR, "data")
RAW_IMAGE_DIR   = os.path.join(DATA_DIR, "raw_images")       # PlantifyDr class folders go here
PROCESSED_DIR   = os.path.join(DATA_DIR, "processed")
CSV_PATH        = os.path.join(DATA_DIR, "dataset.csv")
MODEL_DIR       = os.path.join(BASE_DIR, "models")
RESULTS_DIR     = os.path.join(BASE_DIR, "results")

os.makedirs(RAW_IMAGE_DIR, exist_ok=True)
os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# ─────────────────────────────────────────────
# DISEASE CLASSES  (PlantifyDr folder names → our label)
# ─────────────────────────────────────────────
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

# ─────────────────────────────────────────────
# RESEARCH-BASED ENVIRONMENTAL RANGES
#
# CITATIONS
# ─────────────────────────────────────────────
# [1] Tomato & Potato Early Blight (Alternaria solani)
#     Attri, K. et al. (2024). "Influence of Temperature and Relative Humidity
#     on Spore Germination and Early Blight Disease Development of Tomato
#     Caused by Alternaria solani." International Journal of Economic Plants,
#     11(3), 290-295. https://doi.org/10.23910/2/2024.5501a
#     Finding: Maximum spore germination at 30 C; RH must reach >= 90%
#     for conidial germination. Optimal range confirmed 28-30 C.
#
# [2] Tomato & Potato Late Blight (Phytophthora infestans)
#     Singh, R. et al. (2025). "Impact of late blight (Phytophthora infestans)
#     on tomato yield and its environmental correlation."
#     Indian Phytopathology, 78, 365-371.
#     https://doi.org/10.1007/s42360-025-00861-2
#     Finding: RH correlation r=0.703 with disease severity; infection
#     favoured at RH > 90% and avg temp 15-26 C (cool-wet conditions).
#     Also confirmed: UC IPM Guidelines & Univ. of Wisconsin Extension
#
# [3] Tomato Leaf Mold (Passalora fulva, syn. Fulvia fulva)
#     AHDB Horticulture Best Practice Guide - "Tomato Leaf Mould"
#     https://horticulture.ahdb.org.uk/
#     Finding: Epidemics occur at 22-24 C combined with RH > 85%.
#     Also: Pacific Northwest Pest Management Handbooks (Oregon State Univ.)
#     -> RH 90-100%, temp 18-27 C
#
# [4] Pepper Bacterial Spot (Xanthomonas campestris pv. vesicatoria)
#     Kim, H.J. et al. (2014). "Development of a Model to Predict the
#     Primary Infection Date of Bacterial Spot on Hot Pepper."
#     PLOS ONE. PMC4174847.
#     Finding: Active growth 18-34 C; optimal range 26-30 C.
#     Also: Bhatt, N. et al. (2007). Journal of Bacteriology. PMC1951904.
#     -> "Optimal conditions: temperatures 24-30 C and high relative humidity"
#
# NOTE ON std VALUES:
#   std = range_width / 4  so that 95% of Gaussian samples fall within
#   the documented biological range (standard ML synthetic data practice).
# ─────────────────────────────────────────────

ENV_PARAMS = {

    # ── Tomato ────────────────────────────────────────────────────────────────

    "tomato_early_blight": {
        # Source [1]: optimal 28-30 C, RH >= 90%
        # temp: mean=29 C (midpoint 28-30), std=1.5
        # hum:  mean=90%,                   std=5.0
        "temp":     (29.0, 1.5),
        "humidity": (90.0, 5.0),
    },

    "tomato_late_blight": {
        # Source [2]: cool 15-26 C, RH 90-100%
        # Cooler end (15-21 C) most favourable -> mean=18 C, std=2.0
        # hum: mean=95%, std=3.0
        "temp":     (18.0, 2.0),
        "humidity": (95.0, 3.0),
    },

    "tomato_leaf_mold": {
        # Source [3]: epidemic at 22-24 C, RH > 85%
        # temp: mean=23 C, std=1.5
        # hum:  mean=92%, std=4.0
        "temp":     (23.0, 1.5),
        "humidity": (92.0, 4.0),
    },

    "tomato_healthy": {
        # Moderate conditions — outside all documented disease optima
        "temp":     (24.0, 3.0),
        "humidity": (55.0, 10.0),
    },

    # ── Bell Pepper ───────────────────────────────────────────────────────────

    "pepper_bacterial_spot": {
        # Source [4]: optimal 24-30 C, high relative humidity
        # temp: mean=27 C, std=1.5
        # hum:  mean=82%, std=6.0
        "temp":     (27.0, 1.5),
        "humidity": (82.0, 6.0),
    },

    "pepper_healthy": {
        "temp":     (24.0, 3.0),
        "humidity": (55.0, 10.0),
    },

    # ── Potato ────────────────────────────────────────────────────────────────

    "potato_early_blight": {
        # Source [1]: same pathogen (A. solani) as tomato early blight
        # UMN Extension confirms: optimal 28-30 C, RH >= 80%
        # temp: mean=29 C, std=2.0
        # hum:  mean=85%, std=6.0
        "temp":     (29.0, 2.0),
        "humidity": (85.0, 6.0),
    },

    "potato_late_blight": {
        # Source [2]: same pathogen (P. infestans) as tomato late blight
        # Univ. of Florida EDIS PP301: cool 10-21 C, RH > 80%
        # temp: mean=15 C, std=2.5
        # hum:  mean=90%, std=5.0
        "temp":     (15.0, 2.5),
        "humidity": (90.0, 5.0),
    },

    "potato_healthy": {
        "temp":     (22.0, 3.0),
        "humidity": (55.0, 10.0),
    },
}

# ─────────────────────────────────────────────
# ENVIRONMENTAL FEATURE NORMALIZATION CONSTANTS
# Global mean/std across all disease distributions.
# Used for z-score normalisation at BOTH training and inference (must match).
# ─────────────────────────────────────────────
TEMP_MEAN     = 23.0
TEMP_STD      = 5.5
HUMIDITY_MEAN = 78.0
HUMIDITY_STD  = 16.0

# ─────────────────────────────────────────────
# MODEL HYPERPARAMETERS
# ─────────────────────────────────────────────
IMAGE_SIZE    = 224          # pixels (H x W)
BATCH_SIZE    = 32
NUM_EPOCHS    = 30
LEARNING_RATE = 1e-4
WEIGHT_DECAY  = 1e-4
DROPOUT       = 0.4

# CNN backbone: "efficientnet_b0" | "resnet50"
CNN_BACKBONE  = "efficientnet_b0"
CNN_FEAT_DIM  = 512          # output feature dim after projection

# MLP branch
ENV_FEAT_DIM  = 32           # embedding size for env branch

# Fusion head
FUSION_HIDDEN = 256

# Train / val / test split
TRAIN_RATIO   = 0.70
VAL_RATIO     = 0.15
TEST_RATIO    = 0.15

# ─────────────────────────────────────────────
# REPRODUCIBILITY
# ─────────────────────────────────────────────
SEED = 42