# 🌿 Multimodal Plant Disease Detection System

**A project by Adhithyaa Paramasivam**

A CNN + MLP fusion model that classifies plant diseases using **leaf images** AND **environmental data** (temperature, humidity).

Leaf imagery is taken from the **PlantifyDr** dataset (`lavaman151/plantifydr-dataset` on Kaggle).

> 🖱️ **Want to see it run?** Double-click `START_DEMO.bat` for an interactive
> web demo of the trained model - live inference, environment sliders, and a
> walkthrough of the whole project. See `webapp/README_WEBAPP.md`.

---

## 📁 Project Structure

```
plant-disease-detection/
├── src/                       # Core pipeline (run as: python src/<file>.py)
│   ├── config.py              # Hyperparameters, paths, disease-environment mappings
│   ├── dataset_generator.py   # Builds data/dataset.csv with synthetic env features
│   ├── dataloader.py          # PyTorch Dataset + DataLoader factory
│   ├── model.py               # PlantDiseaseModel (CNN + MLP + fusion)
│   ├── train.py               # Two-phase training pipeline
│   ├── evaluate.py            # Metrics, confusion matrix, training curves
│   └── predict.py             # Single-image inference (CLI + Python API)
│
├── scripts/                   # Baseline model + offline inference / figure helpers
│   ├── baseline_cnn_standalone.py      # Image-only EfficientNet baseline
│   ├── run_full_inference.py           # Test-set inference cache for the report
│   ├── run_baseline_inference.py
│   ├── generate_baseline_report.py
│   └── generate_missing_images.py
│
├── webapp/                    # Interactive demo (stdlib HTTP server + static UI)
├── deploy/                    # Builds the Hugging Face Spaces / Render bundle
│
├── results/                   # Committed evaluation outputs
│   ├── *.png, training_log.csv  # Fusion model figures and training log
│   ├── generated/             # Architecture / UML diagrams
│   ├── baseline/              # Image-only baseline results
│   └── report_assets/         # Figures + JSON stats used by the report and webapp
│
├── docs/
│   ├── Multimodal_Plant_Disease_Detection_Technical_Report.pdf
│   ├── Plant_Disease_Detection_Final_Presentation.pptx
│   ├── report/                # Source that builds the technical report PDF
│   ├── presentation/          # Source that builds the final presentation
│   └── conference/            # NGNDAI-2026 conference deck, figures and builders
│
├── data/                      # (not committed) PlantifyDr images + dataset.csv
├── models/                    # (not committed) best_model.pth checkpoint
├── requirements.txt
└── START_DEMO.bat             # One-click local demo (Windows)
```

Every script works out paths from its own location, so run it from the project root or anywhere else.

---

## 🚀 Quick Start

### Step 1 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 2 — Download the PlantifyDr dataset
The dataset is available on Kaggle:
```
https://www.kaggle.com/datasets/lavaman151/plantifydr-dataset
```

Extract it so the class folders sit inside `data/raw_images/`:
```
data/raw_images/
    Tomato___Early_blight/
    Tomato___Late_blight/
    Tomato___Leaf_Mold/
    Pepper,_bell___Bacterial_spot/
    Pepper,_bell___healthy/
    Potato___Early_blight/
    Potato___Late_blight/
    Tomato___healthy/
    Potato___healthy/
```

> 💡 You only need the 9 folders listed above. Others will be skipped.

### Step 3 — Generate the dataset CSV
```bash
python src/dataset_generator.py
```
This assigns research-based synthetic temperature & humidity values to each image and writes `data/dataset.csv`.

### Step 4 — Train the model
```bash
python src/train.py
```
Training runs in two phases:
1. **Phase 1** (5 epochs) — backbone frozen, head only
2. **Phase 2** (up to 30 epochs) — full fine-tune with early stopping

Best checkpoint saved to `models/best_model.pth`.

### Step 5 — Evaluate
```bash
python src/evaluate.py
```
Outputs:
- Classification report (precision / recall / F1)
- `results/confusion_matrix.png`
- `results/training_curves.png`
- `results/per_class_accuracy.png`

### Step 6 — Predict on a new image
```bash
python src/predict.py --image "data\raw_images\Tomato___Leaf_Mold\TomatoLeafMold(1).JPG" --temperature 25.0 --humidity 80.0
```

---

## 🏗️ Model Architecture

```
Input: [Leaf Image]        Input: [temp, humidity]
        ↓                           ↓
  EfficientNet-B0              FC(2 → 64 → 32)
  → Linear(512)                    ↓
        ↓                   Env Embedding [32]
  Image Features [512]
        ↓
        └──────── concat ─────────┘
                      ↓
               Fused [544]
                      ↓
             FC(544 → 256 → 128 → NUM_CLASSES)
                      ↓
              Disease Logits
```

---

## 🌡️ Environmental Feature Design

Environmental ranges are derived from plant pathology literature:

| Disease             | Temp (°C)  | Humidity (%)  | Condition        |
|---------------------|-----------|---------------|------------------|
| Tomato Late Blight  | 10–20      | 85–100        | Cool + very wet  |
| Tomato Early Blight | 24–30      | 50–80         | Warm + moderate  |
| Tomato Leaf Mold    | 18–26      | 80–95         | Mild + humid     |
| Pepper Bacterial Spot | 25–30   | 75–90         | Warm + humid     |
| Potato Late Blight  | 10–18      | 88–100        | Cool + very wet  |
| Potato Early Blight | 24–30      | 50–75         | Warm             |

Synthetic values are sampled using `np.random.normal(mean, std)` clipped to physical limits.

---

## ⚙️ Key Configuration (`config.py`)

| Parameter        | Default            | Description                          |
|------------------|--------------------|--------------------------------------|
| `CNN_BACKBONE`   | `efficientnet_b0`  | Also supports `resnet50`             |
| `BATCH_SIZE`     | 32                 |                                      |
| `NUM_EPOCHS`     | 30                 | Phase 2 epochs                       |
| `LEARNING_RATE`  | 1e-4               | Head LR (backbone uses LR/10)        |
| `IMAGE_SIZE`     | 224                |                                      |
| `CNN_FEAT_DIM`   | 512                | Image feature vector size            |
| `ENV_FEAT_DIM`   | 32                 | Environmental embedding size         |

---

## 📄 Paper Citation Paragraph

> "This work proposes a multimodal plant disease detection system integrating visual and environmental data. Leaf images are processed using EfficientNet-B0, while environmental parameters (temperature and humidity) are modelled using statistically generated values based on documented disease-specific conditions. Feature-level fusion of the two modalities enables classification that incorporates both phenotypic and ecological factors influencing disease development."

---

## ⚠️ Limitations

- Environmental data is **synthetic**, not field-recorded
- Assumes research-documented disease–environment relationships hold
- May not generalise perfectly to real-world farm conditions

## 🚀 Possible Enhancements

- Add soil moisture, rainfall, time-series weather
- Attention-based fusion (cross-modal attention)
- Vision Transformer (ViT) backbone
- Grad-CAM visualisation for explainability
