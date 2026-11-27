"""Generate two report figures the project doesn't currently have:
   1) sample_leaves_grid.png – one representative leaf per class, 3x3 grid
   2) env_distributions.png  – temperature & humidity distributions per class
                               (from config.ENV_PARAMS)
"""
# -- run from anywhere: project root is the cwd, src/ is importable --
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path.insert(0, _os.path.join(_ROOT, "src"))
_os.chdir(_ROOT)

import os, glob, random, math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

random.seed(42)
np.random.seed(42)

OUT_DIR  = "results/generated"
RAW_DIR  = "data/raw_images"
os.makedirs(OUT_DIR, exist_ok=True)

# Map plant-village folder → human label
LABELS = {
    "Pepper,_bell___Bacterial_spot": "pepper_bacterial_spot",
    "Pepper,_bell___healthy":        "pepper_healthy",
    "Potato___Early_blight":         "potato_early_blight",
    "Potato___healthy":              "potato_healthy",
    "Potato___Late_blight":          "potato_late_blight",
    "Tomato___Early_blight":         "tomato_early_blight",
    "Tomato___healthy":              "tomato_healthy",
    "Tomato___Late_blight":          "tomato_late_blight",
    "Tomato___Leaf_Mold":            "tomato_leaf_mold",
}
ORDERED = sorted(LABELS.values())  # alphabetical order so it matches CLASS_NAMES

# ---------- 1. Sample leaves grid ----------
fig, axes = plt.subplots(3, 3, figsize=(11, 11))
fig.suptitle("Representative Leaf Image per Class — 9-Class PlantifyDr Subset",
             fontsize=14, fontweight="bold")
inv = {v: k for k, v in LABELS.items()}

for ax, label in zip(axes.flatten(), ORDERED):
    folder = os.path.join(RAW_DIR, inv[label])
    candidates = sorted(glob.glob(os.path.join(folder, "*.[Jj][Pp]*[Gg]")))
    if not candidates:
        candidates = sorted(glob.glob(os.path.join(folder, "*.png")))
    if not candidates:
        ax.set_visible(False); continue
    img = Image.open(random.choice(candidates[:50])).convert("RGB")
    img.thumbnail((400, 400))
    ax.imshow(img)
    pretty = label.replace("_", " ").title().replace("Bell", "(bell)")
    ax.set_title(pretty, fontsize=11)
    ax.axis("off")

plt.tight_layout(rect=[0, 0, 1, 0.97])
out_grid = os.path.join(OUT_DIR, "sample_leaves_grid.png")
plt.savefig(out_grid, dpi=150, bbox_inches="tight")
plt.close()
print(f"Wrote {out_grid}")

# ---------- 2. Environmental distributions ----------
ENV_PARAMS = {
    "tomato_early_blight":   {"temp": (29.0, 1.5), "humidity": (90.0, 5.0)},
    "tomato_late_blight":    {"temp": (18.0, 2.0), "humidity": (95.0, 3.0)},
    "tomato_leaf_mold":      {"temp": (23.0, 1.5), "humidity": (92.0, 4.0)},
    "tomato_healthy":        {"temp": (24.0, 3.0), "humidity": (55.0, 10.0)},
    "pepper_bacterial_spot": {"temp": (27.0, 1.5), "humidity": (82.0, 6.0)},
    "pepper_healthy":        {"temp": (24.0, 3.0), "humidity": (55.0, 10.0)},
    "potato_early_blight":   {"temp": (29.0, 2.0), "humidity": (85.0, 6.0)},
    "potato_late_blight":    {"temp": (15.0, 2.5), "humidity": (90.0, 5.0)},
    "potato_healthy":        {"temp": (22.0, 3.0), "humidity": (55.0, 10.0)},
}

# Pull samples to plot
N = 600
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
colors = plt.cm.tab10.colors

for i, label in enumerate(ORDERED):
    p = ENV_PARAMS[label]
    t = np.random.normal(p["temp"][0],     p["temp"][1],     N)
    h = np.random.normal(p["humidity"][0], p["humidity"][1], N)
    t = np.clip(t,  0, 45)
    h = np.clip(h, 20, 100)
    pretty = label.replace("_", " ").title()
    ax1.hist(t, bins=22, alpha=0.55, color=colors[i % 10], label=pretty, density=True)
    ax2.hist(h, bins=22, alpha=0.55, color=colors[i % 10], label=pretty, density=True)

ax1.set_title("Temperature distribution per disease class (synthetic)", fontsize=12)
ax1.set_xlabel("Temperature (°C)"); ax1.set_ylabel("Density")
ax1.grid(alpha=0.3)

ax2.set_title("Humidity distribution per disease class (synthetic)", fontsize=12)
ax2.set_xlabel("Relative Humidity (%)"); ax2.set_ylabel("Density")
ax2.grid(alpha=0.3)
ax2.legend(loc="upper left", fontsize=8, ncol=1, frameon=True, bbox_to_anchor=(1.02, 1.0))

plt.suptitle("Research-grounded Environmental Parameter Distributions per Class",
             fontsize=14, fontweight="bold")
plt.tight_layout(rect=[0, 0, 0.86, 0.95])
out_env = os.path.join(OUT_DIR, "env_distributions.png")
plt.savefig(out_env, dpi=150, bbox_inches="tight")
plt.close()
print(f"Wrote {out_env}")

# ---------- 3. Inference demo: run trained model on one sample ----------
# This generates a sample inference figure showing leaf + top-3 prediction
try:
    import torch, sys
    sys.path.insert(0, "src")
    from model import PlantDiseaseModel
    from config import (IDX_TO_CLASS, IMAGE_SIZE,
                        TEMP_MEAN, TEMP_STD, HUMIDITY_MEAN, HUMIDITY_STD,
                        MODEL_DIR)
    from torchvision import transforms
    import torch.nn.functional as F

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = os.path.join(MODEL_DIR, "best_model.pth")
    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
        model = PlantDiseaseModel()
        model.load_state_dict(ckpt["state_dict"])
        model.to(DEVICE).eval()

        T = transforms.Compose([
            transforms.Resize(int(IMAGE_SIZE * 1.1)),
            transforms.CenterCrop(IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std =[0.229, 0.224, 0.225]),
        ])

        # Pick 4 sample leaves across classes
        demo_classes = ["tomato_late_blight", "potato_early_blight",
                        "pepper_bacterial_spot", "tomato_leaf_mold"]
        demo_envs = {
            "tomato_late_blight":    (18.0, 95.0),
            "potato_early_blight":   (29.0, 85.0),
            "pepper_bacterial_spot": (27.0, 82.0),
            "tomato_leaf_mold":      (23.0, 92.0),
        }
        fig, axes = plt.subplots(1, 4, figsize=(16, 5.0))
        for ax, lbl in zip(axes, demo_classes):
            folder = os.path.join(RAW_DIR, inv[lbl])
            paths = sorted(glob.glob(os.path.join(folder, "*.[Jj][Pp]*[Gg]")))
            img_path = random.choice(paths[:30])
            img = Image.open(img_path).convert("RGB")
            x = T(img).unsqueeze(0).to(DEVICE)
            t_c, h_c = demo_envs[lbl]
            env = torch.tensor([[(t_c-TEMP_MEAN)/TEMP_STD,
                                 (h_c-HUMIDITY_MEAN)/HUMIDITY_STD]],
                                dtype=torch.float32).to(DEVICE)
            with torch.no_grad():
                logits = model(x, env)
                probs = F.softmax(logits, dim=1).squeeze(0)
                top3 = probs.topk(3)
            pred_lbl = IDX_TO_CLASS[top3.indices[0].item()]
            conf = top3.values[0].item()
            ax.imshow(img.resize((300, 300)))
            tag = "✓" if pred_lbl == lbl else "✗"
            color = "green" if pred_lbl == lbl else "red"
            title = (f"True: {lbl.replace('_', ' ')}\n"
                     f"Pred: {pred_lbl.replace('_', ' ')} ({conf*100:.1f}%) {tag}\n"
                     f"Env: T={t_c}°C, RH={h_c}%")
            ax.set_title(title, fontsize=10, color=color)
            ax.axis("off")
        plt.suptitle("Sample inference output of the deployed multimodal model",
                     fontsize=14, fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.93])
        out_demo = os.path.join(OUT_DIR, "inference_demo.png")
        plt.savefig(out_demo, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Wrote {out_demo}")
    else:
        print(f"No checkpoint at {ckpt_path}; skipping inference demo figure.")
except Exception as e:
    print(f"Inference demo skipped: {e}")
