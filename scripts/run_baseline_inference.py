"""
Run the image-only baseline checkpoint over the SAME test split the
multimodal model was evaluated on.

WHY THIS IS NECESSARY
---------------------
results/baseline/baseline_report.txt was produced by a standalone script that
built its own dataframe by scanning folders, then split it with the same seed.
Same seed + same ratios does NOT give the same subset when the input row order
differs -- so the 99.09% in that file and the multimodal number are measured on
two different 4,829-image samples. Comparing them directly is an unpaired
comparison dressed up as a paired one.

Re-scoring the baseline checkpoint on the multimodal model's exact test rows
makes every later comparison paired at the level of the individual image, which
is what licenses McNemar's test in Chapter 9.

Label-space note: the baseline was trained on sorted FOLDER names, the
multimodal model on sorted SNAKE_CASE labels. Those two orderings are not the
same permutation (folders put "Potato___Late_blight" before "Potato___healthy"
because uppercase 'L' < lowercase 'h' in ASCII). BASELINE_TO_OURS below is the
explicit remap; getting it wrong would silently swap two classes and destroy
the comparison, so it is asserted against the checkpoint's stored class_names.
"""
# -- run from anywhere: project root is the cwd, src/ is importable --
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path.insert(0, _os.path.join(_ROOT, "src"))
_os.chdir(_ROOT)

import os, time, json
import numpy as np, pandas as pd, torch, torch.nn as nn
import torchvision.models as tvm
from torch.utils.data import Dataset, DataLoader
from PIL import Image, ImageFile
from torchvision import transforms

from config import CLASS_NAMES, IMAGE_SIZE

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None
OUT = "results/report_assets"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

FEAT_DIM, HIDDEN, DROPOUT = 512, 256, 0.4


class ImageOnlyCNN(nn.Module):
    """Verbatim copy of the architecture in baseline_cnn_standalone_1.py."""

    def __init__(self, n_classes=9, feat_dim=FEAT_DIM, hidden=HIDDEN, dropout=DROPOUT):
        super().__init__()
        base = tvm.efficientnet_b0(weights=None)
        in_features = base.classifier[1].in_features
        base.classifier = nn.Identity()
        self.backbone = base
        self.projection = nn.Sequential(
            nn.Linear(in_features, feat_dim), nn.BatchNorm1d(feat_dim),
            nn.ReLU(inplace=True), nn.Dropout(dropout))
        self.classifier = nn.Sequential(
            nn.Linear(feat_dim, hidden), nn.BatchNorm1d(hidden),
            nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.BatchNorm1d(hidden // 2),
            nn.ReLU(inplace=True), nn.Dropout(dropout / 2),
            nn.Linear(hidden // 2, n_classes))

    def forward(self, x):
        return self.classifier(self.projection(self.backbone(x)))


class ImgDS(Dataset):
    def __init__(self, paths, tf):
        self.paths, self.tf = paths, tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        try:
            with Image.open(self.paths[i]) as raw:
                img = raw.convert("RGB")
                img.load()
        except Exception:
            img = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), (0, 0, 0))
        return self.tf(img)


tf = transforms.Compose([
    transforms.Resize(int(IMAGE_SIZE * 1.1)), transforms.CenterCrop(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

test_df = pd.read_csv(f"{OUT}/split_test.csv")
ckpt = torch.load("results/baseline/baseline_model.pth", map_location=DEVICE, weights_only=False)
folder_names = ckpt["class_names"]

FOLDER_TO_LABEL = {
    "Pepper,_bell___Bacterial_spot": "pepper_bacterial_spot",
    "Pepper,_bell___healthy": "pepper_healthy",
    "Potato___Early_blight": "potato_early_blight",
    "Potato___Late_blight": "potato_late_blight",
    "Potato___healthy": "potato_healthy",
    "Tomato___Early_blight": "tomato_early_blight",
    "Tomato___Late_blight": "tomato_late_blight",
    "Tomato___Leaf_Mold": "tomato_leaf_mold",
    "Tomato___healthy": "tomato_healthy",
}
BASELINE_TO_OURS = np.array([CLASS_NAMES.index(FOLDER_TO_LABEL[f]) for f in folder_names])
assert sorted(BASELINE_TO_OURS.tolist()) == list(range(9)), "label remap is not a permutation"
print("baseline idx -> our idx:", BASELINE_TO_OURS.tolist())

model = ImageOnlyCNN(n_classes=ckpt["num_classes"])
model.load_state_dict(ckpt["state_dict"])
model.to(DEVICE).eval()
print(f"baseline checkpoint val_acc={ckpt['val_acc']:.6f}")

loader = DataLoader(ImgDS(test_df["image_path"].values, tf), batch_size=32,
                    shuffle=False, num_workers=0)
LG = []
t0 = time.time(); n = 0
with torch.no_grad():
    for x in loader:
        LG.append(model(x.to(DEVICE)).cpu().numpy())
        n += x.size(0)
        if n % 640 == 0:
            print(f"  {n}/{len(test_df)}  {time.time()-t0:.0f}s", flush=True)
wall = time.time() - t0

logits_baseline_order = np.concatenate(LG)
# Reorder columns into OUR canonical class index space.
logits = np.zeros_like(logits_baseline_order)
logits[:, BASELINE_TO_OURS] = logits_baseline_order
np.savez_compressed(f"{OUT}/baseline_cache.npz", logits=logits,
                    y_true=test_df["label_idx"].values)
acc = (logits.argmax(1) == test_df["label_idx"].values).mean()
json.dump({"n": int(n), "wall_seconds": wall, "ms_per_image": 1000 * wall / n,
           "paired_test_accuracy": float(acc), "ckpt_val_acc": float(ckpt["val_acc"])},
          open(f"{OUT}/baseline_meta.json", "w"), indent=2)
print(f"DONE  baseline paired test accuracy = {acc:.6f}  ({wall:.0f}s)")
