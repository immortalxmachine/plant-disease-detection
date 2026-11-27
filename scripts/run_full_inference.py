# run_full_inference.py
"""
Single-pass inference over the held-out test split.

WHY THIS EXISTS
---------------
evaluate.py runs inference and plots in one shot. For a 100-page technical
report we need to run *many* analyses (ablations, calibration, t-SNE,
per-class error taxonomy, environment sensitivity). Re-running the CNN for
each one would cost minutes of CPU each time and — more importantly — would
make the report's numbers non-reproducible if anything drifted.

So we do exactly ONE forward pass and cache every intermediate tensor:
    img_feat  [N, 512]  output of ImageBranch (post-projection)
    env_feat  [N,  32]  output of EnvBranch
    logits    [N,   9]
Because the fusion head is a pure function of (img_feat, env_feat), every
ablation below can be recomputed from the cache in milliseconds without
touching the CNN again.
"""
# -- run from anywhere: project root is the cwd, src/ is importable --
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path.insert(0, _os.path.join(_ROOT, "src"))
_os.chdir(_ROOT)

import os, time, json
import numpy as np, pandas as pd, torch
from sklearn.model_selection import train_test_split

from config import (CSV_PATH, MODEL_DIR, TRAIN_RATIO, VAL_RATIO, TEST_RATIO,
                    SEED, IDX_TO_CLASS, NUM_CLASSES, BATCH_SIZE)
from dataloader import PlantDiseaseDataset, _eval_transforms
from model import PlantDiseaseModel
from torch.utils.data import DataLoader

OUT = "results/report_assets"
os.makedirs(OUT, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(SEED); np.random.seed(SEED)

# ── Reproduce the EXACT same split used by dataloader.get_dataloaders ─────────
df = pd.read_csv(CSV_PATH)
train_df, tmp_df = train_test_split(df, test_size=1 - TRAIN_RATIO,
                                    stratify=df["label_idx"], random_state=SEED)
val_size_rel = VAL_RATIO / (VAL_RATIO + TEST_RATIO)
val_df, test_df = train_test_split(tmp_df, test_size=1 - val_size_rel,
                                   stratify=tmp_df["label_idx"], random_state=SEED)
print(f"split  train={len(train_df)}  val={len(val_df)}  test={len(test_df)}")
for name, d in [("train", train_df), ("val", val_df), ("test", test_df)]:
    d.to_csv(f"{OUT}/split_{name}.csv", index=False)

ds = PlantDiseaseDataset(test_df, transform=_eval_transforms())
loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0,
                    persistent_workers=False)

ckpt = torch.load(os.path.join(MODEL_DIR, "best_model.pth"), map_location=DEVICE)
model = PlantDiseaseModel(); model.load_state_dict(ckpt["state_dict"])
model.to(DEVICE).eval()
print(f"checkpoint  epoch={ckpt['epoch']}  val_acc={ckpt['val_acc']:.6f}  val_loss={ckpt['val_loss']:.6f}")

IF, EF, LG, YT, ENV = [], [], [], [], []
t0 = time.time(); n = 0
with torch.no_grad():
    for images, env, labels in loader:
        images, env = images.to(DEVICE), env.to(DEVICE)
        img_f = model.image_branch(images)
        env_f = model.env_branch(env)
        logits = model.fusion_head(img_f, env_f)
        IF.append(img_f.cpu().numpy()); EF.append(env_f.cpu().numpy())
        LG.append(logits.cpu().numpy()); YT.append(labels.numpy()); ENV.append(env.cpu().numpy())
        n += images.size(0)
        if n % (BATCH_SIZE * 20) == 0:
            el = time.time() - t0
            print(f"  {n}/{len(ds)}   {el:.0f}s   {n/el:.1f} img/s", flush=True)
wall = time.time() - t0

np.savez_compressed(f"{OUT}/test_cache.npz",
                    img_feat=np.concatenate(IF), env_feat=np.concatenate(EF),
                    logits=np.concatenate(LG), y_true=np.concatenate(YT),
                    env_norm=np.concatenate(ENV),
                    temperature=test_df["temperature"].values,
                    humidity=test_df["humidity"].values)
test_df[["image_path", "label", "label_idx"]].to_csv(f"{OUT}/test_index.csv", index=False)

json.dump({"n_test": int(n), "wall_seconds": wall, "img_per_sec": n / wall,
           "ms_per_image": 1000 * wall / n, "device": str(DEVICE),
           "ckpt_epoch": int(ckpt["epoch"]), "ckpt_val_acc": float(ckpt["val_acc"]),
           "ckpt_val_loss": float(ckpt["val_loss"]),
           "torch": torch.__version__, "threads": torch.get_num_threads()},
          open(f"{OUT}/inference_meta.json", "w"), indent=2)
print(f"DONE  {n} images in {wall:.1f}s  ({1000*wall/n:.1f} ms/img)")
