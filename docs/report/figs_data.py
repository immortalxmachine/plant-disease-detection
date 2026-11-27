"""
Figures 1-8: dataset composition and the environmental feature space.

WHY THIS BLOCK MATTERS
----------------------
The central claim of this project is that temperature + humidity carry
class-discriminative signal that pixels alone do not. That claim has to be
demonstrated on the DATA before any model is shown, otherwise the later
accuracy gain has no mechanism attached to it. These eight figures establish:
  (a) what the corpus contains and how balanced it is,
  (b) where the nine classes sit in the 2-D environmental plane,
  (c) how much the class-conditional environmental distributions overlap,
  (d) therefore, exactly how much information the env branch can possibly add.
"""
# -- run from anywhere: project root is the cwd, src/ is importable --
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
_sys.path.insert(0, _os.path.join(_ROOT, "src"))
_os.chdir(_ROOT)

import os, json
import numpy as np, pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from scipy.stats import gaussian_kde
from figstyle import *
from config import ENV_PARAMS, CLASS_NAMES

OUT = "results/report_assets"
df = pd.read_csv("data/dataset.csv")
tr = pd.read_csv(f"{OUT}/split_train.csv")
va = pd.read_csv(f"{OUT}/split_val.csv")
te = pd.read_csv(f"{OUT}/split_test.csv")
CN = CLASS_NAMES
stats = {}

# -- FIG 1  Corpus composition, stacked by split ------------------------------
# WHY: the reader must be able to check that the stratified split really is
# stratified. A 70/15/15 that drifted would invalidate every later comparison.
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.7, 1]})
counts = pd.DataFrame({s: d["label"].value_counts() for s, d in
                       [("Train", tr), ("Validation", va), ("Test", te)]}).reindex(CN).fillna(0)
bottom = np.zeros(len(CN))
for s, c in [("Train", GREEN), ("Validation", BLUE), ("Test", AMBER)]:
    a1.bar(range(len(CN)), counts[s], bottom=bottom, color=c, label=s, width=0.72,
           edgecolor="white", linewidth=0.8)
    bottom += counts[s].values
for i, t in enumerate(bottom):
    a1.text(i, t + 60, f"{int(t):,}", ha="center", fontsize=9, color=MUTED)
a1.set_xticks(range(len(CN)))
a1.set_xticklabels([SHORT[c] for c in CN], fontsize=8)
a1.set_ylabel("Images")
a1.set_title("Corpus composition by class and split")
a1.legend(ncol=3, loc="upper right")
a1.set_ylim(0, bottom.max() * 1.18)
share = counts.div(counts.sum(axis=1), axis=0) * 100
a2.barh(range(len(CN)), share["Train"], color=GREEN, label="Train")
a2.barh(range(len(CN)), share["Validation"], left=share["Train"], color=BLUE, label="Val")
a2.barh(range(len(CN)), share["Test"], left=share["Train"] + share["Validation"], color=AMBER, label="Test")
a2.set_yticks(range(len(CN)))
a2.set_yticklabels([PRETTY[c] for c in CN], fontsize=8)
a2.set_xlabel("% of class")
a2.set_xlim(0, 100)
a2.set_title("Split ratio held per class\n(stratification check)")
for x in (70, 85):
    a2.axvline(x, color=INK, ls=":", lw=1)
save(fig, "fig01_corpus_composition")
stats["counts_by_split"] = counts.astype(int).to_dict()
stats["imbalance_ratio"] = float(counts.sum(axis=1).max() / counts.sum(axis=1).min())

# -- FIG 2  Environmental plane: where each class lives -----------------------
# WHY: this single scatter is the visual thesis of the project. If the nine
# clouds were fully superimposed the env branch could add nothing; the fact
# that they separate into distinct envelopes is the mechanism behind the gain.
fig, ax = plt.subplots(figsize=(12, 7.6))
handles = []
for n, c in enumerate(CN, 1):
    sub = df[df.label == c]
    d = sub.sample(min(650, len(sub)), random_state=42)
    ax.scatter(d.temperature, d.humidity, s=9, alpha=0.30, color=CLASS_COLORS[c], edgecolors="none")
    mt, mh = sub.temperature.mean(), sub.humidity.mean()
    st, sh = sub.temperature.std(), sub.humidity.std()
    ax.add_patch(Ellipse((mt, mh), 4 * st, 4 * sh, fill=False, color=CLASS_COLORS[c], lw=1.8, alpha=0.9))
    ax.scatter([mt], [mh], s=210, color=CLASS_COLORS[c], edgecolors="white", linewidths=1.8, zorder=5)
    ax.text(mt, mh, str(n), ha="center", va="center", color="white", fontsize=9, weight="bold", zorder=6)
    handles.append(plt.Line2D([], [], marker="o", ls="", ms=9, color=CLASS_COLORS[c],
                              label=f"{n}.  {PRETTY[c]}"))
ax.set_xlabel("Temperature (degrees C)")
ax.set_ylabel("Relative humidity (%)")
ax.set_title("The environmental plane - class-conditional envelopes (2 sigma)")
ax.set_ylim(15, 112)
ax.legend(handles=handles, fontsize=8.6, loc="lower left", ncol=2,
          title="Numbered marker = class centroid", title_fontsize=8.6)
save(fig, "fig02_env_plane")

# -- FIG 3  Marginal distributions --------------------------------------------
# WHY: the 2-D scatter can hide overlap. Marginals show that NEITHER variable
# alone separates the classes -- it is the joint (temp, humidity) pair that does.
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.6))
for ax, col, lab in [(axes[0], "temperature", "Temperature (degrees C)"),
                     (axes[1], "humidity", "Relative humidity (%)")]:
    for c in CN:
        d = df[df.label == c][col].values
        xs = np.linspace(d.min(), d.max(), 220)
        ys = gaussian_kde(d)(xs)
        ax.plot(xs, ys, color=CLASS_COLORS[c], lw=1.9, label=PRETTY[c])
        ax.fill_between(xs, ys, color=CLASS_COLORS[c], alpha=0.08)
    ax.set_xlabel(lab)
    ax.set_ylabel("Density")
    ax.set_title(f"Class-conditional {col} density")
axes[1].legend(fontsize=7.6, ncol=1, loc="upper left")
save(fig, "fig03_env_marginals")

# -- FIG 4  Pairwise separability of the environmental envelopes --------------
# WHY: quantifies figure 2. Bhattacharyya distance between the 2-D Gaussians
# tells us, per class PAIR, how much env context can disambiguate them. A high
# value on the visually-mimetic pairs (potato vs tomato late blight) is the
# precise reason the fusion model can beat the image-only baseline.
def bhattacharyya(m1, s1, m2, s2):
    S = (s1 + s2) / 2
    dm = (m1 - m2).reshape(-1, 1)
    t1 = 0.125 * (dm.T @ np.linalg.inv(S) @ dm).item()
    t2 = 0.5 * np.log(np.linalg.det(S) / np.sqrt(np.linalg.det(s1) * np.linalg.det(s2)))
    return t1 + t2

M = np.zeros((len(CN), len(CN)))
for i, a in enumerate(CN):
    A = df[df.label == a][["temperature", "humidity"]].values
    for j, b in enumerate(CN):
        if i == j:
            continue
        B = df[df.label == b][["temperature", "humidity"]].values
        M[i, j] = bhattacharyya(A.mean(0), np.cov(A.T), B.mean(0), np.cov(B.T))
fig, ax = plt.subplots(figsize=(9.6, 8))
im = ax.imshow(M, cmap="YlGnBu")
ax.set_xticks(range(len(CN)))
ax.set_xticklabels([SHORT[c] for c in CN], fontsize=7.5, rotation=45, ha="right")
ax.set_yticks(range(len(CN)))
ax.set_yticklabels([PRETTY[c] for c in CN], fontsize=8)
for i in range(len(CN)):
    for j in range(len(CN)):
        if i != j:
            ax.text(j, i, f"{M[i,j]:.1f}", ha="center", va="center", fontsize=7,
                    color="white" if M[i, j] > M.max() * 0.55 else INK)
ax.set_title("Environmental separability - Bhattacharyya distance between\n"
             "class-conditional 2-D Gaussians (higher = easier to separate from env alone)")
ax.grid(False)
fig.colorbar(im, ax=ax, shrink=0.75, label="Bhattacharyya distance")
save(fig, "fig04_env_separability")
stats["bhattacharyya"] = {f"{CN[i]}|{CN[j]}": round(float(M[i, j]), 3)
                          for i in range(len(CN)) for j in range(len(CN)) if i < j}

# -- FIG 5  Literature spec vs realised sample --------------------------------
# WHY: the env values are SYNTHETIC. The report must prove the generator did
# what config.py promised -- that the empirical mean/sigma match the literature
# parameters -- otherwise the "research-grounded" claim is unverified.
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))
for ax, key, col, lab in [(axes[0], "temp", "temperature", "Temperature (degrees C)"),
                          (axes[1], "humidity", "humidity", "Relative humidity (%)")]:
    spec_m = [ENV_PARAMS[c][key][0] for c in CN]
    spec_s = [ENV_PARAMS[c][key][1] for c in CN]
    emp_m = [df[df.label == c][col].mean() for c in CN]
    emp_s = [df[df.label == c][col].std() for c in CN]
    y = np.arange(len(CN))
    ax.errorbar(spec_m, y - 0.16, xerr=spec_s, fmt="o", color=GREEN, capsize=3,
                label="Specified (config.py)")
    ax.errorbar(emp_m, y + 0.16, xerr=emp_s, fmt="s", color=AMBER, capsize=3,
                label="Realised (32,191 samples)")
    ax.set_yticks(y)
    ax.set_yticklabels([PRETTY[c] for c in CN] if ax is axes[0] else [""] * len(CN), fontsize=8)
    ax.set_xlabel(lab)
    ax.set_title("Generator fidelity - " + lab.split(" (")[0])
    ax.legend(fontsize=8.5)
save(fig, "fig05_generator_fidelity")
stats["generator_fidelity"] = {
    c: {"temp_spec": list(ENV_PARAMS[c]["temp"]),
        "temp_emp": [round(df[df.label == c].temperature.mean(), 2), round(df[df.label == c].temperature.std(), 2)],
        "hum_spec": list(ENV_PARAMS[c]["humidity"]),
        "hum_emp": [round(df[df.label == c].humidity.mean(), 2), round(df[df.label == c].humidity.std(), 2)]}
    for c in CN}

# -- FIG 6  Sample leaves, one row per class ----------------------------------
# WHY: shows the reader the visual mimicry problem directly. The potato and
# tomato late-blight rows are near-indistinguishable to the eye -- which is
# exactly the failure mode the environmental branch is built to repair.
fig, axes = plt.subplots(len(CN), 6, figsize=(11.5, 15.5))
for r, c in enumerate(CN):
    paths = df[df.label == c]["image_path"].sample(6, random_state=7).values
    for k, p in enumerate(paths):
        ax = axes[r, k]
        try:
            ax.imshow(Image.open(p).convert("RGB").resize((190, 190)))
        except Exception:
            ax.text(.5, .5, "n/a", ha="center")
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_edgecolor(CLASS_COLORS[c]); sp.set_linewidth(2)
    axes[r, 0].set_ylabel(PRETTY[c].replace(" - ", "\n"), fontsize=8.5, rotation=0, ha="right",
                          va="center", color=CLASS_COLORS[c], weight="bold", labelpad=52)
fig.suptitle("Representative leaf samples - six per class", fontsize=14, weight="bold", y=0.995)
fig.subplots_adjust(hspace=0.06, wspace=0.04)
save(fig, "fig06_sample_leaves")

# -- FIG 7  Image property audit ----------------------------------------------
# WHY: resize-to-224 is only harmless if the source images are roughly square
# and of adequate resolution. This audit justifies the preprocessing choice
# rather than assuming it.
rows = []
for c in CN:
    for p in df[df.label == c]["image_path"].sample(120, random_state=3).values:
        try:
            with Image.open(p) as im:
                w, h = im.size
            rows.append((c, w, h, w / h, os.path.getsize(p) / 1024))
        except Exception:
            pass
aud = pd.DataFrame(rows, columns=["label", "w", "h", "ar", "kb"])
fig, ax = plt.subplots(1, 3, figsize=(14, 4.4))
ax[0].hist(aud.w, bins=30, color=GREEN, alpha=.85)
ax[0].axvline(224, color=RED, ls="--", lw=1.6)
ax[0].set_title("Source width (px)"); ax[0].set_xlabel("pixels")
ax[0].text(224, ax[0].get_ylim()[1] * .9, " 224 target", color=RED, fontsize=8.5)
ax[1].hist(aud.ar, bins=30, color=BLUE, alpha=.85)
ax[1].axvline(1.0, color=RED, ls="--", lw=1.6)
ax[1].set_title("Aspect ratio (w/h)"); ax[1].set_xlabel("ratio")
ax[2].hist(aud.kb, bins=30, color=AMBER, alpha=.85)
ax[2].set_title("File size"); ax[2].set_xlabel("KB")
fig.suptitle("Image property audit - 1,080 randomly sampled files", fontsize=13, weight="bold")
save(fig, "fig07_image_audit")
stats["image_audit"] = {"median_w": float(aud.w.median()), "median_h": float(aud.h.median()),
                        "median_ar": float(aud.ar.median()), "median_kb": float(aud.kb.median()),
                        "pct_square": float(aud.ar.between(0.98, 1.02).mean() * 100),
                        "pct_ge_224": float((aud.w >= 224).mean() * 100),
                        "n_sampled": int(len(aud))}

# -- FIG 8  Augmentation pipeline, visualised ---------------------------------
# WHY: augmentation is described in prose in most reports and therefore never
# checked. Showing one leaf under eight independent draws makes the severity of
# the policy auditable -- and explains why train accuracy sits BELOW val accuracy.
import torch
from dataloader import _train_transforms, _eval_transforms
MEAN = np.array([0.485, 0.456, 0.406]); STD = np.array([0.229, 0.224, 0.225])
inv = lambda t: np.clip(t.numpy().transpose(1, 2, 0) * STD + MEAN, 0, 1)
src = Image.open(df[df.label == "tomato_leaf_mold"]["image_path"].iloc[0]).convert("RGB")
tt, et = _train_transforms(), _eval_transforms()
torch.manual_seed(1)
fig, axes = plt.subplots(2, 5, figsize=(13.5, 5.8))
axes[0, 0].imshow(src.resize((224, 224))); axes[0, 0].set_title("Original", fontsize=10)
axes[1, 0].imshow(inv(et(src))); axes[1, 0].set_title("Eval transform\n(resize + centre-crop)", fontsize=9.5)
for i in range(1, 5):
    axes[0, i].imshow(inv(tt(src))); axes[0, i].set_title(f"Train draw {i}", fontsize=9.5)
    axes[1, i].imshow(inv(tt(src))); axes[1, i].set_title(f"Train draw {i+4}", fontsize=9.5)
for a in axes.ravel():
    a.set_xticks([]); a.set_yticks([]); a.grid(False)
fig.suptitle("Augmentation policy - eight independent draws from the training transform",
             fontsize=13, weight="bold")
save(fig, "fig08_augmentation")

json.dump(stats, open(f"{OUT}/stats_data.json", "w"), indent=2, default=str)
print("data figures complete")
