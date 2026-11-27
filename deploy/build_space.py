# deploy/build_space.py
"""
Assemble a ready-to-upload Hugging Face Space from this project.

    python deploy/build_space.py

Writes everything into  deploy/space/  -- that folder is what you push to the
Space repo. It is self-contained and roughly 55 MB.

WHAT IT DELIBERATELY LEAVES OUT
-------------------------------
* models/best_model.pth  -- the trained weights.
  A Hugging Face Space repo is publicly browsable: every committed file can be
  downloaded from the Files tab by anyone, regardless of what the app allows.
  So the checkpoint never goes in. Upload it to a SEPARATE PRIVATE model repo
  instead and give the Space an HF_TOKEN secret; server.py fetches it at boot.
  See deploy/README_DEPLOY.md.
* data/raw_images/ in full (~32k images). Only the 72 leaves the gallery
  actually shows are copied.
* venv/, __pycache__/, notebooks, report generators, the .docx/.pptx/.pdf.

This script only READS the project and WRITES inside deploy/space/.
"""

from __future__ import annotations

import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "space")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "webapp"))


# ── files that must be present for the app to run ────────────────────────────
CODE_FILES = [
    "src/config.py",
    "src/model.py",
    "webapp/server.py",
    "webapp/static/index.html",
    "webapp/static/style.css",
    "webapp/static/app.js",
]

ASSET_DIRS = [
    "results",
    "results/generated",
    "results/report_assets",
    "results/baseline",
]

# Only the figures the page links to, plus the small text artefacts it reads.
ASSET_EXT = (".png", ".jpg", ".jpeg")
EXTRA_ASSETS = [
    "results/training_log.csv",
    "results/report_assets/stats_data.json",
    "results/baseline/baseline_report.txt",
]


def copy(src_rel, dst_root=OUT, quiet=False):
    src = os.path.join(ROOT, src_rel)
    dst = os.path.join(dst_root, src_rel)
    if not os.path.exists(src):
        print(f"  -- skip (missing): {src_rel}")
        return 0
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst)
    if not quiet:
        print(f"  ok {src_rel}")
    return os.path.getsize(src)


def main():
    # Clear the bundle but KEEP .git -- once the folder is wired to a Space
    # remote, blowing away .git on every rebuild would orphan the deployment.
    os.makedirs(OUT, exist_ok=True)
    for name in os.listdir(OUT):
        if name == ".git":
            continue
        path = os.path.join(OUT, name)
        shutil.rmtree(path) if os.path.isdir(path) else os.remove(path)
    total = 0

    print("\n[1/6] application code")
    for f in CODE_FILES:
        total += copy(f)

    print("\n[2/6] figures and evaluation artefacts")
    n = 0
    for d in ASSET_DIRS:
        full = os.path.join(ROOT, d)
        if not os.path.isdir(full):
            continue
        for name in sorted(os.listdir(full)):
            if name.lower().endswith(ASSET_EXT):
                total += copy(f"{d}/{name}", quiet=True)
                n += 1
    for f in EXTRA_ASSETS:
        total += copy(f, quiet=True)
        n += 1
    print(f"  ok {n} asset files")

    print("\n[3/6] the 72 gallery sample leaves")
    from server import build_samples          # noqa: E402  (needs sys.path above)
    items = build_samples()["items"]
    for s in items:
        total += copy(s["rel"], quiet=True)
    print(f"  ok {len(items)} leaf images")

    print("\n[4/6] container + metadata")
    write(os.path.join(OUT, "Dockerfile"), DOCKERFILE)
    write(os.path.join(OUT, "requirements.txt"), REQUIREMENTS)
    write(os.path.join(OUT, "README.md"), SPACE_README)
    write(os.path.join(OUT, ".gitignore"), GITIGNORE)
    write(os.path.join(OUT, ".gitattributes"), GITATTRIBUTES)
    write(os.path.join(OUT, ".dockerignore"), DOCKERIGNORE)
    write(os.path.join(OUT, "render.yaml"), RENDER_YAML)

    # Hugging Face caps short_description at 60 chars and enforces it in a
    # pre-receive hook -- i.e. the push fails after the whole 36 MB uploads.
    # Far cheaper to catch it here.
    for line in SPACE_README.splitlines():
        if line.startswith("short_description:"):
            desc = line.split(":", 1)[1].strip()
            if len(desc) > 60:
                print(f"  !! ABORT: short_description is {len(desc)} chars (max 60)")
                sys.exit(1)
            print(f"  ok short_description {len(desc)}/60 chars")

    print("\n[5/6] safety check -- no weights in the bundle")
    leaked = []
    for base, _, files in os.walk(OUT):
        for f in files:
            if f.endswith((".pth", ".pt", ".onnx", ".ckpt", ".safetensors")):
                leaked.append(os.path.join(base, f))
    if leaked:
        print("  !! ABORT: model weights found in the bundle:")
        for f in leaked:
            print("     ", f)
        sys.exit(1)
    print("  ok no checkpoint files present")

    print("\n[6/6] done")
    print(f"  bundle : {OUT}")
    print(f"  size   : {total / 1e6:.1f} MB")
    print("\n  Next: follow deploy/README_DEPLOY.md")
    print("  Remember the checkpoint goes to a PRIVATE model repo, not here.\n")


def write(path, text):
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    print(f"  ok {os.path.basename(path)}")


# ── generated files ──────────────────────────────────────────────────────────

DOCKERFILE = """\
FROM python:3.11-slim

# Hugging Face Spaces runs the container as uid 1000.
RUN useradd -m -u 1000 user

# The app dir must be owned by `user`, not root: importing config.py runs
# os.makedirs() for MODEL_DIR / PROCESSED_DIR, which needs write permission on
# the parent. WORKDIR alone would create this root-owned and the app would die
# with PermissionError before serving a single request.
RUN mkdir -p /home/user/app && chown user:user /home/user/app
WORKDIR /home/user/app

# torch and torchvision come from PyTorch's CPU-only index, installed on their
# own line with --index-url (NOT --extra-index-url: that merges indexes and pip
# would happily pull the ~2.5 GB CUDA build from PyPI instead). Everything else
# installs normally from PyPI afterwards.
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \\
    pip install --no-cache-dir \\
        --index-url https://download.pytorch.org/whl/cpu \\
        "torch>=2.0.0" "torchvision>=0.15.0" && \\
    pip install --no-cache-dir -r requirements.txt

COPY --chown=user . .

# Pre-create the two directories config.py makes on import that are not part of
# the bundle. Targeted mkdir + chown rather than a recursive chown, which would
# duplicate every copied file into a new layer.
RUN mkdir -p models data/processed && chown user:user models data data/processed

USER user
# PORT is deliberately NOT pinned here: Hugging Face expects 7860 (server.py's
# default) while Render injects its own $PORT at runtime. One image, both hosts.
ENV PYTHONUNBUFFERED=1 \\
    PDD_HOST=0.0.0.0 \\
    PDD_NO_BROWSER=1 \\
    PDD_THREADS=1 \\
    HF_HOME=/home/user/.cache/huggingface

EXPOSE 7860
CMD ["python", "webapp/server.py"]
"""

# torch/torchvision are installed separately in the Dockerfile from the CPU-only
# index -- keep them out of here so pip cannot resolve them against PyPI.
REQUIREMENTS = """\
Pillow>=10.0.0
huggingface_hub>=0.23.0
"""

GITIGNORE = """\
# The trained weights must NEVER be committed to a public Space repo --
# a Space's Files tab is world-readable. Keep them in a private model repo.
*.pth
*.pt
*.ckpt
*.onnx
*.safetensors
models/

__pycache__/
*.pyc
venv/
"""

DOCKERIGNORE = """\
.git
__pycache__/
*.pyc
*.pth
*.pt
*.ckpt
*.onnx
*.safetensors
"""

# Render.com blueprint. Free plan: 512 MB RAM, 0.1 CPU, no credit card, and the
# service sleeps after 15 min idle (30-60 s cold start on the next visit).
# The same Dockerfile serves both Render and Hugging Face -- server.py reads
# $PORT, which Render injects.
RENDER_YAML = """\
services:
  - type: web
    name: plant-disease-detection
    runtime: docker
    plan: free
    region: singapore          # closest free region to India; also: oregon, frankfurt
    dockerfilePath: ./Dockerfile
    healthCheckPath: /api/health
    envVars:
      - key: PDD_HOST
        value: 0.0.0.0
      - key: PDD_NO_BROWSER
        value: "1"
      - key: PDD_THREADS
        value: "1"
      - key: PDD_MODEL_REPO
        sync: false            # set in the Render dashboard
      - key: HF_TOKEN
        sync: false            # secret -- set in the Render dashboard
      - key: HF_HOME
        value: /tmp/hf
"""

GITATTRIBUTES = """\
# Store text as LF regardless of the committer's core.autocrlf. A Dockerfile
# committed with CRLF breaks the Linux image build in confusing ways.
* text=auto eol=lf
Dockerfile text eol=lf
*.py  text eol=lf
*.sh  text eol=lf
*.yaml text eol=lf

# Binary assets go through LFS (and must not be line-ending converted).
*.png  filter=lfs diff=lfs merge=lfs -text
*.jpg  filter=lfs diff=lfs merge=lfs -text
*.JPG  filter=lfs diff=lfs merge=lfs -text
*.jpeg filter=lfs diff=lfs merge=lfs -text
"""

SPACE_README = """\
---
title: Multimodal Plant Disease Detection
emoji: 🌿
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Leaf image + weather fusion for plant disease diagnosis
---

# 🌿 Multimodal Plant Disease Detection

**A project by ADHITHYAA PARAMASIVAM**

A CNN + MLP fusion model that diagnoses plant disease from a **leaf image** *and* the
**temperature and humidity** around it, across 9 classes of tomato, potato and bell pepper.

Late blight needs cool, saturated air; early blight needs heat. Two lesions can look nearly
identical and still be different diseases, because the air around them was different. This
model reads both signals: EfficientNet-B0 encodes the leaf into a 512-d vector, a small MLP
encodes the environment into a 32-d vector, and the two are concatenated before
classification.

## Try it

Pick a leaf from the gallery (or upload your own), set the weather, and diagnose. You can
also run it **image-only** — with no sensor reading the app does not invent a number, it
classifies the leaf at all 441 points of the weather plane and averages the results,
integrating the environment branch out.

The **decision map** re-classifies the same leaf across a 21 × 21 temperature/humidity grid,
so you can see directly where the environment changes the diagnosis.

## Dataset

Leaf imagery from the **PlantifyDr** dataset (`lavaman151/plantifydr-dataset` on Kaggle).
Environmental values are **synthetic**, sampled from distributions documented in
plant-pathology literature — the page itself explains what that limitation means and why it
matters for the reported accuracy.

## Model weights

The trained checkpoint is not distributed with this Space.
"""


if __name__ == "__main__":
    main()
