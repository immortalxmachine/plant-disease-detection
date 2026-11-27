# webapp/server.py
"""
Zero-dependency web front-end for the Multimodal Plant Disease Detection System.

Uses ONLY the Python standard library for the HTTP layer (no Flask/FastAPI), so it
runs inside the existing venv without installing anything new.

Start it with:
    python webapp/server.py
or just double-click  START_DEMO.bat  in the project root.

This file only READS from the project. It never writes to or modifies any
existing file.
"""

from __future__ import annotations

import base64
import io
import json
import os
import random
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs, unquote

# ── Make the project root importable ─────────────────────────────────────────
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
STATIC = os.path.join(HERE, "static")
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import config as CFG  # noqa: E402

PORT = int(os.environ.get("PORT") or os.environ.get("PDD_PORT") or "7860")
# Localhost by default; a public host (HF Spaces) sets PDD_HOST=0.0.0.0.
HOST = os.environ.get("PDD_HOST", "127.0.0.1")

# Public deployments accept uploads from strangers -- cap the request body.
MAX_UPLOAD_BYTES = int(os.environ.get("PDD_MAX_UPLOAD_MB", "12")) * 1024 * 1024

# Directories the /file endpoint is allowed to serve from.
ALLOWED_ROOTS = [
    os.path.join(ROOT, "results"),
    os.path.join(ROOT, "data", "raw_images"),
]

MIME = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".JPG": "image/jpeg",
    ".gif": "image/gif",
    ".svg": "image/svg+xml",
    ".ico": "image/x-icon",
}


# ─────────────────────────────────────────────────────────────────────────────
# Where the trained weights come from.
#
# Locally: models/best_model.pth, as usual.
#
# On a public host (Hugging Face Spaces): the checkpoint must NOT live in the
# Space repo, because a Space's "Files" tab is world-readable -- anyone could
# download best_model.pth directly, bypassing this server entirely. Instead the
# weights sit in a PRIVATE model repo and are pulled at boot using a token kept
# in the Space's secrets. Visitors can run the demo; they cannot fetch the file.
#
#   PDD_MODEL_REPO = "your-username/plant-disease-weights"   (private repo id)
#   HF_TOKEN       = hf_...                                  (Space secret)
# ─────────────────────────────────────────────────────────────────────────────

def resolve_checkpoint(engine=None):
    """Return a local path to best_model.pth, downloading it privately if needed."""
    local = os.path.join(CFG.MODEL_DIR, "best_model.pth")
    if os.path.exists(local):
        return local

    repo = os.environ.get("PDD_MODEL_REPO", "").strip()
    if not repo:
        raise FileNotFoundError(
            f"Trained checkpoint not found at {local}. Run train.py first, or set "
            f"PDD_MODEL_REPO (plus an HF_TOKEN secret) to load it from a private "
            f"Hugging Face model repo."
        )

    token = (os.environ.get("HF_TOKEN")
             or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip() or None
    if engine:
        engine.message = f"fetching weights from {repo}…"
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError(
            "PDD_MODEL_REPO is set but huggingface_hub is not installed. "
            "Add 'huggingface_hub' to requirements.txt."
        ) from exc

    return hf_hub_download(
        repo_id=repo,
        filename=os.environ.get("PDD_MODEL_FILE", "best_model.pth"),
        token=token,
        cache_dir=os.environ.get("HF_HOME") or None,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Lazy model loading (torch import is slow — do it on a background thread so the
# page paints immediately and shows a live "warming up" indicator).
# ─────────────────────────────────────────────────────────────────────────────

class Engine:
    def __init__(self):
        self.lock = threading.Lock()
        self.state = "idle"          # idle | loading | ready | error
        self.message = ""
        self.model = None
        self.torch = None
        self.F = None
        self.device = None
        self.transform = None
        self.n_params = 0
        self.t_load = 0.0

    def start(self):
        with self.lock:
            if self.state in ("loading", "ready"):
                return
            self.state = "loading"
            self.message = "importing torch…"
        threading.Thread(target=self._load, daemon=True).start()

    def _load(self):
        t0 = time.time()
        try:
            import torch
            import torch.nn.functional as F
            from torchvision import transforms

            # Free hosting tiers are memory- and CPU-capped (Render's free plan
            # gives 512 MB / 0.1 CPU). Extra intra-op threads buy nothing for a
            # batch-of-one CNN but each carries its own allocator arena, so cap
            # them. Override with PDD_THREADS if running somewhere roomier.
            try:
                torch.set_num_threads(int(os.environ.get("PDD_THREADS", "1")))
            except Exception:
                pass

            self.message = "building network…"
            from model import PlantDiseaseModel

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            ckpt_path = resolve_checkpoint(self)

            self.message = "loading weights…"
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            net = PlantDiseaseModel()
            net.load_state_dict(ckpt["state_dict"])
            net.to(device).eval()

            self.torch = torch
            self.F = F
            self.device = device
            self.model = net
            self.n_params = sum(p.numel() for p in net.parameters())
            self.transform = transforms.Compose([
                transforms.Resize(int(CFG.IMAGE_SIZE * 1.1)),
                transforms.CenterCrop(CFG.IMAGE_SIZE),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225]),
            ])
            self.t_load = time.time() - t0
            self.state = "ready"
            self.message = f"ready on {device.type.upper()}"
            print(f"[engine] model ready on {device} in {self.t_load:.1f}s "
                  f"({self.n_params:,} params)")
        except Exception as exc:  # pragma: no cover
            self.state = "error"
            self.message = f"{type(exc).__name__}: {exc}"
            print(f"[engine] FAILED: {self.message}")

    # ── inference ────────────────────────────────────────────────────────────

    def _env_tensor(self, pairs):
        """pairs: list of (temp_c, humidity_pct) -> normalised [N,2] tensor."""
        torch = self.torch
        rows = [[(t - CFG.TEMP_MEAN) / CFG.TEMP_STD,
                 (h - CFG.HUMIDITY_MEAN) / CFG.HUMIDITY_STD] for t, h in pairs]
        return torch.tensor(rows, dtype=torch.float32, device=self.device)

    def predict(self, pil_img, temperature, humidity, sweep=True, use_env=True):
        """
        Runs the multimodal model.

        Returns probabilities at the requested (T, RH), plus two extras that make
        the fusion visible:
          * env_marginal – probabilities averaged over the whole plausible
            environment grid (i.e. what the image says on its own)
          * sweep        – argmax + confidence over a T x RH grid

        When use_env is False the caller has no sensor reading. The network still
        needs *something* on its second input, so instead of inventing a number we
        marginalise: the image is classified at every point of the environment
        grid and the resulting distributions are averaged. That is the honest
        "image-only" answer this architecture can give -- it integrates the env
        branch out rather than feeding it a fabricated value.
        """
        torch, F = self.torch, self.F
        x = self.transform(pil_img).unsqueeze(0).to(self.device)

        with torch.no_grad():
            t_img0 = time.time()
            img_feat = self.model.image_branch(x)          # [1, 512] — computed ONCE
            t_img = (time.time() - t_img0) * 1000

            # 1) the user's actual reading
            env = self._env_tensor([(temperature, humidity)])
            env_feat = self.model.env_branch(env)             # [1, 32]
            logits = self.model.fusion_head(img_feat, env_feat)
            probs = F.softmax(logits, dim=1)[0].tolist()

            # Per-stage trace: what each part of the network actually produced on
            # THIS input. Cheap to compute and makes the pipeline inspectable
            # instead of a diagram the reader has to take on faith.
            def stats(t):
                flat = t.flatten().float()
                return {
                    "shape": list(t.shape),
                    "mean": round(flat.mean().item(), 4),
                    "std": round(flat.std().item(), 4),
                    "min": round(flat.min().item(), 4),
                    "max": round(flat.max().item(), 4),
                    "l2": round(flat.norm().item(), 3),
                    # post-ReLU sparsity: how many units actually fired
                    "active_pct": round((flat > 0).float().mean().item() * 100, 1),
                }

            trace = {
                "input":    stats(x),
                "img_feat": stats(img_feat),
                "env_raw":  {"temperature": temperature, "humidity": humidity},
                "env_norm": {
                    "temperature": round((temperature - CFG.TEMP_MEAN) / CFG.TEMP_STD, 4),
                    "humidity": round((humidity - CFG.HUMIDITY_MEAN) / CFG.HUMIDITY_STD, 4),
                },
                "env_feat": stats(env_feat),
                "fused":    stats(torch.cat([img_feat, env_feat], dim=1)),
                "logits":   stats(logits),
                "logit_values": [round(v, 3) for v in logits[0].tolist()],
            }

            # 2) sweep the environment plane, reusing the same image features
            temps = [round(10 + i * (36 - 10) / 20, 2) for i in range(21)]
            hums = [round(30 + j * (100 - 30) / 20, 2) for j in range(21)]
            grid = [(t, h) for h in hums for t in temps]
            envs = self._env_tensor(grid)
            feats = img_feat.expand(len(grid), -1)
            g_logits = self.model.fusion_head(feats, self.model.env_branch(envs))
            g_probs = F.softmax(g_logits, dim=1)

            marginal = g_probs.mean(dim=0).tolist()
            conf, arg = g_probs.max(dim=1)
            sweep_data = {
                "temps": temps,
                "humidities": hums,
                "argmax": arg.tolist(),
                "confidence": [round(c, 4) for c in conf.tolist()],
            } if sweep else None

        # Without a sensor reading, the marginalised distribution *is* the answer.
        final = marginal if not use_env else probs

        order = sorted(range(len(final)), key=lambda i: final[i], reverse=True)
        return {
            "classes": CFG.CLASS_NAMES,
            "probs": [round(p, 6) for p in final],
            "env_probs": [round(p, 6) for p in probs],
            "env_marginal": [round(p, 6) for p in marginal],
            "used_env": bool(use_env),
            "predicted_class": CFG.CLASS_NAMES[order[0]],
            "confidence": round(final[order[0]], 6),
            "ranking": order,
            "sweep": sweep_data,
            "trace": trace,
            "timing_ms": {"cnn": round(t_img, 1)},
            "device": self.device.type,
        }

    # ── layer-by-layer introspection ─────────────────────────────────────────

    _arch_cache = None

    def architecture(self):
        """
        Walk the real network and report every stage: type, output shape and
        parameter count. Measured with forward hooks on a dummy batch rather
        than hardcoded, so it cannot drift out of sync with model.py.
        """
        if self._arch_cache is not None:
            return self._arch_cache

        torch = self.torch
        m = self.model
        rows, hooks = [], []

        # Each branch is numbered independently, because the two run in parallel
        # before merging -- a single global count would imply a sequence that the
        # network does not actually have.
        counters = {"image": 0, "env": 0, "fusion": 0}
        # Hooks fire during the forward pass, synthetic rows are appended
        # immediately -- so record registration order and sort by it at the end.
        seq = [0]

        def watch(branch, label, mod, note="", role=None):
            """role=None marks a support step (BatchNorm / ReLU / Dropout): real
            operations, but not what a textbook counts as a layer."""
            core = role is not None
            if core:
                counters[branch] += 1
            n = counters[branch] if core else None
            my_seq = seq[0]
            seq[0] += 1

            def hook(_m, _inp, out):
                shape = list(out.shape) if hasattr(out, "shape") else None
                rows.append({
                    "_seq": my_seq,
                    "branch": branch,
                    "layer_no": n,
                    "role": role or "",
                    "core": core,
                    "label": label,
                    "type": type(mod).__name__,
                    "out_shape": shape,
                    "params": sum(p.numel() for p in mod.parameters()),
                    "trainable": sum(p.numel() for p in mod.parameters()
                                     if p.requires_grad),
                    "note": note,
                })
            hooks.append(mod.register_forward_hook(hook))

        def synthetic(branch, role, shape, note):
            """Input layers have no module to hook -- they are the tensor itself."""
            counters[branch] += 1
            rows.append({
                "_seq": seq[0], "branch": branch,
                "layer_no": counters[branch], "role": role,
                "core": True, "label": "input", "type": "Input",
                "out_shape": shape, "params": 0, "trainable": 0, "note": note,
            })
            seq[0] += 1

        # ── Vision branch ────────────────────────────────────────────────────
        synthetic("image", "Input Layer", [1, 3, CFG.IMAGE_SIZE, CFG.IMAGE_SIZE],
                  "normalised RGB leaf image")
        feats = m.image_branch.backbone.features
        last = len(feats) - 1
        for i, stage in enumerate(feats):
            if i == 0:
                role, note = "Convolution Layer", "stem 3x3 convolution"
            elif i == last:
                role, note = "Convolution Layer", "head 1x1 convolution -> 1280 channels"
            else:
                role, note = "Convolution Block", f"inverted-residual (MBConv) stage {i}"
            watch("image", f"backbone.features[{i}]", stage, note, role)
        watch("image", "backbone.avgpool", m.image_branch.backbone.avgpool,
              "collapses each channel to one number -> 1280-d", "Pooling Layer")
        proj_roles = {0: ("Hidden Layer", "fully connected 1280 -> 512")}
        for i, layer in enumerate(m.image_branch.projection):
            role, note = proj_roles.get(i, (None, "normalise / activate / regularise"))
            watch("image", f"projection[{i}]", layer, note, role)

        # ── Environment branch ───────────────────────────────────────────────
        synthetic("env", "Input Layer", [1, 2], "z-scored temperature and humidity")
        env_roles = {0: ("Hidden Layer", "fully connected 2 -> 64"),
                     4: ("Hidden Layer", "fully connected 64 -> 32")}
        for i, layer in enumerate(m.env_branch.net):
            role, note = env_roles.get(i, (None, "normalise / activate / regularise"))
            watch("env", f"env_branch[{i}]", layer, note, role)

        # ── Fusion head ──────────────────────────────────────────────────────
        synthetic("fusion", "Concatenation Layer", [1, CFG.CNN_FEAT_DIM + CFG.ENV_FEAT_DIM],
                  f"{CFG.CNN_FEAT_DIM} image + {CFG.ENV_FEAT_DIM} environment = "
                  f"{CFG.CNN_FEAT_DIM + CFG.ENV_FEAT_DIM} values, joined end to end")
        fuse_roles = {
            0: ("Hidden Layer", f"fully connected {CFG.CNN_FEAT_DIM + CFG.ENV_FEAT_DIM} -> 256"),
            4: ("Hidden Layer", "fully connected 256 -> 128"),
            8: ("Output Layer", f"fully connected 128 -> {CFG.NUM_CLASSES} class scores"),
        }
        for i, layer in enumerate(m.fusion_head.net):
            role, note = fuse_roles.get(i, (None, "normalise / activate / regularise"))
            watch("fusion", f"fusion_head[{i}]", layer, note, role)

        with torch.no_grad():
            m(torch.zeros(1, 3, CFG.IMAGE_SIZE, CFG.IMAGE_SIZE, device=self.device),
              torch.zeros(1, 2, device=self.device))
        for h in hooks:
            h.remove()

        rows.sort(key=lambda r: r["_seq"])
        for r in rows:
            r.pop("_seq", None)

        total = sum(p.numel() for p in m.parameters())
        by_branch = {}
        for r in rows:
            by_branch[r["branch"]] = by_branch.get(r["branch"], 0) + r["params"]

        self._arch_cache = {
            "layers": rows,
            "total_params": total,
            "by_branch": by_branch,
            "image_size": CFG.IMAGE_SIZE,
            "num_classes": CFG.NUM_CLASSES,
        }
        return self._arch_cache


ENGINE = Engine()


# ─────────────────────────────────────────────────────────────────────────────
# Static project facts assembled for the front-end
# ─────────────────────────────────────────────────────────────────────────────

PRETTY = {
    "pepper_bacterial_spot": "Pepper — Bacterial Spot",
    "pepper_healthy": "Pepper — Healthy",
    "potato_early_blight": "Potato — Early Blight",
    "potato_late_blight": "Potato — Late Blight",
    "potato_healthy": "Potato — Healthy",
    "tomato_early_blight": "Tomato — Early Blight",
    "tomato_late_blight": "Tomato — Late Blight",
    "tomato_leaf_mold": "Tomato — Leaf Mold",
    "tomato_healthy": "Tomato — Healthy",
}

PATHOGEN = {
    "pepper_bacterial_spot": "Xanthomonas campestris pv. vesicatoria",
    "potato_early_blight": "Alternaria solani",
    "potato_late_blight": "Phytophthora infestans",
    "tomato_early_blight": "Alternaria solani",
    "tomato_late_blight": "Phytophthora infestans",
    "tomato_leaf_mold": "Passalora fulva",
    "pepper_healthy": "—",
    "potato_healthy": "—",
    "tomato_healthy": "—",
}


def read_json(path, default=None):
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return default


def read_training_log():
    path = os.path.join(ROOT, "results", "training_log.csv")
    rows = []
    try:
        with open(path, "r", encoding="utf-8") as fh:
            header = fh.readline().strip().split(",")
            for line in fh:
                if not line.strip():
                    continue
                vals = line.strip().split(",")
                rec = dict(zip(header, vals))
                rows.append({
                    "epoch": int(rec["epoch"]),
                    "train_loss": float(rec["train_loss"]),
                    "train_acc": float(rec["train_acc"]),
                    "val_loss": float(rec["val_loss"]),
                    "val_acc": float(rec["val_acc"]),
                })
    except Exception:
        pass
    return rows


def read_baseline_report():
    path = os.path.join(ROOT, "results/baseline", "baseline_report.txt")
    out = {"accuracy": None, "macro_f1": None, "per_class": []}
    try:
        with open(path, "r", encoding="utf-8") as fh:
            txt = fh.read()
        for line in txt.splitlines():
            s = line.strip()
            if s.startswith("Overall Accuracy"):
                out["accuracy"] = float(s.split(":")[1].strip().rstrip("%")) / 100
            elif s.startswith("Macro   F1"):
                out["macro_f1"] = float(s.split(":")[1].strip())
            parts = s.split()
            if len(parts) == 5 and "___" in parts[0]:
                out["per_class"].append({
                    "folder": parts[0],
                    "precision": float(parts[1]),
                    "recall": float(parts[2]),
                    "f1": float(parts[3]),
                    "support": int(parts[4]),
                })
    except Exception:
        pass
    return out


def count_images(splits=None):
    """
    Per-class image counts for the real corpus.

    Prefer the recorded train/val/test split sizes: a deployed copy of this app
    ships only the handful of gallery samples, so counting files on disk there
    would under-report the dataset by orders of magnitude. Fall back to counting
    files when the split record is unavailable.
    """
    if splits:
        summed = {}
        for label in CFG.CLASS_NAMES:
            n = sum(int(splits.get(part, {}).get(label, 0))
                    for part in ("Train", "Validation", "Test"))
            if n:
                summed[label] = n
        if len(summed) == len(CFG.CLASS_NAMES):
            return summed

    counts = {}
    for folder, label in CFG.DISEASE_MAP.items():
        d = os.path.join(CFG.RAW_IMAGE_DIR, folder)
        try:
            counts[label] = len([f for f in os.listdir(d)
                                 if f.lower().endswith((".jpg", ".jpeg", ".png"))])
        except Exception:
            counts[label] = 0
    return counts


_META_CACHE = {}


def build_meta():
    if _META_CACHE:
        return _META_CACHE

    stats = read_json(os.path.join(ROOT, "results/report_assets", "stats_data.json"), {}) or {}
    counts = count_images(stats.get("counts_by_split"))
    log = read_training_log()
    baseline = read_baseline_report()

    best = max(log, key=lambda r: r["val_acc"]) if log else None

    figures = {
        "results": [
            ("01_training_curves.png", "Training & validation curves",
             "Loss and accuracy per epoch across the 30-epoch fine-tuning phase."),
            ("02_confusion_matrix.png", "Confusion matrix",
             "Test-set predictions vs. ground truth for all 9 classes."),
            ("03_per_class_accuracy.png", "Per-class accuracy",
             "Accuracy broken down by disease class."),
            ("04_precision_recall_f1.png", "Precision / recall / F1",
             "Per-class precision, recall and F1 side by side."),
            ("05_roc_curves.png", "ROC curves",
             "One-vs-rest ROC curve and AUC for every class."),
            ("06_confidence_distribution.png", "Confidence distribution",
             "How confident the model is on correct vs. incorrect predictions."),
            ("08_misclassification_analysis.png", "Misclassification analysis",
             "Where the residual errors actually land."),
            ("10_overfitting_analysis.png", "Overfitting analysis",
             "Train-vs-validation gap tracked over training."),
        ],
        "dataset": [
            ("fig01_corpus_composition.png", "Corpus composition",
             "Image counts per class across the train / validation / test splits."),
            ("fig02_env_plane.png", "Environmental plane",
             "Every sample plotted in temperature × humidity space, coloured by disease."),
            ("fig03_env_marginals.png", "Environmental marginals",
             "Per-class temperature and humidity distributions."),
            ("fig04_env_separability.png", "Environmental separability",
             "Bhattacharyya distance between class pairs in environment space."),
            ("fig05_generator_fidelity.png", "Generator fidelity",
             "Sampled values vs. the literature-specified means and spreads."),
            ("fig06_sample_leaves.png", "Sample leaves",
             "Representative images drawn from each of the nine classes."),
            ("fig07_image_audit.png", "Image audit",
             "Resolution, aspect ratio and colour statistics of the corpus."),
            ("fig08_augmentation.png", "Augmentation pipeline",
             "The train-time transforms applied to a single leaf."),
        ],
        "architecture": [
            ("arch1_architecture.png", "System architecture", ""),
            ("arch3_dfd.png", "Data-flow diagram", ""),
            ("arch6_sequence.png", "Inference sequence", ""),
            ("arch5_usecase.png", "Use-case diagram", ""),
        ],
        "baseline": [
            ("baseline_confusion_matrix.png", "Baseline confusion matrix",
             "Image-only EfficientNet-B0, no environmental branch."),
            ("baseline_training_curves.png", "Baseline training curves", ""),
        ],
    }

    def exists(sub, name):
        return os.path.exists(os.path.join(ROOT, sub, name))

    figures["results"] = [f for f in figures["results"] if exists("results", f[0])]
    figures["dataset"] = [f for f in figures["dataset"] if exists("results/report_assets", f[0])]
    figures["architecture"] = [f for f in figures["architecture"]
                               if exists(os.path.join("results", "generated"), f[0])]
    figures["baseline"] = [f for f in figures["baseline"] if exists("results/baseline", f[0])]

    _META_CACHE.update({
        "classes": CFG.CLASS_NAMES,
        "pretty": PRETTY,
        "pathogen": PATHOGEN,
        "folders": {v: k for k, v in CFG.DISEASE_MAP.items()},
        "env_params": CFG.ENV_PARAMS,
        "norm": {
            "temp_mean": CFG.TEMP_MEAN, "temp_std": CFG.TEMP_STD,
            "hum_mean": CFG.HUMIDITY_MEAN, "hum_std": CFG.HUMIDITY_STD,
        },
        "hyper": {
            "backbone": CFG.CNN_BACKBONE,
            "image_size": CFG.IMAGE_SIZE,
            "batch_size": CFG.BATCH_SIZE,
            "epochs": CFG.NUM_EPOCHS,
            "lr": CFG.LEARNING_RATE,
            "weight_decay": CFG.WEIGHT_DECAY,
            "dropout": CFG.DROPOUT,
            "cnn_feat_dim": CFG.CNN_FEAT_DIM,
            "env_feat_dim": CFG.ENV_FEAT_DIM,
            "fusion_hidden": CFG.FUSION_HIDDEN,
            "seed": CFG.SEED,
            "splits": [CFG.TRAIN_RATIO, CFG.VAL_RATIO, CFG.TEST_RATIO],
        },
        "counts": counts,
        "total_images": sum(counts.values()),
        "splits": stats.get("counts_by_split", {}),
        "bhattacharyya": stats.get("bhattacharyya", {}),
        "training_log": log,
        "best_epoch": best,
        "baseline": baseline,
        "figures": figures,
    })
    return _META_CACHE


_SAMPLE_CACHE = {}


def build_samples(per_class=8):
    if _SAMPLE_CACHE:
        return _SAMPLE_CACHE
    rng = random.Random(CFG.SEED)
    out = []
    for folder, label in CFG.DISEASE_MAP.items():
        d = os.path.join(CFG.RAW_IMAGE_DIR, folder)
        try:
            files = [f for f in os.listdir(d)
                     if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        except Exception:
            continue
        files.sort()
        picks = rng.sample(files, min(per_class, len(files)))
        env = CFG.ENV_PARAMS.get(label, {"temp": (24, 3), "humidity": (60, 10)})
        for f in picks:
            out.append({
                "label": label,
                "pretty": PRETTY.get(label, label),
                "rel": f"data/raw_images/{folder}/{f}",
                "typical_temp": env["temp"][0],
                "typical_hum": env["humidity"][0],
            })
    _SAMPLE_CACHE["items"] = out
    return _SAMPLE_CACHE


# ─────────────────────────────────────────────────────────────────────────────
# HTTP handler
# ─────────────────────────────────────────────────────────────────────────────

class Handler(BaseHTTPRequestHandler):
    server_version = "PlantDiseaseDemo/1.0"

    def log_message(self, fmt, *args):        # quieter console
        if "/api/" in (self.path or "") or self.path in ("/", "/index.html"):
            sys.stderr.write("  %s %s\n" % (self.command, self.path.split("?")[0]))

    # ── helpers ──────────────────────────────────────────────────────────────

    def _send(self, code, body, ctype="application/json; charset=utf-8", extra=None):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            pass

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj), "application/json; charset=utf-8")

    def _file(self, path, cache=False):
        if not os.path.isfile(path):
            return self._send(404, "not found", "text/plain; charset=utf-8")
        ext = os.path.splitext(path)[1]
        ctype = MIME.get(ext, MIME.get(ext.lower(), "application/octet-stream"))
        with open(path, "rb") as fh:
            data = fh.read()
        extra = {"Cache-Control": "public, max-age=3600"} if cache else None
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control",
                         "public, max-age=3600" if cache else "no-store")
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            pass

    # ── routes ───────────────────────────────────────────────────────────────

    def do_GET(self):
        u = urlparse(self.path)
        p, q = u.path, parse_qs(u.query)

        if p in ("/", "/index.html"):
            ENGINE.start()
            return self._file(os.path.join(STATIC, "index.html"))

        if p.startswith("/static/"):
            name = os.path.normpath(p[len("/static/"):]).replace("\\", "/")
            if name.startswith(".."):
                return self._send(403, "nope", "text/plain")
            return self._file(os.path.join(STATIC, name), cache=False)

        if p == "/favicon.ico":
            return self._send(200, "", "image/x-icon")

        if p == "/api/health":
            return self._json({
                "state": ENGINE.state,
                "message": ENGINE.message,
                "params": ENGINE.n_params,
                "device": ENGINE.device.type if ENGINE.device else None,
                "load_seconds": round(ENGINE.t_load, 1),
            })

        if p == "/api/meta":
            return self._json(build_meta())

        if p == "/api/architecture":
            if ENGINE.state != "ready":
                ENGINE.start()
                return self._json({"error": "model_not_ready",
                                   "state": ENGINE.state}, 503)
            try:
                return self._json(ENGINE.architecture())
            except Exception as exc:
                import traceback
                traceback.print_exc()
                return self._json({"error": f"{type(exc).__name__}: {exc}"}, 500)

        if p == "/api/samples":
            return self._json(build_samples())

        if p == "/file":
            rel = unquote((q.get("p") or [""])[0]).replace("\\", "/")
            full = os.path.normpath(os.path.join(ROOT, rel))
            if not any(full.startswith(r) for r in ALLOWED_ROOTS):
                return self._send(403, "forbidden", "text/plain; charset=utf-8")
            return self._file(full, cache=True)

        return self._send(404, "not found", "text/plain; charset=utf-8")

    def do_POST(self):
        u = urlparse(self.path)
        if u.path != "/api/predict":
            return self._send(404, "not found", "text/plain; charset=utf-8")

        try:
            n = int(self.headers.get("Content-Length") or 0)
            if n > MAX_UPLOAD_BYTES:
                # Drain a bounded amount first: replying while the client is
                # still uploading resets the connection, so the browser would
                # report a network failure instead of showing this message.
                left = min(n, MAX_UPLOAD_BYTES + (1024 * 1024))
                while left > 0:
                    chunk = self.rfile.read(min(65536, left))
                    if not chunk:
                        break
                    left -= len(chunk)
                self.close_connection = True
                return self._json(
                    {"error": f"image too large (limit "
                              f"{MAX_UPLOAD_BYTES // (1024 * 1024)} MB)"}, 413)
            payload = json.loads(self.rfile.read(n) or b"{}")
        except Exception as exc:
            return self._json({"error": f"bad request: {exc}"}, 400)

        if ENGINE.state != "ready":
            ENGINE.start()
            return self._json({"error": "model_not_ready",
                               "state": ENGINE.state,
                               "message": ENGINE.message}, 503)

        try:
            from PIL import Image
            if payload.get("data_url"):
                du = payload["data_url"]
                if not du.startswith("data:") or "," not in du:
                    return self._json({"error": "expected a base64 data: URL"}, 400)
                raw = base64.b64decode(du.split(",", 1)[1])
                if not raw:
                    return self._json({"error": "uploaded image was empty"}, 400)
                img = Image.open(io.BytesIO(raw)).convert("RGB")
                source = "upload"
            elif payload.get("rel"):
                rel = payload["rel"].replace("\\", "/")
                full = os.path.normpath(os.path.join(ROOT, rel))
                if not any(full.startswith(r) for r in ALLOWED_ROOTS):
                    return self._json({"error": "forbidden path"}, 403)
                img = Image.open(full).convert("RGB")
                source = rel
            else:
                return self._json({"error": "no image supplied"}, 400)

            temp = float(payload.get("temperature", 24.0))
            hum = float(payload.get("humidity", 70.0))
            use_env = payload.get("use_env", True)
            t0 = time.time()
            res = ENGINE.predict(img, temp, hum,
                                 sweep=bool(payload.get("sweep", True)),
                                 use_env=bool(use_env))
            res["total_ms"] = round((time.time() - t0) * 1000, 1)
            res["source"] = source
            res["input"] = {"temperature": temp, "humidity": hum}
            return self._json(res)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            return self._json({"error": f"{type(exc).__name__}: {exc}"}, 500)


def main():
    # Windows consoles default to cp1252 and choke on non-ASCII output.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    url = f"http://{HOST}:{PORT}"
    print("")
    print("  " + "=" * 60)
    print("    Multimodal Plant Disease Detection -- interactive demo")
    print("    A project by Adhithyaa Paramasivam")
    print("  " + "=" * 60)
    print(f"    Open:  {url}")
    print( "    Stop:  press Ctrl+C in this window")
    print("  " + "=" * 60)
    print("")
    ENGINE.start()   # warm the model up while the browser is opening

    try:
        httpd = ThreadingHTTPServer((HOST, PORT), Handler)
    except OSError as exc:
        print(f"  [X] Could not bind port {PORT}: {exc}")
        print(f"      Another copy of the demo may already be running -- open {url}")
        print(f"      or set a different port:  set PDD_PORT=7861")
        return

    if os.environ.get("PDD_NO_BROWSER") != "1":
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n  shutting down…")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
