# train.py
"""
Training pipeline for the Multimodal Plant Disease Detection Model.

Features:
  • Two-phase training: frozen backbone → full fine-tune
  • Cosine annealing LR scheduler
  • Class-weighted cross-entropy loss
  • Early stopping
  • Best model checkpointing
  • Per-epoch CSV logging

Usage:
    python train.py
"""

import os
import time
import csv
import copy

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from config import (
    MODEL_DIR, RESULTS_DIR,
    NUM_EPOCHS, LEARNING_RATE, WEIGHT_DECAY,
    BATCH_SIZE, SEED, CNN_BACKBONE,
)
from dataloader import get_dataloaders
from model import PlantDiseaseModel

# ── Reproducibility ───────────────────────────────────────────────────────────
torch.manual_seed(SEED)
torch.backends.cudnn.deterministic = True

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[Train] Using device: {DEVICE}")


# ── Helpers ───────────────────────────────────────────────────────────────────

def _run_epoch(model, loader, criterion, optimizer, phase: str):
    """Run one epoch. Returns (avg_loss, accuracy)."""
    is_train = (phase == "train")
    model.train() if is_train else model.eval()

    running_loss   = 0.0
    correct        = 0
    total          = 0

    with torch.set_grad_enabled(is_train):
        for images, env, labels in tqdm(loader, desc=f"  {phase}", leave=False):
            images = images.to(DEVICE, non_blocking=True)
            env    = env.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)

            logits = model(images, env)
            loss   = criterion(logits, labels)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()

            running_loss += loss.item() * images.size(0)
            preds  = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total   += images.size(0)

    avg_loss = running_loss / total
    accuracy = correct / total
    return avg_loss, accuracy


class EarlyStopping:
    def __init__(self, patience: int = 7, min_delta: float = 1e-4):
        self.patience   = patience
        self.min_delta  = min_delta
        self.best_score = None
        self.counter    = 0
        self.stop       = False

    def __call__(self, val_loss: float) -> bool:
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
        elif score < self.best_score + self.min_delta:
            self.counter += 1
            print(f"    EarlyStopping counter: {self.counter}/{self.patience}")
            if self.counter >= self.patience:
                self.stop = True
        else:
            self.best_score = score
            self.counter    = 0
        return self.stop


# ── Main training loop ────────────────────────────────────────────────────────

def train():
    # Data
    train_loader, val_loader, test_loader, class_weights = get_dataloaders(
        batch_size=BATCH_SIZE, num_workers=0
    )
    class_weights = class_weights.to(DEVICE)

    # Model
    model = PlantDiseaseModel(backbone=CNN_BACKBONE).to(DEVICE)

    # Loss
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)

    # ── Phase 1: Frozen backbone (warm-up head only) ──────────────────────
    print("\n[Phase 1] Training head only (backbone frozen) — 5 epochs")
    model.freeze_backbone()
    optimizer_warmup = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LEARNING_RATE * 5, weight_decay=WEIGHT_DECAY
    )
    for epoch in range(1, 6):
        t_loss, t_acc = _run_epoch(model, train_loader, criterion, optimizer_warmup, "train")
        v_loss, v_acc = _run_epoch(model, val_loader,   criterion, None,             "val")
        print(f"  Epoch {epoch:02d} | "
              f"Train Loss {t_loss:.4f} Acc {t_acc:.4f} | "
              f"Val Loss {v_loss:.4f} Acc {v_acc:.4f}")

    # ── Phase 2: Full fine-tune ────────────────────────────────────────────
    print(f"\n[Phase 2] Full fine-tune — {NUM_EPOCHS} epochs")
    model.unfreeze_backbone()
    param_groups = model.parameter_groups(
        lr_backbone=LEARNING_RATE / 10,
        lr_head=LEARNING_RATE,
    )
    optimizer  = AdamW(param_groups, weight_decay=WEIGHT_DECAY)
    scheduler  = CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS, eta_min=1e-7)
    early_stop = EarlyStopping(patience=7)

    best_val_acc  = 0.0
    best_weights  = None
    log_path      = os.path.join(RESULTS_DIR, "training_log.csv")

    with open(log_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "lr"])

    for epoch in range(1, NUM_EPOCHS + 1):
        t0 = time.time()
        t_loss, t_acc = _run_epoch(model, train_loader, criterion, optimizer, "train")
        v_loss, v_acc = _run_epoch(model, val_loader,   criterion, None,      "val")
        scheduler.step()

        elapsed = time.time() - t0
        current_lr = scheduler.get_last_lr()[0]

        print(f"Epoch {epoch:03d}/{NUM_EPOCHS} | "
              f"Train Loss {t_loss:.4f} Acc {t_acc:.4f} | "
              f"Val Loss {v_loss:.4f} Acc {v_acc:.4f} | "
              f"LR {current_lr:.2e} | {elapsed:.1f}s")

        # Log
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, t_loss, t_acc, v_loss, v_acc, current_lr])

        # Checkpoint best
        if v_acc > best_val_acc:
            best_val_acc = v_acc
            best_weights = copy.deepcopy(model.state_dict())
            ckpt_path = os.path.join(MODEL_DIR, "best_model.pth")
            torch.save({
                "epoch":      epoch,
                "state_dict": best_weights,
                "val_acc":    best_val_acc,
                "val_loss":   v_loss,
            }, ckpt_path)
            print(f"  ✅  New best val acc: {best_val_acc:.4f} → saved to {ckpt_path}")

        if early_stop(v_loss):
            print(f"  Early stopping triggered at epoch {epoch}.")
            break

    # ── Test evaluation ────────────────────────────────────────────────────
    print("\n[Evaluate] Loading best model for test evaluation …")
    model.load_state_dict(best_weights)
    test_loss, test_acc = _run_epoch(model, test_loader, criterion, None, "val")
    print(f"\n{'='*50}")
    print(f"  Test Loss : {test_loss:.4f}")
    print(f"  Test Acc  : {test_acc:.4f}")
    print(f"{'='*50}")

    return model, test_loader


if __name__ == "__main__":
    train()
