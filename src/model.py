# model.py
"""
Multimodal Plant Disease Detection Model
=========================================
Architecture:
  ┌─────────────────────┐   ┌─────────────────────┐
  │  Image Branch (CNN) │   │  Env Branch (MLP)   │
  │  EfficientNet-B0    │   │  FC(2→64→32)        │
  │  → Linear(512)      │   │  → 32-d embedding   │
  └────────┬────────────┘   └──────────┬──────────┘
           │                           │
           └──────── concat ───────────┘
                         │
                   Fusion Head
                  FC(544 → 256 → NUM_CLASSES)
"""

import torch
import torch.nn as nn
import torchvision.models as tvm

from config import (
    NUM_CLASSES, CNN_BACKBONE,
    CNN_FEAT_DIM, ENV_FEAT_DIM, FUSION_HIDDEN, DROPOUT,
)


# ── CNN Image Branch ─────────────────────────────────────────────────────────

class ImageBranch(nn.Module):
    """
    Pretrained CNN backbone with a projection head.
    Supports: 'efficientnet_b0', 'resnet50'
    """

    def __init__(self, backbone: str = CNN_BACKBONE, feat_dim: int = CNN_FEAT_DIM):
        super().__init__()

        if backbone == "efficientnet_b0":
            base = tvm.efficientnet_b0(weights=tvm.EfficientNet_B0_Weights.IMAGENET1K_V1)
            in_features = base.classifier[1].in_features
            base.classifier = nn.Identity()

        elif backbone == "resnet50":
            base = tvm.resnet50(weights=tvm.ResNet50_Weights.IMAGENET1K_V2)
            in_features = base.fc.in_features
            base.fc = nn.Identity()

        else:
            raise ValueError(f"Unsupported backbone: {backbone}. Choose 'efficientnet_b0' or 'resnet50'.")

        self.backbone = base

        # Projection: raw backbone features → fixed feat_dim
        self.projection = nn.Sequential(
            nn.Linear(in_features, feat_dim),
            nn.BatchNorm1d(feat_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(DROPOUT),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        return self.projection(features)


# ── Environmental Branch ─────────────────────────────────────────────────────

class EnvBranch(nn.Module):
    """
    Small MLP for [temperature, humidity] → environmental embedding.
    """

    def __init__(self, in_dim: int = 2, out_dim: int = ENV_FEAT_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Dropout(DROPOUT / 2),

            nn.Linear(64, out_dim),
            nn.BatchNorm1d(out_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ── Fusion Head ──────────────────────────────────────────────────────────────

class FusionHead(nn.Module):
    """
    Concatenates CNN and env features, then classifies.
    Input dim = CNN_FEAT_DIM + ENV_FEAT_DIM
    """

    def __init__(self,
                 img_dim: int  = CNN_FEAT_DIM,
                 env_dim: int  = ENV_FEAT_DIM,
                 hidden: int   = FUSION_HIDDEN,
                 n_classes: int = NUM_CLASSES):
        super().__init__()
        fused_dim = img_dim + env_dim

        self.net = nn.Sequential(
            nn.Linear(fused_dim, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(DROPOUT),

            nn.Linear(hidden, hidden // 2),
            nn.BatchNorm1d(hidden // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(DROPOUT / 2),

            nn.Linear(hidden // 2, n_classes),
        )

    def forward(self, img_feat: torch.Tensor, env_feat: torch.Tensor) -> torch.Tensor:
        fused = torch.cat([img_feat, env_feat], dim=1)
        return self.net(fused)


# ── Full Multimodal Model ─────────────────────────────────────────────────────

class PlantDiseaseModel(nn.Module):
    """
    End-to-end multimodal model.

    Forward:
        images : [B, 3, H, W]
        env    : [B, 2]        (normalised temp, humidity)
    Returns:
        logits : [B, NUM_CLASSES]
    """

    def __init__(self,
                 backbone:   str = CNN_BACKBONE,
                 feat_dim:   int = CNN_FEAT_DIM,
                 env_dim:    int = ENV_FEAT_DIM,
                 fusion_dim: int = FUSION_HIDDEN,
                 n_classes:  int = NUM_CLASSES):
        super().__init__()
        self.image_branch = ImageBranch(backbone=backbone, feat_dim=feat_dim)
        self.env_branch   = EnvBranch(in_dim=2, out_dim=env_dim)
        self.fusion_head  = FusionHead(img_dim=feat_dim, env_dim=env_dim,
                                       hidden=fusion_dim, n_classes=n_classes)

    def forward(self, images: torch.Tensor, env: torch.Tensor) -> torch.Tensor:
        img_feat = self.image_branch(images)
        env_feat = self.env_branch(env)
        logits   = self.fusion_head(img_feat, env_feat)
        return logits

    # ── Convenience: freeze / unfreeze backbone ───────────────────────────
    def freeze_backbone(self):
        for p in self.image_branch.backbone.parameters():
            p.requires_grad = False

    def unfreeze_backbone(self):
        for p in self.image_branch.backbone.parameters():
            p.requires_grad = True

    def parameter_groups(self, lr_backbone: float = 1e-5, lr_head: float = 1e-4):
        """
        Return param groups with different LRs for backbone vs. head.
        Pass this list directly to the optimizer.
        """
        backbone_params = list(self.image_branch.backbone.parameters())
        head_params     = (
            list(self.image_branch.projection.parameters()) +
            list(self.env_branch.parameters()) +
            list(self.fusion_head.parameters())
        )
        return [
            {"params": backbone_params, "lr": lr_backbone},
            {"params": head_params,     "lr": lr_head},
        ]


# ── Quick sanity check ────────────────────────────────────────────────────────
if __name__ == "__main__":
    model = PlantDiseaseModel()
    total  = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total params    : {total:,}")
    print(f"Trainable params: {trainable:,}")

    dummy_img = torch.randn(4, 3, 224, 224)
    dummy_env = torch.randn(4, 2)
    out = model(dummy_img, dummy_env)
    print(f"Output shape    : {out.shape}")   # [4, NUM_CLASSES]
