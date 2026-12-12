"""
Definizione delle architetture confrontate nella Traccia D:
- CNN: ResNet50 con adattatore monocanale e Transfer Learning;
- Vision Transformer: ViT-B/16 (`timm`) con interpolazione degli embedding posizionali 2D e LLRD;
- Funzione di costo: Focal Loss.
"""

from __future__ import annotations

import math
from typing import Any

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models


class AdattatoreCanali(nn.Module):
    """Replica un tensore monocanale [B, 1, H, W] su 3 canali [B, 3, H, W] per ResNet50."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.expand(-1, 3, -1, -1).contiguous()


def _disable_inplace_relu(module: nn.Module) -> None:
    """Disattiva inplace=True nei moduli ReLU per compatibilità con gli hook di Grad-CAM e SHAP."""
    for m in module.modules():
        if isinstance(m, nn.ReLU):
            m.inplace = False


def apply_transfer_learning_strategy(
    resnet_backbone: nn.Module,
    strategy: str = "progressive_unfreezing",
) -> None:
    """Configura i parametri addestrabili di ResNet50 secondo la strategia di Transfer Learning scelta."""
    strategy = strategy.lower().strip()
    if strategy == "feature_extraction":
        for name, param in resnet_backbone.named_parameters():
            param.requires_grad = name.startswith("fc.")
    elif strategy == "progressive_unfreezing":
        for name, param in resnet_backbone.named_parameters():
            param.requires_grad = any(
                name.startswith(prefix) for prefix in ("layer3.", "layer4.", "fc.")
            )
    elif strategy == "full_finetuning":
        for param in resnet_backbone.parameters():
            param.requires_grad = True
    else:
        raise ValueError(f"Strategia non supportata: {strategy}")


def build_resnet50(
    n_classi: int = 2,
    pretrained: bool = True,
    transfer_strategy: str = "progressive_unfreezing",
    dropout_p: float = 0.2,
) -> nn.Sequential:
    """Istanzia ResNet50 preceduta da AdattatoreCanali e con testa di classificazione binaria."""
    if pretrained:
        try:
            backbone = tv_models.resnet50(weights=tv_models.ResNet50_Weights.IMAGENET1K_V2)
        except Exception:
            backbone = tv_models.resnet50(weights=None)
    else:
        backbone = tv_models.resnet50(weights=None)

    _disable_inplace_relu(backbone)

    in_features = backbone.fc.in_features
    if dropout_p > 0.0:
        backbone.fc = nn.Sequential(
            nn.Dropout(p=dropout_p),
            nn.Linear(in_features, n_classi),
        )
    else:
        backbone.fc = nn.Linear(in_features, n_classi)

    apply_transfer_learning_strategy(backbone, strategy=transfer_strategy)
    return nn.Sequential(AdattatoreCanali(), backbone)


def build_vit_b16(
    img_size: int = 64,
    n_classi: int = 2,
    pretrained: bool = True,
    in_chans: int = 1,
    drop_rate: float = 0.1,
) -> nn.Module:
    """Istanzia il Vision Transformer ViT-B/16 tramite libreria `timm`."""
    if pretrained:
        try:
            model = timm.create_model(
                "vit_base_patch16_224",
                pretrained=True,
                num_classes=n_classi,
                in_chans=in_chans,
                img_size=img_size,
                drop_rate=drop_rate,
            )
            for name, param in model.named_parameters():
                if any(name.startswith(f"blocks.{b}.") for b in range(1, 8)):
                    param.requires_grad = False
            return model
        except Exception:
            pass

    return timm.create_model(
        "vit_base_patch16_224",
        pretrained=False,
        num_classes=n_classi,
        in_chans=in_chans,
        img_size=img_size,
        drop_rate=drop_rate,
    )


def set_vit_resolution(model_vit: nn.Module, new_img_size: int) -> None:
    """Interpola bicubicamente la griglia 2D degli embedding posizionali del ViT alla nuova risoluzione."""
    if not hasattr(model_vit, "patch_embed") or not hasattr(model_vit, "pos_embed"):
        return

    patch_size = model_vit.patch_embed.patch_size
    p_h = patch_size[0] if isinstance(patch_size, (tuple, list)) else int(patch_size)
    new_grid = new_img_size // p_h

    pos_embed: torch.Tensor = model_vit.pos_embed.data
    n_prefix = getattr(model_vit, "num_prefix_tokens", 1)
    prefix_tokens = pos_embed[:, :n_prefix, :]
    patch_tokens = pos_embed[:, n_prefix:, :]

    old_grid = int(math.isqrt(patch_tokens.shape[1]))
    if old_grid == new_grid:
        model_vit.patch_embed.img_size = (new_img_size, new_img_size)
        model_vit.patch_embed.grid_size = (new_grid, new_grid)
        model_vit.patch_embed.num_patches = new_grid * new_grid
        return

    embed_dim = patch_tokens.shape[2]
    patch_tokens_2d = patch_tokens.reshape(1, old_grid, old_grid, embed_dim).permute(0, 3, 1, 2)
    resized_2d = F.interpolate(
        patch_tokens_2d, size=(new_grid, new_grid), mode="bicubic", align_corners=False
    )
    new_patch_tokens = resized_2d.permute(0, 2, 3, 1).reshape(1, new_grid * new_grid, embed_dim)

    model_vit.pos_embed = nn.Parameter(torch.cat([prefix_tokens, new_patch_tokens], dim=1))
    model_vit.patch_embed.img_size = (new_img_size, new_img_size)
    model_vit.patch_embed.grid_size = (new_grid, new_grid)
    model_vit.patch_embed.num_patches = new_grid * new_grid


def build_llrd_param_groups(
    modello_vit: nn.Module,
    lr_base: float = 3e-4,
    weight_decay: float = 1e-4,
    decay: float = 0.88,
) -> list[dict[str, Any]]:
    """Costruisce i gruppi di parametri per il Layer-wise Learning Rate Decay (LLRD) sul ViT."""
    gruppi: list[dict[str, Any]] = []
    parametri_nominati = [(n, p) for n, p in modello_vit.named_parameters() if p.requires_grad]

    max_block_idx = 0
    for nome, _ in parametri_nominati:
        parts = nome.split(".")
        for i, tok in enumerate(parts):
            if tok in ("blocks", "layers") and i + 1 < len(parts) and parts[i + 1].isdigit():
                max_block_idx = max(max_block_idx, int(parts[i + 1]))

    n_layer = max_block_idx + 2

    for nome, param in parametri_nominati:
        if "patch_embed" in nome or "pos_embed" in nome or "cls_token" in nome:
            profondita = 0
        elif "head" in nome or "fc_norm" in nome or nome.startswith("norm."):
            profondita = n_layer
        else:
            profondita = 1
            parts = nome.split(".")
            for i, tok in enumerate(parts):
                if tok in ("blocks", "layers") and i + 1 < len(parts) and parts[i + 1].isdigit():
                    profondita = int(parts[i + 1]) + 1
                    break

        lr_layer = float(lr_base * (decay ** (n_layer - profondita)))
        wd = 0.0 if (param.ndim <= 1 or nome.endswith(".bias")) else weight_decay
        gruppi.append(
            {
                "params": [param],
                "lr": lr_layer,
                "weight_decay": wd,
                "layer_depth": profondita,
            }
        )

    return gruppi


class FocalLoss(nn.Module):
    """Funzione di costo Focal Loss: FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)."""

    def __init__(self, gamma: float = 2.0, alpha: float = 0.50) -> None:
        super().__init__()
        self.gamma = float(gamma)
        self.alpha = float(alpha)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, target, reduction="none")
        pt = torch.exp(-ce)
        alpha_t = torch.where(target == 1, self.alpha, 1.0 - self.alpha)
        return (alpha_t * ((1.0 - pt) ** self.gamma) * ce).mean()


def count_model_parameters(model: nn.Module) -> dict[str, int]:
    """Conta i parametri totali e addestrabili di un modulo PyTorch."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total_params": int(total), "trainable_params": int(trainable)}
