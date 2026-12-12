"""Configurazione centralizzata della pipeline di imaging biomedico (Traccia D)."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class PipelineConfig:
    """Iperparametri e costanti operative della pipeline."""

    seed: int = 42
    software_version: str = "1.0.0"

    # Benchmark clinico reale MedMNIST (PneumoniaMNIST)
    max_samples: int = 600
    img_size: int = 64
    vit_progressive_sizes: tuple[int, ...] = (48, 64)

    # Suddivisione stratificata per paziente (70% train, 15% val, 15% test)
    batch_size: int = 32
    num_workers: int = 0

    # CNN: ResNet50 con Transfer Learning
    resnet_pretrained: bool = True
    resnet_transfer_strategy: str = "progressive_unfreezing"
    resnet_epochs: int = 6
    resnet_lr: float = 4e-4
    resnet_weight_decay: float = 1e-4

    # Vision Transformer: ViT-B/16 con LLRD e Progressive Resizing
    vit_pretrained: bool = True
    vit_epochs_per_stage: int = 3
    vit_lr: float = 3e-4
    vit_weight_decay: float = 1e-4
    vit_llrd_decay: float = 0.88
    vit_grad_clip: float = 1.0

    # Funzione di costo Focal Loss ed Early Stopping
    focal_gamma: float = 2.0
    focal_alpha: float = 0.50
    early_stopping_patience: int = 4

    # Valutazione, calibrazione e spiegabilità (Grad-CAM, SHAP, LIME)
    decision_threshold: float = 0.50
    calibration_bins: int = 10
    bootstrap_iterations: int = 400
    n_explain_samples: int = 3
    shap_background_samples: int = 10
    lime_num_samples: int = 80

    # Pseudonimizzazione GDPR (HMAC-SHA256 con chiave separata)
    gdpr_salt_env_var: str = "MEDIMAGING_SALT"
    default_gdpr_salt: str = "chiave-segreta-separata-gdpr-2026"

    def get_secret_key(self) -> bytes:
        raw = os.environ.get(self.gdpr_salt_env_var, self.default_gdpr_salt)
        return raw.encode("utf-8")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["vit_progressive_sizes"] = list(self.vit_progressive_sizes)
        return d
