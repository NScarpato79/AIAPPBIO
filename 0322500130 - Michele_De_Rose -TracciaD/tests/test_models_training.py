"""Test unitari sulle architetture ResNet50 e ViT-B/16, LLRD, Focal Loss e training."""

from __future__ import annotations

from monai.data import DataLoader as MONAIDataLoader
import numpy as np
import torch

from medimaging.config import PipelineConfig
from medimaging.data import DatasetImagingBiomedico, build_monai_transforms
from medimaging.models import (
    FocalLoss,
    build_llrd_param_groups,
    build_resnet50,
    build_vit_b16,
    set_vit_resolution,
)
from medimaging.training import evaluate_model_on_set, train_cnn_model


def test_resnet50_and_focal_loss_forward() -> None:
    model = build_resnet50(n_classi=2, pretrained=False, transfer_strategy="progressive_unfreezing")
    x = torch.rand(4, 1, 64, 64)
    y = torch.tensor([0, 1, 0, 1], dtype=torch.long)
    logits = model(x)
    assert logits.shape == (4, 2)

    loss = FocalLoss(gamma=2.0, alpha=0.5)(logits, y)
    assert torch.isfinite(loss) and float(loss.item()) > 0.0


def test_vit_b16_positional_interpolation_and_llrd() -> None:
    vit = build_vit_b16(img_size=64, n_classi=2, pretrained=False, in_chans=1)
    set_vit_resolution(vit, 48)
    out_48 = vit(torch.rand(2, 1, 48, 48))
    assert out_48.shape == (2, 2)

    set_vit_resolution(vit, 64)
    out_64 = vit(torch.rand(2, 1, 64, 64))
    assert out_64.shape == (2, 2)

    groups = build_llrd_param_groups(vit, lr_base=3e-4, decay=0.88)
    assert len(groups) > 0
    lrs = [g["lr"] for g in groups]
    assert min(lrs) < max(lrs)


def test_short_training_and_evaluation_cycle() -> None:
    rng = np.random.default_rng(42)
    imgs = rng.uniform(0.0, 1.0, size=(24, 1, 64, 64)).astype(np.float32)
    lbls = np.array([0, 1] * 12, dtype=np.int64)
    tf_train, tf_val = build_monai_transforms(img_size=64)

    dl_tr = MONAIDataLoader(DatasetImagingBiomedico(imgs[:16], lbls[:16], tf_train), batch_size=8)
    dl_va = MONAIDataLoader(DatasetImagingBiomedico(imgs[16:], lbls[16:], tf_val), batch_size=8)

    cfg = PipelineConfig(resnet_pretrained=False, resnet_epochs=1, bootstrap_iterations=20)
    model = build_resnet50(n_classi=2, pretrained=False, transfer_strategy="feature_extraction")
    device = torch.device("cpu")

    info = train_cnn_model(model, dl_tr, dl_va, cfg=cfg, device=device)
    assert info["epochs_completed"] == 1

    ev = evaluate_model_on_set(model, dl_va, device=device, n_bootstrap=20, seed=42)
    assert 0.0 <= ev["auroc"] <= 1.0
    assert ev["n_samples"] == 8
