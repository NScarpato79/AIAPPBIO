"""
Cicli di addestramento e valutazione su Test Set per ResNet50 e ViT-B/16.
"""

from __future__ import annotations

import copy
import time
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
import torch
import torch.nn as nn

from monai.data import DataLoader as MONAIDataLoader

from .config import PipelineConfig
from .data import DatasetImagingBiomedico, build_monai_transforms
from .models import (
    FocalLoss,
    build_llrd_param_groups,
    count_model_parameters,
    set_vit_resolution,
)


def _compute_validation_auc_and_loss(
    model: nn.Module,
    dataloader: MONAIDataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Calcola loss media e AUROC sul DataLoader fornito."""
    model.eval()
    total_loss = 0.0
    n_samples = 0
    y_true_list: list[np.ndarray] = []
    y_prob_list: list[np.ndarray] = []

    with torch.no_grad():
        for x_batch, y_batch in dataloader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            logits = model(x_batch)
            loss = criterion(logits, y_batch)
            probs = torch.softmax(logits, dim=1)[:, 1]

            bs = int(x_batch.size(0))
            total_loss += float(loss.item()) * bs
            n_samples += bs
            y_true_list.append(y_batch.cpu().numpy())
            y_prob_list.append(probs.cpu().numpy())

    y_true = np.concatenate(y_true_list, axis=0)
    y_prob = np.concatenate(y_prob_list, axis=0)
    mean_loss = total_loss / max(1, n_samples)
    auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.5
    return mean_loss, auc, y_true, y_prob


def train_cnn_model(
    model: nn.Module,
    dl_train: MONAIDataLoader,
    dl_val: MONAIDataLoader,
    cfg: PipelineConfig,
    device: torch.device,
) -> dict[str, Any]:
    """Addestra ResNet50 con AdamW, CosineAnnealingLR, Focal Loss ed Early Stopping su AUROC."""
    model = model.to(device)
    criterion = FocalLoss(gamma=cfg.focal_gamma, alpha=cfg.focal_alpha)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=cfg.resnet_lr,
        weight_decay=cfg.resnet_weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, cfg.resnet_epochs), eta_min=1e-6
    )

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history: dict[str, list[float]] = {
        "epoch": [],
        "train_loss": [],
        "val_loss": [],
        "val_auc": [],
        "lr": [],
    }

    best_auc = -1.0
    best_state = copy.deepcopy(model.state_dict())
    epochs_without_improvement = 0
    t_start = time.perf_counter()

    for epoch in range(cfg.resnet_epochs):
        model.train()
        epoch_loss = 0.0
        n_seen = 0

        for x_batch, y_batch in dl_train:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(x_batch)
                loss = criterion(logits, y_batch)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            bs = int(x_batch.size(0))
            epoch_loss += float(loss.item()) * bs
            n_seen += bs

        scheduler.step()
        train_loss = epoch_loss / max(1, n_seen)
        val_loss, val_auc, _, _ = _compute_validation_auc_and_loss(model, dl_val, criterion, device)

        history["epoch"].append(epoch + 1)
        history["train_loss"].append(float(np.round(train_loss, 5)))
        history["val_loss"].append(float(np.round(val_loss, 5)))
        history["val_auc"].append(float(np.round(val_auc, 5)))
        history["lr"].append(float(optimizer.param_groups[0]["lr"]))

        if val_auc > best_auc + 1e-4:
            best_auc = val_auc
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= cfg.early_stopping_patience:
                break

    model.load_state_dict(best_state)
    training_time_s = float(time.perf_counter() - t_start)

    return {
        "history": history,
        "best_val_auc": float(np.round(best_auc, 4)),
        "training_time_s": float(np.round(training_time_s, 3)),
        "epochs_completed": len(history["epoch"]),
    }


def train_vit_progressive(
    model_vit: nn.Module,
    train_images: np.ndarray,
    train_labels: np.ndarray,
    val_images: np.ndarray,
    val_labels: np.ndarray,
    cfg: PipelineConfig,
    device: torch.device,
) -> dict[str, Any]:
    """Addestra il Vision Transformer ViT-B/16 con LLRD, Progressive Resizing e Gradient Clipping."""
    model_vit = model_vit.to(device)
    criterion = FocalLoss(gamma=cfg.focal_gamma, alpha=cfg.focal_alpha)

    llrd_groups = build_llrd_param_groups(
        model_vit,
        lr_base=cfg.vit_lr,
        weight_decay=cfg.vit_weight_decay,
        decay=cfg.vit_llrd_decay,
    )
    optimizer = torch.optim.AdamW(llrd_groups)
    total_epochs = cfg.vit_epochs_per_stage * len(cfg.vit_progressive_sizes)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, total_epochs), eta_min=1e-6
    )

    history: dict[str, list[Any]] = {
        "epoch": [],
        "resolution": [],
        "train_loss": [],
        "val_loss": [],
        "val_auc": [],
    }

    best_auc = -1.0
    best_state: dict[str, Any] | None = None
    global_epoch = 0
    t_start = time.perf_counter()

    for res in cfg.vit_progressive_sizes:
        set_vit_resolution(model_vit, int(res))
        tf_train, tf_val = build_monai_transforms(img_size=int(res))

        ds_tr_res = DatasetImagingBiomedico(train_images, train_labels, transform=tf_train)
        ds_va_res = DatasetImagingBiomedico(val_images, val_labels, transform=tf_val)

        gen = torch.Generator()
        gen.manual_seed(cfg.seed + int(res))
        dl_tr_res = MONAIDataLoader(
            ds_tr_res, batch_size=cfg.batch_size, shuffle=True, generator=gen
        )
        dl_va_res = MONAIDataLoader(ds_va_res, batch_size=cfg.batch_size, shuffle=False)

        for _ in range(cfg.vit_epochs_per_stage):
            global_epoch += 1
            model_vit.train()
            epoch_loss = 0.0
            n_seen = 0

            for x_batch, y_batch in dl_tr_res:
                x_batch = x_batch.to(device)
                y_batch = y_batch.to(device)
                optimizer.zero_grad(set_to_none=True)

                logits = model_vit(x_batch)
                loss = criterion(logits, y_batch)
                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model_vit.parameters(), max_norm=cfg.vit_grad_clip
                )
                optimizer.step()

                bs = int(x_batch.size(0))
                epoch_loss += float(loss.item()) * bs
                n_seen += bs

            scheduler.step()
            train_loss = epoch_loss / max(1, n_seen)
            val_loss, val_auc, _, _ = _compute_validation_auc_and_loss(
                model_vit, dl_va_res, criterion, device
            )

            history["epoch"].append(global_epoch)
            history["resolution"].append(int(res))
            history["train_loss"].append(float(np.round(train_loss, 5)))
            history["val_loss"].append(float(np.round(val_loss, 5)))
            history["val_auc"].append(float(np.round(val_auc, 5)))

            if int(res) == int(cfg.img_size) and val_auc >= best_auc:
                best_auc = val_auc
                best_state = copy.deepcopy(model_vit.state_dict())

    set_vit_resolution(model_vit, cfg.img_size)
    if best_state is not None:
        model_vit.load_state_dict(best_state)

    training_time_s = float(time.perf_counter() - t_start)
    return {
        "history": history,
        "best_val_auc": float(np.round(best_auc, 4)),
        "n_llrd_groups": len(llrd_groups),
        "training_time_s": float(np.round(training_time_s, 3)),
        "epochs_completed": global_epoch,
    }


def compute_bootstrap_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_iterations: int = 400,
    seed: int = 42,
) -> dict[str, tuple[float, float]]:
    """Calcola gli intervalli di confidenza Bootstrap al 95% per AUROC, AUPRC e Brier Score."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    aurocs: list[float] = []
    auprcs: list[float] = []
    briers: list[float] = []

    for _ in range(n_iterations):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        yp = y_prob[idx]
        if len(np.unique(yt)) < 2:
            continue
        aurocs.append(float(roc_auc_score(yt, yp)))
        auprcs.append(float(average_precision_score(yt, yp)))
        briers.append(float(brier_score_loss(yt, yp)))

    if not aurocs:
        return {
            "auroc_ci95": (0.5, 0.5),
            "auprc_ci95": (0.5, 0.5),
            "brier_ci95": (0.25, 0.25),
        }

    return {
        "auroc_ci95": (
            float(np.round(np.percentile(aurocs, 2.5), 4)),
            float(np.round(np.percentile(aurocs, 97.5), 4)),
        ),
        "auprc_ci95": (
            float(np.round(np.percentile(auprcs, 2.5), 4)),
            float(np.round(np.percentile(auprcs, 97.5), 4)),
        ),
        "brier_ci95": (
            float(np.round(np.percentile(briers, 2.5), 4)),
            float(np.round(np.percentile(briers, 97.5), 4)),
        ),
    }


def evaluate_model_on_set(
    model: nn.Module,
    dataloader: MONAIDataLoader,
    device: torch.device,
    threshold: float = 0.5,
    n_bootstrap: int = 400,
    seed: int = 42,
) -> dict[str, Any]:
    """Valuta un modello su un DataLoader restituendo metriche discriminative e tempi di inferenza."""
    model = model.to(device)
    model.eval()

    y_true_list: list[np.ndarray] = []
    y_prob_list: list[np.ndarray] = []

    t0 = time.perf_counter()
    with torch.no_grad():
        for x_batch, y_batch in dataloader:
            x_batch = x_batch.to(device)
            logits = model(x_batch)
            probs = torch.softmax(logits, dim=1)[:, 1]
            y_true_list.append(y_batch.numpy())
            y_prob_list.append(probs.cpu().numpy())
    inference_time_s = float(time.perf_counter() - t0)

    y_true = np.concatenate(y_true_list, axis=0)
    y_prob = np.concatenate(y_prob_list, axis=0)
    y_pred = (y_prob >= threshold).astype(np.int64)

    auroc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.5
    auprc = float(average_precision_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.5
    brier = float(brier_score_loss(y_true, y_prob))
    acc = float(accuracy_score(y_true, y_pred))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())

    sensitivity = float(tp / max(1, tp + fn))
    specificity = float(tn / max(1, tn + fp))
    ppv = float(tp / max(1, tp + fp))
    npv = float(tn / max(1, tn + fn))
    youden_j = float(sensitivity + specificity - 1.0)

    fpr_arr, tpr_arr, _ = roc_curve(y_true, y_prob)
    prec_arr, rec_arr, _ = precision_recall_curve(y_true, y_prob)

    ci_dict = compute_bootstrap_ci(y_true, y_prob, n_iterations=n_bootstrap, seed=seed)
    param_counts = count_model_parameters(model)
    n_samples = len(y_true)

    return {
        "n_samples": int(n_samples),
        "auroc": float(np.round(auroc, 4)),
        "auroc_ci95": ci_dict["auroc_ci95"],
        "auprc": float(np.round(auprc, 4)),
        "auprc_ci95": ci_dict["auprc_ci95"],
        "brier_score": float(np.round(brier, 4)),
        "brier_ci95": ci_dict["brier_ci95"],
        "accuracy": float(np.round(acc, 4)),
        "f1_score": float(np.round(f1, 4)),
        "sensitivity": float(np.round(sensitivity, 4)),
        "specificity": float(np.round(specificity, 4)),
        "ppv": float(np.round(ppv, 4)),
        "npv": float(np.round(npv, 4)),
        "youden_j": float(np.round(youden_j, 4)),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp, "matrix": cm.tolist()},
        "inference_time_s": float(np.round(inference_time_s, 4)),
        "latency_ms_per_image": float(np.round((inference_time_s * 1000.0) / max(1, n_samples), 3)),
        **param_counts,
        "roc_curve": {"fpr": fpr_arr.tolist(), "tpr": tpr_arr.tolist()},
        "pr_curve": {"precision": prec_arr.tolist(), "recall": rec_arr.tolist()},
        "y_true": y_true,
        "y_prob": y_prob,
    }
