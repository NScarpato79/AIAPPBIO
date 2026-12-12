"""
Spiegabilità post-hoc per imaging biomedico (Attività 3 e Relazione Tecnica — Traccia D):
- Grad-CAM (`monai.visualize.GradCAM`) sull'ultimo blocco convoluzionale di ResNet50;
- SHAP (`shap.GradientExplainer`) per l'attribuzione locale dei valori di Shapley;
- LIME (`lime.lime_image.LimeImageExplainer`) mediante perturbazione di superpixel SLIC.
"""

from __future__ import annotations

import copy
from typing import Any

from lime import lime_image
from monai.visualize import GradCAM
import numpy as np
import shap
from skimage.segmentation import slic
import torch
import torch.nn as nn


def _normalize_heatmap(hmap: np.ndarray) -> np.ndarray:
    """Normalizza una mappa 2D in [0, 1]."""
    hmap = np.nan_to_num(np.squeeze(hmap).astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0)
    vmin, vmax = float(hmap.min()), float(hmap.max())
    if vmax - vmin < 1e-8:
        return np.zeros_like(hmap, dtype=np.float32)
    return (hmap - vmin) / (vmax - vmin)


def compute_gradcam_monai(
    model_cnn: nn.Module,
    x_image: torch.Tensor,
    device: torch.device,
    target_layer: str = "1.layer4",
    class_idx: int | None = None,
) -> np.ndarray:
    """Calcola la mappa di attenzione Grad-CAM tramite `monai.visualize.GradCAM` su ResNet50."""
    model_copy = copy.deepcopy(model_cnn).to(device)
    for p in model_copy.parameters():
        p.requires_grad_(True)
    model_copy.eval()

    x_in = x_image.unsqueeze(0).to(device) if x_image.ndim == 3 else x_image.to(device)
    cam = GradCAM(nn_module=model_copy, target_layers=target_layer)
    raw_map = cam(x=x_in, class_idx=class_idx)
    arr = raw_map.detach().cpu().numpy() if isinstance(raw_map, torch.Tensor) else np.asarray(raw_map)
    return _normalize_heatmap(arr)


def compute_shap_gradient_map(
    model: nn.Module,
    background_batch: torch.Tensor,
    x_image: torch.Tensor,
    device: torch.device,
    target_class: int = 1,
) -> np.ndarray:
    """Calcola la mappa dei valori di Shapley tramite `shap.GradientExplainer`."""
    model_copy = copy.deepcopy(model).to(device)
    for p in model_copy.parameters():
        p.requires_grad_(True)
    model_copy.eval()

    bg = background_batch.to(device)
    x_in = x_image.unsqueeze(0).to(device) if x_image.ndim == 3 else x_image.to(device)

    explainer = shap.GradientExplainer(model_copy, bg)
    shap_vals = explainer.shap_values(x_in)

    if isinstance(shap_vals, list):
        cls_idx = min(target_class, len(shap_vals) - 1)
        sv = np.asarray(shap_vals[cls_idx])
    else:
        sv_arr = np.asarray(shap_vals)
        sv = sv_arr[..., min(target_class, sv_arr.shape[-1] - 1)] if sv_arr.ndim == 5 else sv_arr

    sv_2d = np.squeeze(np.abs(sv))
    if sv_2d.ndim == 3:
        sv_2d = sv_2d.mean(axis=0)
    return _normalize_heatmap(sv_2d)


def compute_lime_superpixel_map(
    model: nn.Module,
    x_image: torch.Tensor,
    device: torch.device,
    target_class: int = 1,
    num_samples: int = 80,
    n_segments: int = 25,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Calcola la spiegazione locale LIME su superpixel SLIC restituendo mappa e segmentazione."""
    model = model.to(device)
    model.eval()

    img_2d = np.squeeze(x_image.detach().cpu().numpy()).astype(np.float32)
    img_rgb = np.stack([img_2d, img_2d, img_2d], axis=-1).astype(np.double)

    def _segmentation_fn(image_rgb: np.ndarray) -> np.ndarray:
        return slic(
            image_rgb,
            n_segments=n_segments,
            compactness=10.0,
            sigma=1.0,
            start_label=0,
        )

    def _batch_predict_fn(images_rgb: np.ndarray) -> np.ndarray:
        gray = images_rgb.mean(axis=-1, keepdims=False).astype(np.float32)
        tensor_in = torch.from_numpy(gray).unsqueeze(1).to(device)
        with torch.no_grad():
            logits = model(tensor_in)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
        return probs

    explainer = lime_image.LimeImageExplainer(random_state=seed)
    explanation = explainer.explain_instance(
        img_rgb,
        classifier_fn=_batch_predict_fn,
        labels=(target_class,),
        top_labels=None,
        hide_color=0.0,
        num_samples=num_samples,
        segmentation_fn=_segmentation_fn,
        random_seed=seed,
    )

    segments = explanation.segments
    local_weights = dict(explanation.local_exp.get(target_class, []))
    weight_map = np.zeros_like(img_2d, dtype=np.float32)
    for seg_id, w in local_weights.items():
        weight_map[segments == seg_id] = max(0.0, float(w))

    if float(weight_map.max()) < 1e-8:
        for seg_id, w in local_weights.items():
            weight_map[segments == seg_id] = abs(float(w))

    return _normalize_heatmap(weight_map), segments


def generate_explainability_maps(
    model_cnn: nn.Module,
    ds_test: Any,
    device: torch.device,
    n_samples: int = 3,
    shap_bg_size: int = 10,
    lime_samples: int = 80,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Genera le mappe Grad-CAM, SHAP e LIME su campioni rappresentativi del Test Set."""
    n_test = len(ds_test)
    bg_count = min(shap_bg_size, n_test)
    bg_tensors = torch.stack([ds_test[i][0] for i in range(bg_count)], dim=0)

    pos_indices: list[int] = []
    neg_indices: list[int] = []
    for idx in range(n_test):
        _, y_lbl = ds_test[idx]
        if int(y_lbl.item()) == 1:
            pos_indices.append(idx)
        else:
            neg_indices.append(idx)

    selected_indices = (pos_indices[: max(1, n_samples - 1)] + neg_indices[:1])[:n_samples]
    if len(selected_indices) < min(n_samples, n_test):
        for idx in range(n_test):
            if idx not in selected_indices:
                selected_indices.append(idx)
            if len(selected_indices) >= min(n_samples, n_test):
                break

    model_cnn = model_cnn.to(device)
    model_cnn.eval()
    visuals: list[dict[str, Any]] = []

    for i_ord, idx in enumerate(selected_indices):
        x_img, y_lbl = ds_test[idx]
        true_cls = int(y_lbl.item())

        with torch.no_grad():
            prob_pos = float(torch.softmax(model_cnn(x_img.unsqueeze(0).to(device)), dim=1)[0, 1].item())

        gcam_map = compute_gradcam_monai(model_cnn, x_img, device=device, class_idx=1)
        shap_map = compute_shap_gradient_map(model_cnn, bg_tensors, x_img, device=device, target_class=1)
        lime_map, lime_segs = compute_lime_superpixel_map(
            model_cnn,
            x_img,
            device=device,
            target_class=1,
            num_samples=lime_samples,
            seed=seed + i_ord,
        )

        visuals.append(
            {
                "test_index": int(idx),
                "true_label": true_cls,
                "prob_positive": float(np.round(prob_pos, 4)),
                "image_2d": np.squeeze(x_img.detach().cpu().numpy()).astype(np.float32),
                "gradcam_map": gcam_map,
                "shap_map": shap_map,
                "lime_map": lime_map,
                "lime_segments": lime_segs,
            }
        )

    return visuals
