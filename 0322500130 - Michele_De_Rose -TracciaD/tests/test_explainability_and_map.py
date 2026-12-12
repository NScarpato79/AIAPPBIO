"""Test unitari su Grad-CAM, SHAP, LIME e sul MONAI Application Package (MAP)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pydicom
import torch

from medimaging.config import PipelineConfig
from medimaging.data import apply_gdpr_pseudonymization_and_minimization, build_clinical_dicom_metadata
from medimaging.explainability import (
    compute_gradcam_monai,
    compute_lime_superpixel_map,
    compute_shap_gradient_map,
)
from medimaging.map_app import run_map_end_to_end_simulation
from medimaging.models import build_resnet50


def test_gradcam_shap_and_lime_shapes() -> None:
    device = torch.device("cpu")
    model = build_resnet50(n_classi=2, pretrained=False, transfer_strategy="full_finetuning")
    x = torch.rand(1, 64, 64)
    bg = torch.rand(4, 1, 64, 64)

    gcam = compute_gradcam_monai(model, x, device=device, class_idx=1)
    assert gcam.shape == (64, 64)
    assert 0.0 <= float(gcam.min()) <= float(gcam.max()) <= 1.0

    shap_map = compute_shap_gradient_map(model, bg, x, device=device, target_class=1)
    assert shap_map.shape == (64, 64)

    lime_map, segs = compute_lime_superpixel_map(
        model, x, device=device, target_class=1, num_samples=20, n_segments=12, seed=42
    )
    assert lime_map.shape == (64, 64)
    assert segs.shape == (64, 64)


def test_monai_application_package_dicom_pacs_flow(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    imgs = rng.uniform(0.1, 0.9, size=(3, 1, 64, 64)).astype(np.float32)
    lbls = np.array([1, 0, 1], dtype=np.int64)
    meta = apply_gdpr_pseudonymization_and_minimization(
        build_clinical_dicom_metadata(lbls, seed=42), b"chiave-test-map-1234"
    )

    model = build_resnet50(n_classi=2, pretrained=False, transfer_strategy="feature_extraction")
    cfg = PipelineConfig()

    res = run_map_end_to_end_simulation(
        model_best=model,
        model_name="ResNet50",
        test_images=imgs,
        test_meta=meta,
        cfg=cfg,
        out_dir=tmp_path / "map_out",
        device=torch.device("cpu"),
    )

    assert res["torchscript_export"]["max_abs_diff_vs_eager"] < 1e-4
    assert Path(res["manifests"]["app_json"]).exists()
    assert Path(res["manifests"]["pkg_json"]).exists()
    assert len(res["processed_studies"]) == 3

    sr_dcm = pydicom.dcmread(res["processed_studies"][0]["dcm_sr"])
    assert sr_dcm.Modality == "SR"
    assert sr_dcm.VerificationFlag == "UNVERIFIED"
