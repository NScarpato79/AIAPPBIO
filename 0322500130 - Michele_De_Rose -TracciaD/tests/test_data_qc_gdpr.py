"""Test unitari su Quality Control, pseudonimizzazione GDPR, DICOM, split per paziente e MONAI."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from medimaging.data import (
    FORBIDDEN_DIRECT_IDENTIFIERS,
    DatasetImagingBiomedico,
    apply_gdpr_pseudonymization_and_minimization,
    audit_gdpr_compliance,
    build_clinical_dicom_metadata,
    build_monai_transforms,
    pseudonymize_id,
    read_dicom_instance,
    run_quality_control,
    split_dataset_by_patient,
    write_dicom_instance,
)


def _sample_cohort(n: int = 80, img_size: int = 64, seed: int = 42):
    rng = np.random.default_rng(seed)
    images = rng.uniform(0.05, 0.95, size=(n, 1, img_size, img_size)).astype(np.float32)
    labels = rng.integers(0, 2, size=n, dtype=np.int64)
    meta = build_clinical_dicom_metadata(labels, seed=seed)
    return images, labels, meta


def test_quality_control_filters_anomalies() -> None:
    imgs, lbls, meta = _sample_cohort(n=80)
    clean_imgs, clean_lbls, clean_meta, report = run_quality_control(
        imgs, lbls, meta, inject_anomalies=True, seed=42
    )
    assert report["n_initial_records"] == 80
    assert report["n_total_excluded"] == 12
    assert report["n_passed_qc"] == 68
    assert len(clean_imgs) == len(clean_lbls) == len(clean_meta) == 68
    assert np.isfinite(clean_imgs).all()


def test_gdpr_pseudonymization_and_audit() -> None:
    _, lbls, meta = _sample_cohort(n=120)
    secret = b"chiave-test-hmac-sha256"
    p1 = pseudonymize_id("CF000001F2026X", secret)
    p2 = pseudonymize_id("CF000001F2026X", secret)
    assert p1 == p2 and len(p1) == 16

    df_pseudo = apply_gdpr_pseudonymization_and_minimization(meta, secret_key=secret)
    assert FORBIDDEN_DIRECT_IDENTIFIERS.isdisjoint(set(df_pseudo.columns))

    audit = audit_gdpr_compliance(df_pseudo, k_threshold=1)
    assert audit["direct_identifiers_removed"] is True
    assert audit["valid_pseudonym_format"] is True
    assert audit["k_anonymity_achieved"] >= 1


def test_patient_split_zero_leakage() -> None:
    imgs, lbls, meta = _sample_cohort(n=100)
    df_pseudo = apply_gdpr_pseudonymization_and_minimization(meta, b"chiave-test-split-123")
    (_, _, tr_df), (_, _, va_df), (_, _, te_df) = split_dataset_by_patient(
        imgs, lbls, df_pseudo, seed=42
    )

    p_tr = set(tr_df["patient_pseudo_id"])
    p_va = set(va_df["patient_pseudo_id"])
    p_te = set(te_df["patient_pseudo_id"])
    assert p_tr.isdisjoint(p_va)
    assert p_tr.isdisjoint(p_te)
    assert p_va.isdisjoint(p_te)


def test_dicom_roundtrip_and_monai_transforms(tmp_path: Path) -> None:
    imgs, lbls, meta = _sample_cohort(n=10, img_size=64)
    df_pseudo = apply_gdpr_pseudonymization_and_minimization(meta, b"chiave-test-dicom-123")
    dcm_path = tmp_path / "sample.dcm"
    write_dicom_instance(imgs[0, 0], df_pseudo.iloc[0], dcm_path)

    loaded_img, info = read_dicom_instance(dcm_path)
    assert loaded_img.shape == (64, 64)
    assert info["identity_removed"] == "YES"

    tf_train, tf_val = build_monai_transforms(img_size=64)
    ds = DatasetImagingBiomedico(imgs, lbls, transform=tf_train)
    x_t, y_t = ds[0]
    assert isinstance(x_t, torch.Tensor)
    assert x_t.shape == (1, 64, 64)
    assert y_t.dtype == torch.long

    x_val = tf_val(imgs[0])
    assert tuple(x_val.shape) == (1, 64, 64)
