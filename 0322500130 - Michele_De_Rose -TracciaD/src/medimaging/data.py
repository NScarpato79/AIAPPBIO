"""
Caricamento dati MedMNIST (PneumoniaMNIST), Quality Control, pseudonimizzazione GDPR,
gestione DICOM e pipeline di Data Loading e Data Augmentation con MONAI.
"""

from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import medmnist
import numpy as np
import pandas as pd
import pydicom
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid
from skimage.transform import resize as sk_resize
from sklearn.model_selection import StratifiedGroupKFold
import torch
from torch.utils.data import Dataset as TorchDataset

from monai.data import DataLoader as MONAIDataLoader
from monai.transforms import (
    Compose,
    EnsureChannelFirst,
    EnsureType,
    RandAdjustContrast,
    RandAffine,
    RandFlip,
    RandGaussianNoise,
    RandRotate90,
    Resize,
    ScaleIntensity,
)

from .config import PipelineConfig

FORBIDDEN_DIRECT_IDENTIFIERS: set[str] = {
    "nome",
    "cognome",
    "codice_fiscale",
    "numero_cartella",
    "subject_raw_id",
}


@dataclass
class CohortSplit:
    """Dati di imaging e metadati clinici suddivisi per paziente."""

    train_images: np.ndarray
    train_labels: np.ndarray
    train_meta: pd.DataFrame

    val_images: np.ndarray
    val_labels: np.ndarray
    val_meta: pd.DataFrame

    test_images: np.ndarray
    test_labels: np.ndarray
    test_meta: pd.DataFrame

    qc_report: dict[str, Any]
    gdpr_audit: dict[str, Any]


def pseudonymize_id(identificatore: str, secret_key: bytes) -> str:
    """Genera uno pseudonimo deterministico a 16 caratteri esadecimali tramite HMAC-SHA256."""
    if not isinstance(identificatore, str) or not identificatore.strip():
        raise ValueError("L'identificatore da pseudonimizzare deve essere una stringa non vuota.")
    if not secret_key or len(secret_key) < 8:
        raise ValueError("La chiave segreta HMAC deve avere almeno 8 byte.")
    return hmac.new(
        secret_key,
        identificatore.strip().encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()[:16]


def load_pneumoniamnist_cohort(
    cfg: PipelineConfig,
    data_cache_dir: str | Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Carica le radiografie toraciche reali dal benchmark MedMNIST (PneumoniaMNIST)
    e restituisce un campione stratificato bilanciato di forma [N, 1, H, W] in [0, 1].
    """
    cache_root = Path(data_cache_dir) if data_cache_dir else Path.home() / ".medmnist"
    cache_root.mkdir(parents=True, exist_ok=True)

    ds_train = medmnist.PneumoniaMNIST(split="train", download=True, size=28, root=str(cache_root))
    ds_val = medmnist.PneumoniaMNIST(split="val", download=True, size=28, root=str(cache_root))
    ds_test = medmnist.PneumoniaMNIST(split="test", download=True, size=28, root=str(cache_root))

    raw_imgs = np.concatenate([ds_train.imgs, ds_val.imgs, ds_test.imgs], axis=0)
    raw_labels = np.concatenate([ds_train.labels, ds_val.labels, ds_test.labels], axis=0).reshape(-1)

    rng = np.random.default_rng(cfg.seed)
    idx_pos = np.where(raw_labels == 1)[0]
    idx_neg = np.where(raw_labels == 0)[0]
    n_half = min(cfg.max_samples // 2, len(idx_pos), len(idx_neg))

    sel_pos = rng.choice(idx_pos, size=n_half, replace=False)
    sel_neg = rng.choice(idx_neg, size=n_half, replace=False)
    sel_idx = np.concatenate([sel_pos, sel_neg])
    rng.shuffle(sel_idx)

    sampled_imgs = raw_imgs[sel_idx].astype(np.float32) / 255.0
    sampled_labels = raw_labels[sel_idx].astype(np.int64)

    n_total = len(sampled_imgs)
    images = np.zeros((n_total, 1, cfg.img_size, cfg.img_size), dtype=np.float32)

    for i in range(n_total):
        resized = sk_resize(
            sampled_imgs[i],
            (cfg.img_size, cfg.img_size),
            order=1,
            mode="reflect",
            anti_aliasing=True,
            preserve_range=True,
        ).astype(np.float32)
        images[i, 0] = np.clip(resized, 0.0, 1.0)

    return images, sampled_labels


def build_clinical_dicom_metadata(labels: np.ndarray, seed: int = 42) -> pd.DataFrame:
    """
    Associa alle acquisizioni i metadati clinici e i tag DICOM necessari per
    verificare lo split raggruppato per paziente, la pseudonimizzazione GDPR e l'audit dei bias.
    """
    rng = np.random.default_rng(seed)
    n = len(labels)

    n_unique_patients = max(1, int(n * 0.85))
    patient_pool = [f"PAT-{10000 + i}" for i in range(n_unique_patients)]
    assigned_patients = list(patient_pool) + list(
        rng.choice(patient_pool, size=max(0, n - n_unique_patients), replace=True)
    )
    assigned_patients = assigned_patients[:n]
    rng.shuffle(assigned_patients)

    patient_lookup: dict[str, dict[str, Any]] = {}
    nomi = ["Marco", "Giulia", "Alessandro", "Francesca", "Lorenzo", "Elena", "Matteo", "Chiara"]
    cognomi = ["Rossi", "Bianchi", "Esposito", "Romano", "Colombo", "Ricci", "Marino", "Greco"]
    scanners = ["Siemens_Axiom", "GE_Definium", "Philips_DigitalDiagnost"]

    for idx_p, pid in enumerate(patient_pool):
        sex = "F" if rng.random() < 0.48 else "M"
        age = int(rng.integers(18, 89))
        if age < 45:
            age_group = "18-44"
        elif age < 68:
            age_group = "45-67"
        else:
            age_group = "68+"
        scanner = scanners[int(rng.choice([0, 1, 2], p=[0.45, 0.35, 0.20]))]
        patient_lookup[pid] = {
            "nome": nomi[idx_p % len(nomi)],
            "cognome": cognomi[(idx_p // len(nomi)) % len(cognomi)],
            "codice_fiscale": f"CF{idx_p:06d}{sex}2026X",
            "numero_cartella": f"CART-{500000 + idx_p}",
            "sex": sex,
            "age": age,
            "age_group": age_group,
            "scanner_vendor": scanner,
        }

    records = []
    for i in range(n):
        pid = assigned_patients[i]
        pinfo = patient_lookup[pid]
        records.append(
            {
                "record_index": i,
                "subject_raw_id": pid,
                "nome": pinfo["nome"],
                "cognome": pinfo["cognome"],
                "codice_fiscale": pinfo["codice_fiscale"],
                "numero_cartella": pinfo["numero_cartella"],
                "sex": pinfo["sex"],
                "age": pinfo["age"],
                "age_group": pinfo["age_group"],
                "scanner_vendor": pinfo["scanner_vendor"],
                "study_instance_uid": f"1.2.840.10008.5.1.4.1.1.{100000 + i}",
                "series_instance_uid": f"1.2.840.10008.5.1.4.1.2.{200000 + i}",
                "sop_instance_uid": f"1.2.840.10008.5.1.4.1.3.{300000 + i}",
                "modality": "DX",
                "pixel_spacing_mm": float(np.round(rng.uniform(0.5, 1.0), 3)),
                "label": int(labels[i]),
            }
        )

    return pd.DataFrame(records)


def run_quality_control(
    images: np.ndarray,
    labels: np.ndarray,
    metadata: pd.DataFrame,
    inject_anomalies: bool = True,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame, dict[str, Any]]:
    """
    Esegue i controlli automatici di Quality Control all'ingresso:
    finitezza numerica (assenza di NaN/Inf), varianza minima non nulla,
    unicità di SOPInstanceUID e plausibilità anagrafica dell'età.
    """
    rng = np.random.default_rng(seed + 7)
    imgs_qc = images.copy()
    lbls_qc = labels.copy()
    meta_qc = metadata.copy().reset_index(drop=True)

    n_initial = len(imgs_qc)
    if inject_anomalies and n_initial >= 60:
        corrupt_indices = rng.choice(n_initial, size=12, replace=False)
        for idx in corrupt_indices[0:3]:
            imgs_qc[idx, 0, 0:4, 0:4] = np.nan
        for idx in corrupt_indices[3:6]:
            imgs_qc[idx] = 0.0
        for idx in corrupt_indices[6:8]:
            imgs_qc[idx] = 1.0
        meta_qc.loc[corrupt_indices[8], "sop_instance_uid"] = meta_qc.loc[0, "sop_instance_uid"]
        meta_qc.loc[corrupt_indices[9], "sop_instance_uid"] = meta_qc.loc[1, "sop_instance_uid"]
        meta_qc.loc[corrupt_indices[10], "age"] = -5
        meta_qc.loc[corrupt_indices[11], "age"] = 145

    has_nan_or_inf = np.array([not np.isfinite(imgs_qc[i]).all() for i in range(n_initial)])
    img_std = np.array(
        [float(np.nanstd(imgs_qc[i])) if not has_nan_or_inf[i] else 0.0 for i in range(n_initial)]
    )
    is_blank_or_saturated = (~has_nan_or_inf) & (img_std < 1e-4)
    is_duplicate_uid = meta_qc["sop_instance_uid"].duplicated(keep="first").to_numpy()
    is_invalid_age = ((meta_qc["age"] < 0) | (meta_qc["age"] > 120)).to_numpy()

    valid_mask = ~(has_nan_or_inf | is_blank_or_saturated | is_duplicate_uid | is_invalid_age)

    qc_report = {
        "n_initial_records": int(n_initial),
        "n_excluded_nan_or_inf": int(has_nan_or_inf.sum()),
        "n_excluded_blank_or_saturated": int(is_blank_or_saturated.sum()),
        "n_excluded_duplicate_sop_uid": int((is_duplicate_uid & ~has_nan_or_inf & ~is_blank_or_saturated).sum()),
        "n_excluded_invalid_demographics": int(
            (is_invalid_age & ~has_nan_or_inf & ~is_blank_or_saturated & ~is_duplicate_uid).sum()
        ),
        "n_total_excluded": int((~valid_mask).sum()),
        "n_passed_qc": int(valid_mask.sum()),
        "retention_rate": float(np.round(valid_mask.mean(), 4)),
    }

    clean_imgs = imgs_qc[valid_mask]
    clean_lbls = lbls_qc[valid_mask]
    clean_meta = meta_qc.loc[valid_mask].copy().reset_index(drop=True)
    clean_meta["record_index"] = np.arange(len(clean_meta))
    return clean_imgs, clean_lbls, clean_meta, qc_report


def apply_gdpr_pseudonymization_and_minimization(
    metadata: pd.DataFrame,
    secret_key: bytes,
) -> pd.DataFrame:
    """Pseudonimizza l'identificativo paziente con HMAC-SHA256 e rimuove gli identificatori diretti."""
    df = metadata.copy()
    source_id_col = "codice_fiscale" if "codice_fiscale" in df.columns else "subject_raw_id"
    df["patient_pseudo_id"] = df[source_id_col].apply(lambda x: pseudonymize_id(str(x), secret_key))
    cols_to_drop = [c for c in FORBIDDEN_DIRECT_IDENTIFIERS if c in df.columns]
    return df.drop(columns=cols_to_drop)


def audit_gdpr_compliance(
    df_pseudonymized: pd.DataFrame,
    k_threshold: int = 3,
) -> dict[str, Any]:
    """Verifica l'assenza di identificatori diretti e calcola k-anonimato e l-diversità."""
    present_cols = set(df_pseudonymized.columns)
    residual_forbidden = FORBIDDEN_DIRECT_IDENTIFIERS.intersection(present_cols)
    if residual_forbidden:
        raise AssertionError(f"Identificatori diretti residui rilevati: {residual_forbidden}")

    if "patient_pseudo_id" not in df_pseudonymized.columns:
        raise AssertionError("Colonna 'patient_pseudo_id' mancante.")

    pseudo_series = df_pseudonymized["patient_pseudo_id"].astype(str)
    valid_hex = bool(pseudo_series.str.match(r"^[0-9a-f]{16}$").all())
    if not valid_hex:
        raise AssertionError("Formato pseudonimo HMAC-SHA256 non valido.")

    quasi_identifiers = [
        c for c in ["sex", "age_group", "scanner_vendor"] if c in df_pseudonymized.columns
    ]
    if quasi_identifiers:
        group_counts = df_pseudonymized.groupby(quasi_identifiers, observed=False).size()
        nonzero_counts = group_counts[group_counts > 0]
        k_achieved = int(nonzero_counts.min()) if len(nonzero_counts) > 0 else 0
        n_equivalence_classes = int(len(nonzero_counts))
        if "label" in df_pseudonymized.columns:
            l_div = (
                df_pseudonymized.groupby(quasi_identifiers, observed=False)["label"].nunique().min()
            )
            l_diversity_achieved = int(l_div)
        else:
            l_diversity_achieved = 1
    else:
        k_achieved = len(df_pseudonymized)
        n_equivalence_classes = 1
        l_diversity_achieved = 1

    return {
        "direct_identifiers_removed": True,
        "valid_pseudonym_format": valid_hex,
        "n_unique_pseudonymized_patients": int(pseudo_series.nunique()),
        "quasi_identifiers": quasi_identifiers,
        "n_equivalence_classes": n_equivalence_classes,
        "k_anonymity_achieved": k_achieved,
        "k_anonymity_compliant": bool(k_achieved >= k_threshold),
        "l_diversity_achieved": l_diversity_achieved,
    }


def write_dicom_instance(
    image_2d: np.ndarray,
    meta_row: dict[str, Any] | pd.Series,
    out_path: str | Path,
) -> Path:
    """Salva un'immagine 2D e i relativi metadati de-identificati in formato DICOM (.dcm)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    img_sq = np.squeeze(image_2d).astype(np.float32)
    pixel_uint16 = np.clip(np.round(img_sq * 1000.0), 0, 4095).astype(np.uint16)

    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.1"
    sop_uid = str(meta_row.get("sop_instance_uid", generate_uid()))
    file_meta.MediaStorageSOPInstanceUID = sop_uid
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    file_meta.ImplementationClassUID = "1.2.826.0.1.3680043.8.498.1"

    ds = FileDataset(str(out_path), {}, file_meta=file_meta, preamble=b"\0" * 128)
    ds.PatientName = "ANONYMIZED^PATIENT"
    ds.PatientID = str(meta_row.get("patient_pseudo_id", "PSEUDO-UNKNOWN"))
    ds.PatientSex = str(meta_row.get("sex", "O"))
    ds.PatientAge = f"{int(meta_row.get('age', 50)):03d}Y"
    ds.PatientIdentityRemoved = "YES"
    ds.DeidentificationMethod = "HMAC-SHA256 GDPR + DICOM PS3.15 Basic Profile"

    ds.Modality = str(meta_row.get("modality", "DX"))
    ds.Manufacturer = str(meta_row.get("scanner_vendor", "SimScanner"))
    ds.StudyInstanceUID = str(meta_row.get("study_instance_uid", generate_uid()))
    ds.SeriesInstanceUID = str(meta_row.get("series_instance_uid", generate_uid()))
    ds.SOPInstanceUID = sop_uid
    ds.SOPClassUID = file_meta.MediaStorageSOPClassUID
    ds.StudyDate = "20261013"
    ds.StudyTime = "150000"

    h, w = pixel_uint16.shape
    ds.Rows = int(h)
    ds.Columns = int(w)
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    spacing = float(meta_row.get("pixel_spacing_mm", 0.75))
    ds.PixelSpacing = [str(spacing), str(spacing)]
    ds.RescaleSlope = "0.001"
    ds.RescaleIntercept = "0.0"
    ds.PixelData = pixel_uint16.tobytes()

    ds.save_as(str(out_path), enforce_file_format=True)
    return out_path


def read_dicom_instance(dcm_path: str | Path) -> tuple[np.ndarray, dict[str, Any]]:
    """Legge un'istanza DICOM (.dcm) applicando RescaleSlope e RescaleIntercept."""
    ds = pydicom.dcmread(str(dcm_path))
    raw_pixels = ds.pixel_array.astype(np.float32)
    slope = float(getattr(ds, "RescaleSlope", 1.0))
    intercept = float(getattr(ds, "RescaleIntercept", 0.0))
    scaled = np.clip(raw_pixels * slope + intercept, 0.0, 1.0)

    info = {
        "patient_pseudo_id": str(getattr(ds, "PatientID", "")),
        "modality": str(getattr(ds, "Modality", "")),
        "manufacturer": str(getattr(ds, "Manufacturer", "")),
        "study_instance_uid": str(getattr(ds, "StudyInstanceUID", "")),
        "series_instance_uid": str(getattr(ds, "SeriesInstanceUID", "")),
        "sop_instance_uid": str(getattr(ds, "SOPInstanceUID", "")),
        "identity_removed": str(getattr(ds, "PatientIdentityRemoved", "NO")),
    }
    return scaled, info


def split_dataset_by_patient(
    images: np.ndarray,
    labels: np.ndarray,
    metadata: pd.DataFrame,
    seed: int = 42,
) -> tuple[
    tuple[np.ndarray, np.ndarray, pd.DataFrame],
    tuple[np.ndarray, np.ndarray, pd.DataFrame],
    tuple[np.ndarray, np.ndarray, pd.DataFrame],
]:
    """
    Suddivide il dataset in Training (~70%), Validation (~15%) e Test (~15%)
    raggruppando per `patient_pseudo_id` tramite StratifiedGroupKFold (zero data leakage).
    """
    groups = metadata["patient_pseudo_id"].to_numpy()
    x_dummy = np.zeros((len(labels), 1))

    sgkf = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=seed)
    folds = [test_idx for _, test_idx in sgkf.split(x_dummy, labels, groups=groups)]

    idx_test = np.concatenate(folds[0:3])
    idx_val = np.concatenate(folds[3:6])
    idx_train = np.concatenate(folds[6:20])

    pat_train = set(metadata.iloc[idx_train]["patient_pseudo_id"])
    pat_val = set(metadata.iloc[idx_val]["patient_pseudo_id"])
    pat_test = set(metadata.iloc[idx_test]["patient_pseudo_id"])

    if not (pat_train.isdisjoint(pat_val) and pat_train.isdisjoint(pat_test) and pat_val.isdisjoint(pat_test)):
        raise RuntimeError("Data leakage rilevato tra gli insiemi di training, validation e test.")

    return (
        (images[idx_train], labels[idx_train], metadata.iloc[idx_train].copy().reset_index(drop=True)),
        (images[idx_val], labels[idx_val], metadata.iloc[idx_val].copy().reset_index(drop=True)),
        (images[idx_test], labels[idx_test], metadata.iloc[idx_test].copy().reset_index(drop=True)),
    )


def build_monai_transforms(img_size: int = 64) -> tuple[Compose, Compose]:
    """Costruisce le pipeline MONAI di training (con data augmentation) e di validazione/test."""
    transform_train = Compose(
        [
            EnsureChannelFirst(channel_dim=0),
            ScaleIntensity(minv=0.0, maxv=1.0),
            Resize((img_size, img_size)),
            RandRotate90(prob=0.5, spatial_axes=(0, 1)),
            RandFlip(prob=0.5, spatial_axis=1),
            RandAffine(
                prob=0.35,
                rotate_range=(0.12,),
                scale_range=(0.06, 0.06),
                padding_mode="border",
            ),
            RandAdjustContrast(prob=0.30, gamma=(0.88, 1.15)),
            RandGaussianNoise(prob=0.25, mean=0.0, std=0.02),
            EnsureType(data_type="tensor", dtype=torch.float32),
        ]
    )

    transform_val = Compose(
        [
            EnsureChannelFirst(channel_dim=0),
            ScaleIntensity(minv=0.0, maxv=1.0),
            Resize((img_size, img_size)),
            EnsureType(data_type="tensor", dtype=torch.float32),
        ]
    )
    return transform_train, transform_val


class DatasetImagingBiomedico(TorchDataset):
    """Dataset compatibile con PyTorch e MONAI DataLoader per immagini 2D monocanale."""

    def __init__(
        self,
        immagini: np.ndarray,
        etichette: np.ndarray,
        transform: Compose | None = None,
    ) -> None:
        self.immagini = immagini
        self.etichette = etichette.astype(np.int64)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.immagini)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        img = self.immagini[idx]
        if self.transform is not None:
            img_t = self.transform(img)
            if isinstance(img_t, torch.Tensor):
                img_tensor = img_t.as_tensor() if hasattr(img_t, "as_tensor") else img_t
            else:
                img_tensor = torch.as_tensor(img_t, dtype=torch.float32)
        else:
            img_tensor = torch.as_tensor(img, dtype=torch.float32)

        label_tensor = torch.tensor(int(self.etichette[idx]), dtype=torch.long)
        return img_tensor.float(), label_tensor


def build_monai_dataloaders(
    split: CohortSplit,
    img_size: int,
    batch_size: int = 32,
    num_workers: int = 0,
    seed: int = 42,
) -> tuple[
    MONAIDataLoader,
    MONAIDataLoader,
    MONAIDataLoader,
    DatasetImagingBiomedico,
    DatasetImagingBiomedico,
    DatasetImagingBiomedico,
]:
    """Istanzia i Dataset e i MONAI DataLoader per training, validation e test."""
    transform_train, transform_val = build_monai_transforms(img_size=img_size)

    ds_train = DatasetImagingBiomedico(split.train_images, split.train_labels, transform=transform_train)
    ds_val = DatasetImagingBiomedico(split.val_images, split.val_labels, transform=transform_val)
    ds_test = DatasetImagingBiomedico(split.test_images, split.test_labels, transform=transform_val)

    gen = torch.Generator()
    gen.manual_seed(seed)

    dl_train = MONAIDataLoader(
        ds_train, batch_size=batch_size, shuffle=True, num_workers=num_workers, generator=gen
    )
    dl_val = MONAIDataLoader(ds_val, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    dl_test = MONAIDataLoader(ds_test, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return dl_train, dl_val, dl_test, ds_train, ds_val, ds_test


def prepare_full_cohort(cfg: PipelineConfig) -> CohortSplit:
    """Esegue caricamento PneumoniaMNIST, Quality Control, pseudonimizzazione GDPR e split per paziente."""
    raw_imgs, raw_lbls = load_pneumoniamnist_cohort(cfg)
    raw_meta = build_clinical_dicom_metadata(raw_lbls, seed=cfg.seed)

    clean_imgs, clean_lbls, clean_meta, qc_report = run_quality_control(
        raw_imgs, raw_lbls, raw_meta, inject_anomalies=True, seed=cfg.seed
    )

    pseudo_meta = apply_gdpr_pseudonymization_and_minimization(
        clean_meta, secret_key=cfg.get_secret_key()
    )
    gdpr_audit = audit_gdpr_compliance(pseudo_meta, k_threshold=3)

    (tr_i, tr_l, tr_df), (va_i, va_l, va_df), (te_i, te_l, te_df) = split_dataset_by_patient(
        clean_imgs, clean_lbls, pseudo_meta, seed=cfg.seed
    )

    qc_report["dataset_source"] = "PneumoniaMNIST (MedMNIST v2)"
    qc_report["n_train"] = int(len(tr_l))
    qc_report["n_val"] = int(len(va_l))
    qc_report["n_test"] = int(len(te_l))
    qc_report["prevalence_train"] = float(np.round(tr_l.mean(), 4))
    qc_report["prevalence_val"] = float(np.round(va_l.mean(), 4))
    qc_report["prevalence_test"] = float(np.round(te_l.mean(), 4))

    return CohortSplit(
        train_images=tr_i,
        train_labels=tr_l,
        train_meta=tr_df,
        val_images=va_i,
        val_labels=va_l,
        val_meta=va_df,
        test_images=te_i,
        test_labels=te_l,
        test_meta=te_df,
        qc_report=qc_report,
        gdpr_audit=gdpr_audit,
    )
