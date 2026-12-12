"""
Deployment clinico in MONAI Application Package (MAP) containerizzato per
l'interazione con PACS simulati (Attività 4 — Traccia D):
- esportazione del modello addestrato in formato TorchScript (`model_deployment.ts`);
- generazione dei manifest standard MAP (`app.json` e `pkg.json`);
- catena a 4 operatori: lettura studio DICOM da PACS simulato -> preprocessing MONAI
  -> inferenza TorchScript -> salvataggio referto DICOM Structured Report (`.dcm` e `.json`).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import time
from pathlib import Path
from typing import Any
import warnings

import numpy as np
from pydicom.dataset import Dataset as DicomDataset, FileDataset, FileMetaDataset
from pydicom.sequence import Sequence as DicomSequence
from pydicom.uid import ExplicitVRLittleEndian, generate_uid
import torch
import torch.nn as nn

from monai.transforms import Compose

from .config import PipelineConfig
from .data import build_monai_transforms, read_dicom_instance, write_dicom_instance


def clear_model_hooks(model: nn.Module) -> None:
    """Rimuove eventuali hook di ispezione prima dell'esportazione TorchScript."""
    for module in model.modules():
        if hasattr(module, "_backward_hooks"):
            module._backward_hooks.clear()
        if hasattr(module, "_forward_hooks"):
            module._forward_hooks.clear()
        if hasattr(module, "_forward_pre_hooks"):
            module._forward_pre_hooks.clear()


def export_model_to_torchscript(
    model: nn.Module,
    out_path: str | Path,
    img_size: int = 64,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Esporta il modello in TorchScript tramite `torch.jit.trace` e ne verifica l'output."""
    if device is None:
        device = torch.device("cpu")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    model = model.to(device)
    model.eval()
    clear_model_hooks(model)

    rng_gen = torch.Generator(device="cpu")
    rng_gen.manual_seed(42)
    example_input = torch.rand((1, 1, img_size, img_size), generator=rng_gen).to(device)

    with warnings.catch_warnings(), torch.no_grad():
        warnings.simplefilter("ignore", category=FutureWarning)
        ref_out = model(example_input)
        traced_model = torch.jit.trace(model, example_input, strict=False)
        traced_model.save(str(out_path))

        loaded_jit = torch.jit.load(str(out_path), map_location=device)
        loaded_jit.eval()
        jit_out = loaded_jit(example_input)

    max_abs_diff = float(torch.max(torch.abs(ref_out - jit_out)).item())
    if max_abs_diff > 1e-4:
        raise RuntimeError(f"Differenza numerica eccessiva tra PyTorch e TorchScript: {max_abs_diff}")

    return {
        "torchscript_path": str(out_path),
        "file_size_mb": float(np.round(out_path.stat().st_size / (1024**2), 2)),
        "trace_resolution": [1, 1, int(img_size), int(img_size)],
        "max_abs_diff_vs_eager": float(np.round(max_abs_diff, 8)),
    }


class InputOperatorPACS:
    """Operatore 1 MAP: legge uno studio DICOM dallo spool del nodo PACS simulato."""

    def __init__(self, local_pacs_dir: str | Path) -> None:
        self.local_pacs_dir = Path(local_pacs_dir)

    def esegui(
        self,
        id_studio: str,
        dcm_path: str | Path | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        target = Path(dcm_path) if dcm_path is not None else self.local_pacs_dir / f"{id_studio}.dcm"
        if not target.exists():
            raise FileNotFoundError(f"Studio DICOM '{id_studio}' non trovato in {target}.")
        pixel_2d, dicom_meta = read_dicom_instance(target)
        if dicom_meta.get("identity_removed") != "YES":
            raise ValueError(f"Studio DICOM '{id_studio}' privo di de-identificazione GDPR.")
        return pixel_2d, dicom_meta


class PreprocessOperatorMONAI:
    """Operatore 2 MAP: applica le trasformazioni deterministiche MONAI alla matrice DICOM."""

    def __init__(self, transform: Compose | None = None, img_size: int = 64) -> None:
        if transform is None:
            _, transform = build_monai_transforms(img_size=img_size)
        self.transform = transform

    def esegui(self, immagine_raw: np.ndarray) -> torch.Tensor:
        if not np.isfinite(immagine_raw).all():
            raise ValueError("Rilevati valori NaN o Inf nei pixel dello studio DICOM.")
        if float(np.std(immagine_raw)) < 1e-5:
            raise ValueError("Varianza pixel nulla nello studio DICOM.")

        img_in = immagine_raw[np.newaxis, ...] if immagine_raw.ndim == 2 else immagine_raw
        out = self.transform(img_in)
        if isinstance(out, torch.Tensor):
            tensor_out = out.as_tensor() if hasattr(out, "as_tensor") else out
        else:
            tensor_out = torch.as_tensor(out, dtype=torch.float32)
        return tensor_out.float()


class InferenceOperatorTorchScript:
    """Operatore 3 MAP: esegue l'inferenza tramite il grafo compilato TorchScript."""

    def __init__(
        self,
        path_modello: str | Path,
        device: torch.device | None = None,
        decision_threshold: float = 0.50,
    ) -> None:
        self.device = device or torch.device("cpu")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=FutureWarning)
            self.modello = torch.jit.load(str(path_modello), map_location=self.device)
        self.modello.eval()
        self.decision_threshold = float(decision_threshold)

    def esegui(self, tensore_immagine: torch.Tensor) -> dict[str, Any]:
        x_in = (
            tensore_immagine.unsqueeze(0).to(self.device)
            if tensore_immagine.ndim == 3
            else tensore_immagine.to(self.device)
        )
        t0 = time.perf_counter()
        with torch.no_grad():
            logits = self.modello(x_in)
            probs = torch.softmax(logits, dim=1)
        latency_ms = float((time.perf_counter() - t0) * 1000.0)

        prob_pos = float(probs[0, 1].item())
        pred_class = int(1 if prob_pos >= self.decision_threshold else 0)

        return {
            "positive_probability": float(np.round(prob_pos, 4)),
            "predicted_class": pred_class,
            "clinical_finding": (
                "Opacità parenchimale compatibile con polmonite"
                if pred_class == 1
                else "Campi polmonari privi di addensamenti acuti (Normale)"
            ),
            "inference_latency_ms": float(np.round(latency_ms, 3)),
        }


class OutputOperatorDICOMSR:
    """Operatore 4 MAP: archivia il risultato nel PACS simulato come DICOM Structured Report."""

    def __init__(
        self,
        cartella_output: str | Path,
        software_version: str = "1.0.0",
        model_name: str = "ViT-B/16",
    ) -> None:
        self.cartella_output = Path(cartella_output)
        self.cartella_output.mkdir(parents=True, exist_ok=True)
        self.software_version = software_version
        self.model_name = model_name

    def _write_binary_dicom_sr(
        self,
        sr_payload: dict[str, Any],
        dicom_meta: dict[str, Any],
        out_dcm_path: Path,
    ) -> Path:
        file_meta = FileMetaDataset()
        file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.88.11"
        sr_sop_uid = generate_uid()
        file_meta.MediaStorageSOPInstanceUID = sr_sop_uid
        file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
        file_meta.ImplementationClassUID = "1.2.826.0.1.3680043.8.498.1"

        ds = FileDataset(str(out_dcm_path), {}, file_meta=file_meta, preamble=b"\0" * 128)
        ds.Modality = "SR"
        ds.SOPClassUID = file_meta.MediaStorageSOPClassUID
        ds.SOPInstanceUID = sr_sop_uid
        ds.StudyInstanceUID = str(dicom_meta.get("study_instance_uid", generate_uid()))
        ds.SeriesInstanceUID = generate_uid()
        ds.PatientID = str(dicom_meta.get("patient_pseudo_id", "PSEUDO-UNKNOWN"))
        ds.PatientName = "ANONYMIZED^PATIENT"
        ds.SoftwareVersions = self.software_version
        ds.Manufacturer = "MedImaging-MAP"
        ds.CompletionFlag = "COMPLETE"
        ds.VerificationFlag = "UNVERIFIED"
        ds.ContentDate = datetime.now(timezone.utc).strftime("%Y%m%d")
        ds.ContentTime = datetime.now(timezone.utc).strftime("%H%M%S")

        item_finding = DicomDataset()
        item_finding.RelationshipType = "CONTAINS"
        item_finding.ValueType = "TEXT"
        item_finding.TextValue = (
            f"Model={self.model_name} | Version={self.software_version} | "
            f"Prob={sr_payload['PositiveProbability']:.4f} | "
            f"Finding={sr_payload['Finding']}"
        )
        ds.ContentSequence = DicomSequence([item_finding])
        ds.save_as(str(out_dcm_path), enforce_file_format=True)
        return out_dcm_path

    def esegui(
        self,
        id_studio: str,
        inference_result: dict[str, Any],
        dicom_meta: dict[str, Any],
    ) -> dict[str, Any]:
        sr_payload = {
            "SOPClassUID": "1.2.840.10008.5.1.4.1.1.88.11",
            "SOPClassName": "Basic Text SR Storage",
            "Modality": "SR",
            "StudyInstanceUID": id_studio,
            "ReferencedSOPInstanceUID": dicom_meta.get("sop_instance_uid", ""),
            "PatientPseudonymID": dicom_meta.get("patient_pseudo_id", ""),
            "ModelArchitecture": self.model_name,
            "SoftwareVersion": self.software_version,
            "Finding": inference_result["clinical_finding"],
            "PredictedClass": inference_result["predicted_class"],
            "PositiveProbability": inference_result["positive_probability"],
            "VerificationFlag": "UNVERIFIED",
        }

        safe_id = id_studio.replace("/", "_")
        json_path = self.cartella_output / f"SR_{safe_id}.json"
        dcm_sr_path = self.cartella_output / f"SR_{safe_id}.dcm"

        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(sr_payload, f, indent=2, ensure_ascii=False)

        self._write_binary_dicom_sr(sr_payload, dicom_meta, dcm_sr_path)
        return {
            "sr_payload": sr_payload,
            "json_sr_path": str(json_path),
            "dcm_sr_path": str(dcm_sr_path),
        }


def generate_map_manifests(
    out_dir: str | Path,
    model_name: str = "ViT-B/16",
    software_version: str = "1.0.0",
) -> dict[str, str]:
    """Genera i manifest `app.json` e `pkg.json` secondo la specifica MONAI Application Package."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    app_manifest = {
        "api-version": "1.0.0",
        "command": "python -m medimaging.map_app --input /var/monai/input --output /var/monai/output --model /opt/monai/app/models/model_deployment.ts",
        "environment": {
            "PYTHONPATH": "/opt/monai/app/src",
            "MPLBACKEND": "Agg",
        },
        "input": {
            "path": "/var/monai/input",
            "formats": ["dicom"],
        },
        "models": [
            {
                "name": f"{model_name.lower().replace('/', '-')}-classifier",
                "path": "/opt/monai/app/models/model_deployment.ts",
                "format": "torchscript",
            }
        ],
        "output": {
            "path": "/var/monai/output",
            "formats": ["dicom-sr", "json"],
        },
        "sdk-version": "0.6.0",
        "version": software_version,
        "operators": [
            "InputOperatorPACS",
            "PreprocessOperatorMONAI",
            "InferenceOperatorTorchScript",
            "OutputOperatorDICOMSR",
        ],
    }

    pkg_manifest = {
        "app-name": "medimaging-pneumonia-map",
        "app-version": software_version,
        "author": "Michele De Rose (Matr. 0322500130)",
        "resource-requirements": {
            "cpu": 2,
            "gpu": 0,
            "memory": "2Gi",
        },
    }

    app_path = out_dir / "app.json"
    pkg_path = out_dir / "pkg.json"
    with open(app_path, "w", encoding="utf-8") as f:
        json.dump(app_manifest, f, indent=2, ensure_ascii=False)
    with open(pkg_path, "w", encoding="utf-8") as f:
        json.dump(pkg_manifest, f, indent=2, ensure_ascii=False)

    return {"app_json": str(app_path), "pkg_json": str(pkg_path)}


def run_map_end_to_end_simulation(
    model_best: nn.Module,
    model_name: str,
    test_images: np.ndarray,
    test_meta: Any,
    cfg: PipelineConfig,
    out_dir: str | Path,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """
    Esporta il modello addestrato in un MONAI Application Package (MAP) e simula
    il flusso completo di scambio DICOM con un nodo PACS locale (`pacs_inbox` -> `pacs_outbox`).
    """
    out_dir = Path(out_dir)
    pacs_inbox = out_dir / "pacs_inbox"
    pacs_outbox = out_dir / "pacs_outbox"
    pacs_inbox.mkdir(parents=True, exist_ok=True)
    pacs_outbox.mkdir(parents=True, exist_ok=True)

    ts_path = out_dir / "model_deployment.ts"
    export_info = export_model_to_torchscript(
        model_best, out_path=ts_path, img_size=cfg.img_size, device=device
    )
    manifests = generate_map_manifests(
        out_dir=out_dir, model_name=model_name, software_version=cfg.software_version
    )

    input_op = InputOperatorPACS(local_pacs_dir=pacs_inbox)
    preprocess_op = PreprocessOperatorMONAI(img_size=cfg.img_size)
    inference_op = InferenceOperatorTorchScript(
        path_modello=ts_path,
        device=device,
        decision_threshold=cfg.decision_threshold,
    )
    output_op = OutputOperatorDICOMSR(
        cartella_output=pacs_outbox,
        software_version=cfg.software_version,
        model_name=model_name,
    )

    n_demo = min(3, len(test_images))
    processed_studies: list[dict[str, Any]] = []

    for i in range(n_demo):
        study_id = f"1.2.840.10008.999.{i + 1}"
        meta_row = test_meta.iloc[i].to_dict()
        meta_row["study_instance_uid"] = study_id
        dcm_file = pacs_inbox / f"{study_id}.dcm"
        write_dicom_instance(test_images[i, 0], meta_row, out_path=dcm_file)

        img_raw, dicom_info = input_op.esegui(id_studio=study_id, dcm_path=dcm_file)
        tensor_prep = preprocess_op.esegui(img_raw)
        inf_res = inference_op.esegui(tensor_prep)
        sr_out = output_op.esegui(
            id_studio=study_id, inference_result=inf_res, dicom_meta=dicom_info
        )

        processed_studies.append(
            {
                "study_id": study_id,
                "input_dicom": str(dcm_file),
                "dcm_sr": sr_out["dcm_sr_path"],
                "json_sr": sr_out["json_sr_path"],
                "predicted_class": inf_res["predicted_class"],
                "positive_probability": inf_res["positive_probability"],
                "latency_ms": inf_res["inference_latency_ms"],
            }
        )

    return {
        "selected_model_for_map": model_name,
        "torchscript_export": export_info,
        "manifests": manifests,
        "processed_studies": processed_studies,
    }


def main_cli() -> None:
    """Entry-point da riga di comando del MONAI Application Package (`python -m medimaging.map_app`)."""
    parser = argparse.ArgumentParser(description="MONAI Application Package (MAP) — Inferenza su PACS simulato")
    parser.add_argument("--input", type=str, default="/var/monai/input", help="Directory PACS con istanze DICOM (.dcm)")
    parser.add_argument("--output", type=str, default="/var/monai/output", help="Directory di uscita per i referti DICOM SR")
    parser.add_argument(
        "--model",
        type=str,
        default="outputs/map_deployment/model_deployment.ts",
        help="Percorso al modello compilato TorchScript (.ts)",
    )
    args = parser.parse_args()

    in_dir = Path(args.input)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    dcm_files = sorted(in_dir.glob("*.dcm"))
    if not dcm_files:
        print(f"[MAP] Nessun file DICOM trovato in {in_dir}.")
        return

    input_op = InputOperatorPACS(local_pacs_dir=in_dir)
    prep_op = PreprocessOperatorMONAI(img_size=64)
    inf_op = InferenceOperatorTorchScript(path_modello=args.model)
    out_op = OutputOperatorDICOMSR(cartella_output=out_dir)

    for dcm in dcm_files:
        study_id = dcm.stem
        raw_img, dcm_meta = input_op.esegui(id_studio=study_id, dcm_path=dcm)
        tens = prep_op.esegui(raw_img)
        res = inf_op.esegui(tens)
        sr = out_op.esegui(id_studio=study_id, inference_result=res, dicom_meta=dcm_meta)
        print(f"[MAP] Studio {study_id} elaborato -> {sr['dcm_sr_path']}")


if __name__ == "__main__":
    main_cli()
