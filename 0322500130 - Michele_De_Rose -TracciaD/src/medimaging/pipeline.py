"""
Orchestratore end-to-end della pipeline richiesta dalla Traccia D:
1. Caricamento MedMNIST (PneumoniaMNIST), Quality Control, pseudonimizzazione GDPR e split per paziente;
2. Preprocessing e Data Augmentation tramite MONAI;
3. Addestramento e confronto tra CNN (ResNet50) e Vision Transformer (ViT-B/16);
4. Analisi della calibrazione (Reliability Diagram, Brier Score, ECE, intercetta e pendenza);
5. Interpretabilità post-hoc con Grad-CAM (`monai.visualize.GradCAM`), SHAP e LIME + audit dei bias;
6. Inserimento del modello migliore in un MONAI Application Package (MAP) per PACS simulati.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from .calibration import analyze_model_calibration
from .config import PipelineConfig
from .data import build_monai_dataloaders, prepare_full_cohort
from .explainability import generate_explainability_maps
from .fairness import evaluate_subgroup_fairness
from .map_app import run_map_end_to_end_simulation
from .models import build_resnet50, build_vit_b16
from .plotting import (
    plot_01_cohort_and_qc,
    plot_02_monai_augmentation,
    plot_03_training_curves,
    plot_04_discrimination_and_confusion,
    plot_05_calibration,
    plot_06_explainability_gradcam_shap_lime,
    plot_07_fairness_subgroups,
)
from .training import evaluate_model_on_set, train_cnn_model, train_vit_progressive


def _strip_heavy_arrays(eval_dict: dict[str, Any]) -> dict[str, Any]:
    skip_keys = {"y_true", "y_prob", "roc_curve", "pr_curve"}
    return {k: v for k, v in eval_dict.items() if k not in skip_keys}


def run_pipeline(
    cfg: PipelineConfig | None = None,
    output_dir: str | Path = "outputs",
) -> dict[str, Any]:
    """Esegue l'intera pipeline della Traccia D e salva metriche, grafici e artefatti MAP."""
    if cfg is None:
        cfg = PipelineConfig()

    out_path = Path(output_dir)
    fig_dir = out_path / "figures"
    map_dir = out_path / "map_deployment"
    for d in (out_path, fig_dir, map_dir):
        d.mkdir(parents=True, exist_ok=True)

    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[1/6] Preparazione coorte PneumoniaMNIST, QC, GDPR e MONAI DataLoader (Device: {device})...")
    cohort_split = prepare_full_cohort(cfg)
    print(
        f"      QC superato: {cohort_split.qc_report['n_passed_qc']}/{cohort_split.qc_report['n_initial_records']} | "
        f"Train={cohort_split.qc_report['n_train']}, Val={cohort_split.qc_report['n_val']}, Test={cohort_split.qc_report['n_test']}"
    )

    dl_train, dl_val, dl_test, _, _, ds_test = build_monai_dataloaders(
        cohort_split,
        img_size=cfg.img_size,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        seed=cfg.seed,
    )

    fig01 = plot_01_cohort_and_qc(cohort_split, fig_dir)
    fig02 = plot_02_monai_augmentation(cohort_split, cfg.img_size, fig_dir)

    print("[2/6] Addestramento CNN (ResNet50 con Transfer Learning)...")
    model_resnet = build_resnet50(
        n_classi=2,
        pretrained=cfg.resnet_pretrained,
        transfer_strategy=cfg.resnet_transfer_strategy,
    )
    resnet_train_info = train_cnn_model(
        model_resnet, dl_train=dl_train, dl_val=dl_val, cfg=cfg, device=device
    )
    print(
        f"      ResNet50 completata in {resnet_train_info['training_time_s']:.1f}s "
        f"(Best Val AUROC = {resnet_train_info['best_val_auc']:.4f})"
    )

    print("[3/6] Addestramento Vision Transformer (ViT-B/16 con LLRD e Progressive Resizing)...")
    model_vit = build_vit_b16(
        img_size=cfg.img_size, n_classi=2, pretrained=cfg.vit_pretrained, in_chans=1
    )
    vit_train_info = train_vit_progressive(
        model_vit,
        train_images=cohort_split.train_images,
        train_labels=cohort_split.train_labels,
        val_images=cohort_split.val_images,
        val_labels=cohort_split.val_labels,
        cfg=cfg,
        device=device,
    )
    print(
        f"      ViT-B/16 completato in {vit_train_info['training_time_s']:.1f}s "
        f"(Best Val AUROC = {vit_train_info['best_val_auc']:.4f})"
    )

    fig03 = plot_03_training_curves(resnet_train_info, vit_train_info, fig_dir)

    print("[4/6] Valutazione sul Test Set e analisi della calibrazione...")
    test_eval_resnet = evaluate_model_on_set(
        model_resnet,
        dl_test,
        device=device,
        threshold=cfg.decision_threshold,
        n_bootstrap=cfg.bootstrap_iterations,
        seed=cfg.seed,
    )
    test_eval_vit = evaluate_model_on_set(
        model_vit,
        dl_test,
        device=device,
        threshold=cfg.decision_threshold,
        n_bootstrap=cfg.bootstrap_iterations,
        seed=cfg.seed,
    )

    fig04 = plot_04_discrimination_and_confusion(test_eval_resnet, test_eval_vit, fig_dir)

    cal_resnet = analyze_model_calibration(
        test_eval_resnet["y_true"], test_eval_resnet["y_prob"], n_bins=cfg.calibration_bins
    )
    cal_vit = analyze_model_calibration(
        test_eval_vit["y_true"], test_eval_vit["y_prob"], n_bins=cfg.calibration_bins
    )
    fig05 = plot_05_calibration(
        cal_resnet, cal_vit, test_eval_resnet["y_prob"], test_eval_vit["y_prob"], fig_dir
    )

    print("[5/6] Generazione mappe di spiegabilità (Grad-CAM, SHAP, LIME) e audit dei bias...")
    explain_visuals = generate_explainability_maps(
        model_cnn=model_resnet,
        ds_test=ds_test,
        device=device,
        n_samples=cfg.n_explain_samples,
        shap_bg_size=cfg.shap_background_samples,
        lime_samples=cfg.lime_num_samples,
        seed=cfg.seed,
    )
    fig06 = plot_06_explainability_gradcam_shap_lime(explain_visuals, fig_dir)

    best_is_resnet = test_eval_resnet["auroc"] >= test_eval_vit["auroc"]
    best_model_name = "ResNet50" if best_is_resnet else "ViT-B/16"
    best_model_obj = model_resnet if best_is_resnet else model_vit
    best_probs = test_eval_resnet["y_prob"] if best_is_resnet else test_eval_vit["y_prob"]

    df_fairness, disparity_summary = evaluate_subgroup_fairness(
        y_true=test_eval_resnet["y_true"],
        y_prob=best_probs,
        metadata=cohort_split.test_meta,
        threshold=cfg.decision_threshold,
    )
    fig07 = plot_07_fairness_subgroups(df_fairness, disparity_summary, fig_dir)

    print(f"[6/6] Costruzione MONAI Application Package (MAP) e simulazione PACS ({best_model_name})...")
    map_results = run_map_end_to_end_simulation(
        model_best=best_model_obj,
        model_name=best_model_name,
        test_images=cohort_split.test_images,
        test_meta=cohort_split.test_meta,
        cfg=cfg,
        out_dir=map_dir,
        device=device,
    )

    pd.DataFrame([cohort_split.qc_report]).to_csv(out_path / "qc_summary.csv", index=False)

    df_comparison = pd.DataFrame(
        [
            {
                "Modello": "ResNet50 (CNN)",
                "AUROC": test_eval_resnet["auroc"],
                "AUROC_CI95_Low": test_eval_resnet["auroc_ci95"][0],
                "AUROC_CI95_High": test_eval_resnet["auroc_ci95"][1],
                "AUPRC": test_eval_resnet["auprc"],
                "Brier_Score": cal_resnet["brier_score"],
                "ECE": cal_resnet["ece"],
                "MCE": cal_resnet["mce"],
                "Calibration_Intercept": cal_resnet["calibration_intercept"],
                "Calibration_Slope": cal_resnet["calibration_slope"],
                "Accuracy": test_eval_resnet["accuracy"],
                "F1_Score": test_eval_resnet["f1_score"],
                "Sensitivity_TPR": test_eval_resnet["sensitivity"],
                "Specificity_TNR": test_eval_resnet["specificity"],
                "PPV": test_eval_resnet["ppv"],
                "NPV": test_eval_resnet["npv"],
                "Training_Time_s": resnet_train_info["training_time_s"],
                "Inference_Latency_ms": test_eval_resnet["latency_ms_per_image"],
                "Total_Params": test_eval_resnet["total_params"],
                "Trainable_Params": test_eval_resnet["trainable_params"],
            },
            {
                "Modello": "ViT-B/16 (Transformer)",
                "AUROC": test_eval_vit["auroc"],
                "AUROC_CI95_Low": test_eval_vit["auroc_ci95"][0],
                "AUROC_CI95_High": test_eval_vit["auroc_ci95"][1],
                "AUPRC": test_eval_vit["auprc"],
                "Brier_Score": cal_vit["brier_score"],
                "ECE": cal_vit["ece"],
                "MCE": cal_vit["mce"],
                "Calibration_Intercept": cal_vit["calibration_intercept"],
                "Calibration_Slope": cal_vit["calibration_slope"],
                "Accuracy": test_eval_vit["accuracy"],
                "F1_Score": test_eval_vit["f1_score"],
                "Sensitivity_TPR": test_eval_vit["sensitivity"],
                "Specificity_TNR": test_eval_vit["specificity"],
                "PPV": test_eval_vit["ppv"],
                "NPV": test_eval_vit["npv"],
                "Training_Time_s": vit_train_info["training_time_s"],
                "Inference_Latency_ms": test_eval_vit["latency_ms_per_image"],
                "Total_Params": test_eval_vit["total_params"],
                "Trainable_Params": test_eval_vit["trainable_params"],
            },
        ]
    )
    df_comparison.to_csv(out_path / "model_comparison.csv", index=False)
    df_fairness.to_csv(out_path / "subgroup_fairness.csv", index=False)

    summary_payload: dict[str, Any] = {
        "config": cfg.to_dict(),
        "device_used": str(device),
        "dataset_and_qc": cohort_split.qc_report,
        "gdpr_compliance_audit": cohort_split.gdpr_audit,
        "models": {
            "resnet50": {
                "training": resnet_train_info,
                "test_evaluation": _strip_heavy_arrays(test_eval_resnet),
                "calibration": cal_resnet,
            },
            "vit_b16": {
                "training": vit_train_info,
                "test_evaluation": _strip_heavy_arrays(test_eval_vit),
                "calibration": cal_vit,
            },
        },
        "explainability": {
            "explained_cases": [
                {
                    "test_index": v["test_index"],
                    "true_label": v["true_label"],
                    "prob_positive": v["prob_positive"],
                }
                for v in explain_visuals
            ],
        },
        "fairness_and_bias_audit": {
            "evaluated_model": best_model_name,
            "disparity_by_attribute": disparity_summary,
            "subgroups": df_fairness.to_dict(orient="records"),
        },
        "monai_application_package": map_results,
        "figures": [fig01, fig02, fig03, fig04, fig05, fig06, fig07],
    }

    with open(out_path / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2, ensure_ascii=False)

    print(f"Pipeline completata. Artefatti salvati in: {out_path.resolve()}")
    return summary_payload
