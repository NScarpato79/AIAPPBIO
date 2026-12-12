"""
Generazione delle figure per la Relazione Tecnica della Traccia D.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from skimage.segmentation import mark_boundaries

from .data import CohortSplit, build_monai_transforms


plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "figure.titlesize": 12.0,
        "figure.titleweight": "bold",
        "axes.grid": True,
        "grid.alpha": 0.28,
    }
)


def plot_01_cohort_and_qc(split: CohortSplit, out_dir: Path) -> str:
    """Figura 1: Campioni radiografici PneumoniaMNIST e sintesi del Quality Control / Split Paziente."""
    fig = plt.figure(figsize=(12.2, 4.5))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.55, 1.0], wspace=0.28)

    sub_gs = gs[0].subgridspec(2, 3, wspace=0.12, hspace=0.25)
    neg_idx = np.where(split.train_labels == 0)[0][:3]
    pos_idx = np.where(split.train_labels == 1)[0][:3]

    for col, idx in enumerate(neg_idx):
        ax = fig.add_subplot(sub_gs[0, col])
        ax.imshow(split.train_images[idx, 0], cmap="gray", vmin=0, vmax=1)
        ax.set_title(
            f"Classe 0 (Normale)\nPaz.: {split.train_meta.iloc[idx]['patient_pseudo_id'][:8]}",
            fontsize=8.5,
        )
        ax.axis("off")

    for col, idx in enumerate(pos_idx):
        ax = fig.add_subplot(sub_gs[1, col])
        ax.imshow(split.train_images[idx, 0], cmap="gray", vmin=0, vmax=1)
        ax.set_title(
            f"Classe 1 (Polmonite)\nPaz.: {split.train_meta.iloc[idx]['patient_pseudo_id'][:8]}",
            fontsize=8.5,
        )
        ax.axis("off")

    ax_qc = fig.add_subplot(gs[1])
    qc = split.qc_report
    categories = ["Iniziali", "Validati\nQC", "Training\n(70%)", "Validation\n(15%)", "Test\n(15%)"]
    values = [
        qc["n_initial_records"],
        qc["n_passed_qc"],
        qc["n_train"],
        qc["n_val"],
        qc["n_test"],
    ]
    bar_colors = ["#4a6fe3", "#118ab2", "#06d6a0", "#ffd166", "#ef476f"]
    bars = ax_qc.bar(categories, values, color=bar_colors, edgecolor="#1d3557", width=0.58)
    for b, v in zip(bars, values):
        ax_qc.text(
            b.get_x() + b.get_width() / 2.0,
            v + max(values) * 0.02,
            str(v),
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    ax_qc.set_ylim(0, max(values) * 1.16)
    ax_qc.set_ylabel("Numero di esami")
    ax_qc.set_title(f"Quality Control e Split per Paziente\n(Esclusi al QC: {qc['n_total_excluded']} record)")

    fig.suptitle("Coorte Radiografica PneumoniaMNIST (MedMNIST v2) e Controllo di Qualità", y=1.04)
    out_path = out_dir / "01_coorte_medmnist_qc.png"
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def plot_02_monai_augmentation(split: CohortSplit, img_size: int, out_dir: Path) -> str:
    """Figura 2: Confronto tra preprocessing deterministico e Data Augmentation stocastica con MONAI."""
    tf_train, tf_val = build_monai_transforms(img_size=img_size)
    pos_idx = int(np.where(split.train_labels == 1)[0][0])
    sample_img = split.train_images[pos_idx]

    fig, axes = plt.subplots(1, 6, figsize=(13.0, 2.8))
    img_det = tf_val(sample_img).squeeze().numpy()
    axes[0].imshow(img_det, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("Originale\n(MONAI Val)", fontsize=9)
    axes[0].axis("off")

    for i in range(1, 6):
        aug_t = tf_train(sample_img).squeeze().numpy()
        axes[i].imshow(np.clip(aug_t, 0, 1), cmap="gray", vmin=0, vmax=1)
        axes[i].set_title(f"Augmentation #{i}\n(Rot/Flip/Aff/Noise)", fontsize=8.5)
        axes[i].axis("off")

    fig.suptitle("Pipeline di Preprocessing e Data Augmentation con MONAI Transforms", y=1.04)
    out_path = out_dir / "02_monai_augmentation.png"
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def plot_03_training_curves(
    res_train_info: dict[str, Any],
    vit_train_info: dict[str, Any],
    out_dir: Path,
) -> str:
    """Figura 3: Dinamica della Focal Loss e dell'AUROC di validazione per ResNet50 e ViT-B/16."""
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.3))
    h_res = res_train_info["history"]
    h_vit = vit_train_info["history"]

    axes[0].plot(h_res["epoch"], h_res["train_loss"], "o-", color="#1d3557", lw=2, label="ResNet50 — Train Loss")
    axes[0].plot(h_res["epoch"], h_res["val_loss"], "s--", color="#457b9d", lw=1.8, label="ResNet50 — Val Loss")
    axes[0].plot(h_vit["epoch"], h_vit["train_loss"], "^-", color="#d62828", lw=2, label="ViT-B/16 — Train Loss")
    axes[0].plot(h_vit["epoch"], h_vit["val_loss"], "d--", color="#f77f00", lw=1.8, label="ViT-B/16 — Val Loss")
    axes[0].set_xlabel("Epoca di addestramento")
    axes[0].set_ylabel("Focal Loss (γ=2.0)")
    axes[0].set_title("Andamento della Funzione di Costo")
    axes[0].legend(fontsize=8.5)

    axes[1].plot(
        h_res["epoch"],
        h_res["val_auc"],
        "o-",
        color="#1d3557",
        lw=2.2,
        label=f"ResNet50 (Best Val AUC = {res_train_info['best_val_auc']:.4f})",
    )
    axes[1].plot(
        h_vit["epoch"],
        h_vit["val_auc"],
        "^-",
        color="#d62828",
        lw=2.2,
        label=f"ViT-B/16 (Best Val AUC = {vit_train_info['best_val_auc']:.4f})",
    )
    resolutions = h_vit.get("resolution", [])
    if len(set(resolutions)) > 1:
        first_native_idx = next((i for i, r in enumerate(resolutions) if r == resolutions[-1]), None)
        if first_native_idx is not None and first_native_idx > 0:
            axes[1].axvline(
                h_vit["epoch"][first_native_idx] - 0.5,
                color="#6c757d",
                linestyle=":",
                lw=1.5,
                label=f"Cambio risoluzione {resolutions[0]}px → {resolutions[-1]}px",
            )

    axes[1].set_xlabel("Epoca di addestramento")
    axes[1].set_ylabel("Validation AUROC")
    axes[1].set_ylim(0.45, 1.02)
    axes[1].set_title("Convergenza su Validation Set (AUROC)")
    axes[1].legend(loc="lower right", fontsize=8.5)

    fig.suptitle("Confronto di Addestramento: CNN (ResNet50) vs Vision Transformer (ViT-B/16)", y=1.02)
    fig.tight_layout()
    out_path = out_dir / "03_training_curves_cnn_vit.png"
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def plot_04_discrimination_and_confusion(
    eval_resnet: dict[str, Any],
    eval_vit: dict[str, Any],
    out_dir: Path,
) -> str:
    """Figura 4: Curve ROC, Curve Precision-Recall e Matrici di Confusione sul Test Set."""
    fig, axes = plt.subplots(1, 4, figsize=(15.0, 3.8))

    axes[0].plot(
        eval_resnet["roc_curve"]["fpr"],
        eval_resnet["roc_curve"]["tpr"],
        color="#1d3557",
        lw=2.2,
        label=f"ResNet50 (AUC={eval_resnet['auroc']:.3f})",
    )
    axes[0].plot(
        eval_vit["roc_curve"]["fpr"],
        eval_vit["roc_curve"]["tpr"],
        color="#d62828",
        lw=2.2,
        label=f"ViT-B/16 (AUC={eval_vit['auroc']:.3f})",
    )
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5, lw=1.0, label="Casuale (0.500)")
    axes[0].set_xlabel("1 - Specificità (FPR)")
    axes[0].set_ylabel("Sensibilità (TPR)")
    axes[0].set_title("Curva ROC (Test Set)")
    axes[0].legend(loc="lower right", fontsize=8)

    axes[1].plot(
        eval_resnet["pr_curve"]["recall"],
        eval_resnet["pr_curve"]["precision"],
        color="#1d3557",
        lw=2.2,
        label=f"ResNet50 (AP={eval_resnet['auprc']:.3f})",
    )
    axes[1].plot(
        eval_vit["pr_curve"]["recall"],
        eval_vit["pr_curve"]["precision"],
        color="#d62828",
        lw=2.2,
        label=f"ViT-B/16 (AP={eval_vit['auprc']:.3f})",
    )
    axes[1].set_xlabel("Richiamo / Sensibilità")
    axes[1].set_ylabel("Precisione (PPV)")
    axes[1].set_title("Curva Precision-Recall")
    axes[1].legend(loc="lower left", fontsize=8)

    for ax, name, ev, cmap_name in [
        (axes[2], "ResNet50", eval_resnet, "Blues"),
        (axes[3], "ViT-B/16", eval_vit, "OrRd"),
    ]:
        cm = np.array(ev["confusion_matrix"]["matrix"])
        ax.imshow(cm, cmap=cmap_name)
        ax.set_title(f"Confusion Matrix — {name}\n(Acc={ev['accuracy']:.3f}, F1={ev['f1_score']:.3f})")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Normale (0)", "Polm. (1)"])
        ax.set_yticklabels(["Normale (0)", "Polm. (1)"])
        ax.set_xlabel("Classe Predetta")
        ax.set_ylabel("Classe Reale")
        ax.grid(False)
        for r in range(2):
            for c in range(2):
                ax.text(
                    c,
                    r,
                    str(cm[r, c]),
                    ha="center",
                    va="center",
                    fontsize=11,
                    fontweight="bold",
                    color="white" if cm[r, c] > cm.max() * 0.55 else "black",
                )

    fig.suptitle("Confronto Discriminativo sul Test Set Indipendente: ResNet50 vs ViT-B/16", y=1.03)
    fig.tight_layout()
    out_path = out_dir / "04_discriminazione_roc_pr_cm.png"
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def plot_05_calibration(
    cal_resnet: dict[str, Any],
    cal_vit: dict[str, Any],
    prob_resnet: np.ndarray,
    prob_vit: np.ndarray,
    out_dir: Path,
) -> str:
    """Figura 5: Reliability Diagram e distribuzione delle probabilità predette sul Test Set."""
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4))

    axes[0].plot([0, 1], [0, 1], "k--", lw=1.2, label="Calibrazione ideale")
    axes[0].plot(
        cal_resnet["reliability_curve"]["mean_predicted_prob"],
        cal_resnet["reliability_curve"]["fraction_of_positives"],
        "o-",
        color="#1d3557",
        lw=2.2,
        label=f"ResNet50 (Brier={cal_resnet['brier_score']:.4f}, ECE={cal_resnet['ece']:.4f})",
    )
    axes[0].plot(
        cal_vit["reliability_curve"]["mean_predicted_prob"],
        cal_vit["reliability_curve"]["fraction_of_positives"],
        "^-",
        color="#d62828",
        lw=2.2,
        label=f"ViT-B/16 (Brier={cal_vit['brier_score']:.4f}, ECE={cal_vit['ece']:.4f})",
    )
    axes[0].set_xlabel("Probabilità Predetta Media")
    axes[0].set_ylabel("Frequenza Osservata dell'Esito")
    axes[0].set_xlim(-0.02, 1.02)
    axes[0].set_ylim(-0.02, 1.02)
    axes[0].set_title("Reliability Diagram (Curve di Calibrazione)")
    axes[0].legend(loc="upper left", fontsize=8.5)

    bins = np.linspace(0.0, 1.0, 11)
    axes[1].hist(prob_resnet, bins=bins, alpha=0.55, color="#1d3557", edgecolor="white", label="ResNet50")
    axes[1].hist(prob_vit, bins=bins, alpha=0.55, color="#d62828", edgecolor="white", label="ViT-B/16")
    axes[1].set_xlabel("Probabilità predetta di Polmonite")
    axes[1].set_ylabel("Numero di casi nel Test Set")
    axes[1].set_title("Distribuzione delle Probabilità Predette")
    axes[1].legend(loc="upper center", fontsize=8.5)

    fig.suptitle("Analisi della Calibrazione Probabilistica sul Test Set Indipendente", y=1.02)
    fig.tight_layout()
    out_path = out_dir / "05_calibrazione.png"
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def plot_06_explainability_gradcam_shap_lime(
    explain_visuals: list[dict[str, Any]],
    out_dir: Path,
) -> str:
    """Figura 6: Confronto visivo su casi del Test Set tra Grad-CAM (MONAI), SHAP e LIME."""
    n_rows = min(3, len(explain_visuals))
    fig, axes = plt.subplots(n_rows, 4, figsize=(13.2, 3.1 * n_rows))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for r in range(n_rows):
        vis = explain_visuals[r]
        img = vis["image_2d"]
        gcam = vis["gradcam_map"]
        shap_m = vis["shap_map"]
        lime_m = vis["lime_map"]
        segs = vis["lime_segments"]
        lbl = vis["true_label"]

        axes[r, 0].imshow(img, cmap="gray", vmin=0, vmax=1)
        axes[r, 0].set_title(
            f"Caso #{vis['test_index']} — Reale: Classe {lbl}\nP(Polmonite) = {vis['prob_positive']:.3f}",
            fontsize=8.8,
        )
        axes[r, 0].axis("off")

        axes[r, 1].imshow(img, cmap="gray", vmin=0, vmax=1)
        axes[r, 1].imshow(gcam, cmap="jet", alpha=0.46, vmin=0, vmax=1)
        axes[r, 1].set_title("Grad-CAM (MONAI)\nResNet50 `1.layer4`", fontsize=8.8)
        axes[r, 1].axis("off")

        axes[r, 2].imshow(img, cmap="gray", vmin=0, vmax=1)
        axes[r, 2].imshow(shap_m, cmap="coolwarm", alpha=0.55, vmin=0, vmax=1)
        axes[r, 2].set_title("SHAP (`GradientExplainer`)\nValori di Shapley locali", fontsize=8.8)
        axes[r, 2].axis("off")

        img_bound = mark_boundaries(np.stack([img, img, img], axis=-1), segs, color=(0.2, 0.85, 0.6))
        axes[r, 3].imshow(img_bound)
        axes[r, 3].imshow(lime_m, cmap="YlOrRd", alpha=0.48, vmin=0, vmax=1)
        axes[r, 3].set_title("LIME (`LimeImageExplainer`)\nSuperpixel SLIC", fontsize=8.8)
        axes[r, 3].axis("off")

    fig.suptitle("Interpretabilità Post-Hoc delle Predizioni: Grad-CAM, SHAP e LIME", y=1.02)
    fig.tight_layout()
    out_path = out_dir / "06_gradcam_shap_lime.png"
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def plot_07_fairness_subgroups(
    df_fairness: pd.DataFrame,
    disparity_summary: dict[str, Any],
    out_dir: Path,
) -> str:
    """Figura 7: Prestazioni stratificate e indici di disparità algoritmica per sesso, età e scanner."""
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.4))

    labels = [f"{r['attribute']}:\n{r['subgroup']}" for _, r in df_fairness.iterrows()]
    x = np.arange(len(labels))
    w = 0.26

    axes[0].bar(x - w, df_fairness["auroc"], width=w, color="#1d3557", label="AUROC")
    axes[0].bar(x, df_fairness["tpr_sensitivity"], width=w, color="#2a9d8f", label="Sensibilità (TPR)")
    axes[0].bar(x + w, df_fairness["ppv_predictive_parity"], width=w, color="#e76f51", label="PPV")
    axes[0].axhline(0.85, color="#6c757d", linestyle="--", lw=1.1, label="Riferimento (0.85)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=7.5, rotation=20, ha="right")
    axes[0].set_ylim(0, 1.12)
    axes[0].set_ylabel("Valore metrica")
    axes[0].set_title("Prestazioni Disaggregate per Sottogruppo")
    axes[0].legend(loc="lower right", fontsize=8)

    attrs = list(disparity_summary.keys())
    x_a = np.arange(len(attrs))
    dp_vals = [disparity_summary[a]["demographic_parity_diff"] for a in attrs]
    eo_vals = [disparity_summary[a]["equalized_odds_diff"] for a in attrs]
    ppv_vals = [disparity_summary[a]["predictive_parity_ppv_diff"] for a in attrs]

    axes[1].bar(x_a - w, dp_vals, width=w, color="#457b9d", label="Δ Parità Demografica (ΔDP)")
    axes[1].bar(x_a, eo_vals, width=w, color="#d62828", label="Δ Equalized Odds (ΔEO)")
    axes[1].bar(x_a + w, ppv_vals, width=w, color="#f4a261", label="Δ Parità Predittiva (ΔPPV)")
    axes[1].set_xticks(x_a)
    axes[1].set_xticklabels(attrs, fontsize=9)
    axes[1].set_ylim(0, max(0.25, max(eo_vals + dp_vals + [0.18]) * 1.25))
    axes[1].set_ylabel("Differenza massima tra sottogruppi")
    axes[1].set_title("Indici di Disparità Algoritmica (Fairness)")
    axes[1].legend(loc="upper right", fontsize=8)

    fig.suptitle("Valutazione dei Bias e dell'Equità Algoritmica per Sesso, Età e Scanner", y=1.02)
    fig.tight_layout()
    out_path = out_dir / "07_fairness_sottogruppi.png"
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)
