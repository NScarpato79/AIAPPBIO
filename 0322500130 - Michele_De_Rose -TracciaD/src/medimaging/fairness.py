"""
Valutazione dei bias algoritmici e delle metriche formali di equità (Fairness)
per sottogruppi demografici e strumentali (`sex`, `age_group`, `scanner_vendor`).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, confusion_matrix, roc_auc_score


def evaluate_subgroup_fairness(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metadata: pd.DataFrame,
    protected_attributes: tuple[str, ...] = ("sex", "age_group", "scanner_vendor"),
    threshold: float = 0.5,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Calcola le prestazioni disaggregate per sottogruppo e i tre criteri di fairness:
    Parità Demografica (ΔDP), Equalized Odds (ΔEO) e Parità Predittiva (ΔPPV).
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    y_pred = (y_prob >= threshold).astype(np.int64)

    rows: list[dict[str, Any]] = []
    disparity_summary: dict[str, Any] = {}

    for attr in protected_attributes:
        if attr not in metadata.columns:
            continue

        attr_values = sorted(metadata[attr].astype(str).unique().tolist())
        pos_rates: list[float] = []
        tprs: list[float] = []
        fprs: list[float] = []
        ppvs: list[float] = []
        aurocs: list[float] = []

        for val in attr_values:
            mask = (metadata[attr].astype(str) == val).to_numpy()
            n_sub = int(mask.sum())
            if n_sub < 4:
                continue

            yt = y_true[mask]
            yp = y_prob[mask]
            yd = y_pred[mask]

            auroc = float(roc_auc_score(yt, yp)) if len(np.unique(yt)) > 1 else 0.5
            brier = float(brier_score_loss(yt, yp))

            cm = confusion_matrix(yt, yd, labels=[0, 1])
            tn, fp, fn, tp = (int(v) for v in cm.ravel())

            tpr = float(tp / max(1, tp + fn))
            fpr = float(fp / max(1, fp + tn))
            ppv = float(tp / max(1, tp + fp))
            pos_rate = float(yd.mean())
            prevalence = float(yt.mean())

            pos_rates.append(pos_rate)
            tprs.append(tpr)
            fprs.append(fpr)
            ppvs.append(ppv)
            aurocs.append(auroc)

            rows.append(
                {
                    "attribute": attr,
                    "subgroup": val,
                    "n": n_sub,
                    "prevalence": float(np.round(prevalence, 4)),
                    "positive_pred_rate": float(np.round(pos_rate, 4)),
                    "auroc": float(np.round(auroc, 4)),
                    "brier_score": float(np.round(brier, 4)),
                    "tpr_sensitivity": float(np.round(tpr, 4)),
                    "fpr": float(np.round(fpr, 4)),
                    "specificity": float(np.round(1.0 - fpr, 4)),
                    "ppv_predictive_parity": float(np.round(ppv, 4)),
                }
            )

        if len(pos_rates) >= 2:
            dp_diff = float(max(pos_rates) - min(pos_rates))
            tpr_diff = float(max(tprs) - min(tprs))
            fpr_diff = float(max(fprs) - min(fprs))
            eo_diff = float(max(tpr_diff, fpr_diff))
            ppv_diff = float(max(ppvs) - min(ppvs))
            auroc_gap = float(max(aurocs) - min(aurocs))
        else:
            dp_diff = tpr_diff = fpr_diff = eo_diff = ppv_diff = auroc_gap = 0.0

        disparity_summary[attr] = {
            "demographic_parity_diff": float(np.round(dp_diff, 4)),
            "equal_opportunity_tpr_diff": float(np.round(tpr_diff, 4)),
            "fpr_diff": float(np.round(fpr_diff, 4)),
            "equalized_odds_diff": float(np.round(eo_diff, 4)),
            "predictive_parity_ppv_diff": float(np.round(ppv_diff, 4)),
            "auroc_max_gap": float(np.round(auroc_gap, 4)),
        }

    return pd.DataFrame(rows), disparity_summary
