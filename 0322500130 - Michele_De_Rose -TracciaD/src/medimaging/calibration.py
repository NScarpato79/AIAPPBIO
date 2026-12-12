"""
Analisi della calibrazione delle probabilità predette (Attività 3 — Traccia D):
Brier Score, Expected Calibration Error (ECE), Maximum Calibration Error (MCE),
intercetta e pendenza di calibrazione, e punti del Reliability Diagram.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.special import logit
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss


def compute_ece_and_mce(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Calcola ECE e MCE su `n_bins` intervalli uniformi in [0, 1]."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-6, 1.0 - 1e-6)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_indices = np.digitize(y_prob, bin_edges[1:-1], right=False)

    ece = 0.0
    mce = 0.0
    n_total = len(y_true)
    bin_details: list[dict[str, float]] = []

    for b in range(n_bins):
        mask = bin_indices == b
        count = int(mask.sum())
        if count > 0:
            obs_freq = float(y_true[mask].mean())
            mean_conf = float(y_prob[mask].mean())
            gap = abs(obs_freq - mean_conf)
            ece += (count / max(1, n_total)) * gap
            mce = max(mce, gap)
        else:
            obs_freq = float("nan")
            mean_conf = float(0.5 * (bin_edges[b] + bin_edges[b + 1]))
            gap = 0.0

        bin_details.append(
            {
                "bin_low": float(np.round(bin_edges[b], 2)),
                "bin_high": float(np.round(bin_edges[b + 1], 2)),
                "count": count,
                "mean_predicted_prob": float(np.round(mean_conf, 4)) if count > 0 else mean_conf,
                "observed_frequency": float(np.round(obs_freq, 4)) if count > 0 else obs_freq,
                "abs_gap": float(np.round(gap, 4)),
            }
        )

    return {
        "ece": float(np.round(ece, 4)),
        "mce": float(np.round(mce, 4)),
        "bins": bin_details,
    }


def compute_calibration_intercept_and_slope(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> tuple[float, float]:
    """Stima intercetta α e pendenza β della retta logistica di calibrazione."""
    y_true = np.asarray(y_true, dtype=np.int64)
    if len(np.unique(y_true)) < 2:
        return 0.0, 1.0

    clipped = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-4, 1.0 - 1e-4)
    logit_p = logit(clipped).reshape(-1, 1)

    clf = LogisticRegression(C=1e6, solver="lbfgs", max_iter=500)
    clf.fit(logit_p, y_true)
    slope = float(clf.coef_[0, 0])
    intercept = float(clf.intercept_[0])
    return float(np.round(intercept, 4)), float(np.round(slope, 4))


def analyze_model_calibration(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Restituisce tutte le metriche di calibrazione e la curva per il Reliability Diagram."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-6, 1.0 - 1e-6)

    brier = float(brier_score_loss(y_true, y_prob))
    ece_info = compute_ece_and_mce(y_true, y_prob, n_bins=n_bins)
    intercept, slope = compute_calibration_intercept_and_slope(y_true, y_prob)
    frac_pos, mean_pred = calibration_curve(y_true, y_prob, n_bins=n_bins, strategy="uniform")

    return {
        "brier_score": float(np.round(brier, 4)),
        "ece": ece_info["ece"],
        "mce": ece_info["mce"],
        "calibration_intercept": intercept,
        "calibration_slope": slope,
        "reliability_curve": {
            "mean_predicted_prob": [float(np.round(v, 4)) for v in mean_pred],
            "fraction_of_positives": [float(np.round(v, 4)) for v in frac_pos],
        },
        "bins": ece_info["bins"],
    }
