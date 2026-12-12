"""Test unitari sulle metriche di calibrazione e sulla valutazione dei bias (Fairness)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from medimaging.calibration import analyze_model_calibration
from medimaging.fairness import evaluate_subgroup_fairness


def test_calibration_metrics_bounds() -> None:
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1] * 5, dtype=np.int64)
    y_prob = np.array([0.1, 0.2, 0.15, 0.3, 0.75, 0.85, 0.9, 0.8] * 5, dtype=np.float64)

    cal = analyze_model_calibration(y_true, y_prob, n_bins=5)
    assert 0.0 <= cal["brier_score"] <= 0.25
    assert 0.0 <= cal["ece"] <= 1.0
    assert 0.0 <= cal["mce"] <= 1.0
    assert len(cal["reliability_curve"]["mean_predicted_prob"]) > 0


def test_subgroup_fairness_evaluation() -> None:
    rng = np.random.default_rng(42)
    n = 60
    y_true = rng.integers(0, 2, size=n)
    y_prob = np.clip(0.25 + 0.5 * y_true + rng.normal(0, 0.12, size=n), 0.01, 0.99)
    meta = pd.DataFrame(
        {
            "sex": ["F", "M"] * (n // 2),
            "age_group": (["18-44", "45-67", "68+"] * (n // 3)),
            "scanner_vendor": (["Siemens_Axiom", "GE_Definium", "Philips_DigitalDiagnost"] * (n // 3)),
        }
    )

    df_sub, disp = evaluate_subgroup_fairness(y_true, y_prob, meta, threshold=0.5)
    assert not df_sub.empty
    for attr in ("sex", "age_group", "scanner_vendor"):
        assert attr in disp
        assert 0.0 <= disp[attr]["demographic_parity_diff"] <= 1.0
        assert 0.0 <= disp[attr]["equalized_odds_diff"] <= 1.0
