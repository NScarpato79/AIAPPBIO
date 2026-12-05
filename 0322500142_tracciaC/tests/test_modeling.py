"""Metriche, nested CV e separazione dei predittori."""

from pathlib import Path

import numpy as np
import pytest

from icu_course.modeling import (
    expected_calibration_error,
    feature_columns,
    metrics,
    nested_benchmark,
    paired_reference_metrics,
)
from icu_course.pipeline import build_cohort, load_vitals, make_features

PROJECT = Path(__file__).resolve().parents[1]
DATA = PROJECT / "data/mimic-iv-demo-2.2"


# Confronta le metriche con valori noti e verifica i controlli sulle probabilità.
def test_metrics_are_well_defined():
    result = metrics([0, 1], [0.1, 0.9])
    assert result["auc_roc"] == 1
    assert result["brier"] == pytest.approx(0.01)
    assert result["ece"] == pytest.approx(0.1)
    raw = metrics([0, 1], [0, 2], probabilistic=False)
    assert np.isnan(raw["brier"])
    with pytest.raises(ValueError):
        metrics([0, 1], [0.1, 1.1])
    with pytest.raises(ValueError):
        expected_calibration_error([0], [float("nan")])


# Verifica le predizioni dei fold esterni per paziente e i casi comuni al riferimento.
def test_nested_cv_produces_one_oof_prediction_per_patient():
    cohort = build_cohort(DATA)
    frame = make_features(cohort, load_vitals(DATA, cohort))
    names = feature_columns(frame)
    assert "death_30d" not in names
    assert "subject_id" not in names
    assert "qsofa_vitals_0to2" not in names
    folds, summary, oof = nested_benchmark(frame)
    assert len(folds) == 12  # 3 fold × 4 modelli/riferimenti
    assert oof.index.is_unique
    assert oof[["Regressione logistica L1", "Random Forest", "XGBoost"]].notna().all().all()
    assert oof["qSOFA vitali incompleto"].notna().sum() == 58
    assert set(summary.model) == {
        "Regressione logistica L1",
        "Random Forest",
        "XGBoost",
        "qSOFA vitali incompleto",
    }
    assert np.isnan(summary.loc[summary.model == "qSOFA vitali incompleto", "brier"]).all()
    paired = paired_reference_metrics(frame, oof)
    assert set(paired.n_evaluated) == {58}
    assert paired.events_evaluated.nunique() == 1
    with pytest.raises(ValueError, match="Ordine"):
        paired_reference_metrics(frame, oof.iloc[::-1])
    extended = frame.assign(dod=1, future_measurement=999, hospital_expire_flag=1)
    assert feature_columns(extended) == names


# Verifica che la validazione annidata rifiuti più righe per lo stesso paziente.
def test_duplicate_subjects_are_rejected():
    import pandas as pd

    frame = pd.DataFrame(
        {"subject_id": [1, 1], "death_30d": [0, 1], "age": [40, 70], "qsofa_vitals_0to2": [0, 2]}
    )
    with pytest.raises(ValueError, match="unici"):
        nested_benchmark(frame)


# Verifica sui dati sintetici il confronto con il SOFA e la sua esclusione dai predittori.
def test_synthetic_sofa_branch_is_separate_from_predictors():
    from icu_course.synthetic import make_synthetic_benchmark

    frame = make_synthetic_benchmark(n=120, seed=9)
    assert "sofa_score" not in feature_columns(frame)
    available = frame[["sbp_last", "resp_rate_last"]].notna().all(axis=1)
    assert frame.qsofa_vitals_0to2.notna().equals(available)
    expected = (frame.sbp_last <= 100).astype(int) + (frame.resp_rate_last >= 22).astype(int)
    np.testing.assert_array_equal(frame.loc[available, "qsofa_vitals_0to2"], expected[available])
    _, summary, oof = nested_benchmark(frame)
    assert "SOFA score" in set(summary.model)
    assert oof["SOFA score"].between(0, 1).all()
    assert np.isfinite(summary.loc[summary.model == "SOFA score", "brier"]).all()
    raw = metrics(frame.death_30d, oof["SOFA grezzo"], probabilistic=False)
    assert summary.loc[summary.model == "SOFA score", "auc_roc"].iloc[0] == raw["auc_roc"]
    assert make_synthetic_benchmark(n=120, seed=9).equals(frame)
    with pytest.raises(ValueError):
        make_synthetic_benchmark(n=40)


# Verifica che le metriche rifiutino esiti non binari e input multidimensionali.
@pytest.mark.parametrize(
    "outcome,prob", [([0, 1.2], [0.1, 0.9]), ([0, 2], [0.1, 0.9]), ([[0, 1]], [[0.1, 0.9]])]
)
def test_invalid_outcomes_fail_before_cast(outcome, prob):
    with pytest.raises(ValueError):
        metrics(outcome, prob)


# Verifica che l’ECE rifiuti probabilità fuori intervallo e un numero di fasce nullo.
def test_invalid_ece_arguments():
    with pytest.raises(ValueError):
        expected_calibration_error([0, 1], [0, 1.1])
    with pytest.raises(ValueError):
        expected_calibration_error([0, 1], [0, 1], bins=0)
