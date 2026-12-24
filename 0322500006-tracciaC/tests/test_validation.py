# Controlla le metriche e la corrispondenza tra modelli e predizioni.

import unittest

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from sklearn.preprocessing import StandardScaler

from icu24 import audit, validation
from icu24.features import FEATURES
from icu24.metrics import calibration, metrics
from icu24.models import LOGIT, candidates
from icu24.validation import validate


class TestValidation(unittest.TestCase):
    def test_constant_pr(self):
        y = pd.Series([0] * 75 + [1] * 10)
        oof = pd.DataFrame({"Prevalenza": np.full(len(y), y.mean())})
        m = metrics(y, oof.Prevalenza)
        self.assertAlmostEqual(m["AP"], y.mean())
        self.assertAlmostEqual(m["AUC-PR"], (1 + y.mean()) / 2)
        self.assertIn("0,559", audit.pr_note(y, oof))
        self.assertIn("preferire AP", audit.pr_note(y, oof))

    def test_metrics_and_small_sample(self):
        m = metrics([0, 1, 1, 0], [0.0, 1.0, 1.0, 0.0])
        self.assertEqual(m["Brier"], 0.0)
        self.assertEqual(m["AUC-ROC"], 1.0)
        self.assertEqual(m["AUC-PR"], 1.0)
        with self.assertRaises(ValueError):
            validate(pd.DataFrame({"age": [30, 40]}), pd.Series([0, 1]))


def test_two_scales():
    m = metrics([0, 1], [0.8, 0.2], [0, 20])
    assert m["AUC-ROC"] == 1 and m["AP"] == 1 and m["Brier"] == pytest.approx(0.64)


def test_calibration_edges():
    bins, ece = calibration([0, 0, 0, 0, 1], [0, 0.05, 0.10, 0.15, 1])
    assert bins.n.tolist() == [1] * 5 and ece == pytest.approx(0.06)


@pytest.mark.parametrize("p", [[1.5], [-0.1], [np.nan], [np.inf], []])
def test_bad_risk(p):
    with pytest.raises(ValueError):
        calibration([0], p)


def test_misaligned_labels():
    with pytest.raises(ValueError, match="allineate"):
        validate(pd.DataFrame(index=[1, 2]), pd.Series([0, 1]))


def test_model_order(monkeypatch):
    # Il nome del modello determina le uscite anche invertendo i candidati.
    rng = np.random.default_rng(42)
    x = pd.DataFrame(rng.normal(size=(30, len(FEATURES))), columns=FEATURES)
    x["SOFA"] = rng.integers(0, 10, len(x))
    y = pd.Series([0, 1] * 15)

    def small_grid(seed):
        specs = candidates(seed)
        for name, spec in specs.items():
            assert isinstance(spec.pipeline["scale"], StandardScaler) == (name == LOGIT)
            # Pochi alberi e una sola combinazione per rendere rapido il test.
            if hasattr(spec.pipeline["model"], "n_estimators"):
                spec.pipeline.set_params(model__n_estimators=5)
            spec.grid.clear()
        return specs

    monkeypatch.setattr(validation, "candidates", small_grid)
    first = validate(x, y)
    monkeypatch.setattr(validation, "candidates", lambda s: dict(reversed(small_grid(s).items())))
    second = validate(x, y)
    pd.testing.assert_frame_equal(first.oof, second.oof)
    pd.testing.assert_frame_equal(first.shap, second.shap)
    np.testing.assert_allclose(expit(second.shap.sum(axis=1)), second.oof.XGBoost, atol=2e-6)
