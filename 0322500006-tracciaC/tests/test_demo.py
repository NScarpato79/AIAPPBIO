# Test di integrazione su MIMIC-IV Demo, attivi con ICU_DEMO=1.

import os
from zipfile import ZipFile

import numpy as np
import pytest
from scipy.special import expit

from icu24.export import archive
from icu24.simulator import scenario
from icu24.study import run

pytestmark = pytest.mark.skipif(
    os.getenv("ICU_DEMO") != "1", reason="Impostare ICU_DEMO=1 per la demo"
)


@pytest.fixture(scope="module")
def result():
    return run()


def test_selection(result):
    assert (len(result.y), result.y.sum(), len(result.domains.dropna())) == (85, 10, 17)
    assert result.flow.sum() == 140
    assert result.variants.modificati.tolist() == [0, 68, 10]


def test_folds(result):
    assert len(result.folds) == 15 and result.folds.n.eq(17).all()
    assert result.folds.eventi.eq(2).all() and result.oof.index.is_unique
    assert result.shap.shape == (85, 15)
    np.testing.assert_allclose(expit(result.shap.sum(axis=1)), result.oof.XGBoost, atol=2e-6)


def test_primary(result):
    assert result.scores.loc["SOFA + logit", "AUC-ROC"] == pytest.approx(0.746667, abs=1e-5)
    assert result.scores.loc["SOFA + logit", "Brier"] == pytest.approx(0.101176, abs=1e-5)
    assert result.groups.query("Asse == 'Età'").Gruppo.tolist() == ["Soppresso"]


def test_mask(result):
    assert result.masking.loc["creat", "Osservati"] == 85
    assert result.masking.loc["creat", "Scarto assoluto pp"] > 0
    assert result.coverage[0].le(result.coverage[2]).all().all()


def test_simulator(result):
    assert scenario(result.models)["Δ pp"].eq(0).all()
    masked = scenario(result.models, creat=5, hidden=["Creatinina"])
    assert masked["Δ pp"].abs().sum() > 0


def test_export(result, tmp_path):
    with ZipFile(archive(result, tmp_path / "out.zip")) as z:
        assert set(z.namelist()) == {
            s + ".csv"
            for s in (
                "metriche",
                "lacune",
                "sensibilita",
                "bootstrap",
                "regole",
                "mascheramento",
                "shap_globale",
                "domini",
                "coorte",
            )
        } | {"prestazioni.png"}
        assert z.testzip() is None
        for file in z.namelist():
            if file.endswith(".csv"):
                csv = z.read(file).decode()
                assert len(csv.splitlines()) <= 15
                assert not any(word in csv for word in ["stay", "subject_id", "person", "hadm_id"])


def test_windows():
    from pathlib import Path

    from icu24.windows import paired_windows

    counts, table, diff = paired_windows(Path("/tmp/icu24-demo"))
    assert counts == (53, 9) and len(table) == 6
    wide = table.Brier.unstack()
    np.testing.assert_allclose(diff["Δ Brier"].sort_index(), wide[48] - wide[24])
