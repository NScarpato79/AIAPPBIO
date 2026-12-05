"""Contratto di input e artefatto persistito, senza avviare la UI."""

from pathlib import Path

import pandas as pd
import pytest

from icu_course.inference import (
    features_from_hourly,
    load_release_artifact,
    predict_demo,
    save_release_artifact,
    validate_hourly_table,
)
from icu_course.pipeline import build_cohort, load_vitals, make_features
from icu_course.settings import DEFAULTS, using_protocol
from icu_course.ui import build_app, example_table

PROJECT = Path(__file__).resolve().parents[1]
DATA = PROJECT / "data/mimic-iv-demo-2.2"


# Verifica che la tabella di esempio sia valida e che gli input non ammessi siano respinti.
def test_hourly_input_validation():
    sample = example_table()
    assert len(validate_hourly_table(sample)) == 6
    with pytest.raises(ValueError, match="ore"):
        validate_hourly_table(sample.assign(hour=[0, 1, 2, 3, 4, 4]))
    with pytest.raises(ValueError, match="fuori intervallo"):
        validate_hourly_table(sample.assign(sbp=[3000] * 6))
    with pytest.raises(ValueError, match="non numerici"):
        validate_hourly_table(sample.assign(sbp=["errore"] * 6))
    with pytest.raises(ValueError, match="almeno una"):
        validate_hourly_table(
            pd.DataFrame({"hour": range(6), **{c: [None] * 6 for c in sample.columns[1:]}})
        )
    with pytest.raises(ValueError, match="Età"):
        features_from_hourly(12, "F", sample)
    with pytest.raises(ValueError, match="Sesso"):
        features_from_hourly(60, "X", sample)


# Prova salvataggio, caricamento e inferenza e verifica il rifiuto di un modello alterato.
def test_release_artifact_and_prediction_roundtrip(tmp_path):
    cohort = build_cohort(DATA)
    frame = make_features(cohort, load_vitals(DATA, cohort))
    meta = save_release_artifact(frame, tmp_path)
    model, loaded = load_release_artifact(tmp_path)
    risk, quality = predict_demo(65, "F", example_table(), model, loaded)
    assert 0 <= risk <= 1
    assert "imputazione" in quality
    assert meta["training_rows"] == 97
    legacy = {
        key: value
        for key, value in loaded.items()
        if key not in {"early_hours", "forward_fill_hours", "bounds"}
    }
    with using_protocol({"EARLY_HOURS": 4}):
        assert predict_demo(65, "F", example_table(6), model, legacy) == (risk, quality)
    app = build_app(tmp_path)
    assert len(app.fns) >= 1
    (tmp_path / "model.joblib").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="Impronta"):
        load_release_artifact(tmp_path)


# Verifica finestra, propagazione e limiti del modello anche fuori dal contesto di addestramento.
def test_prediction_uses_saved_preprocessing(tmp_path):
    settings = {
        "EARLY_HOURS": 4,
        "FORWARD_FILL_HOURS": 0,
        "BOUNDS": {**DEFAULTS["BOUNDS"], "heart_rate": (50, 150)},
    }
    sample = example_table(4)
    sample.loc[3, "sbp"] = float("nan")
    with using_protocol(settings):
        cohort = build_cohort(DATA, hours=4)
        frame = make_features(cohort, load_vitals(DATA, cohort), hours=4)
        save_release_artifact(frame, tmp_path)
        expected = features_from_hourly(65, "F", sample)
    model, meta = load_release_artifact(tmp_path)
    predictors = expected[meta["feature_columns"]]
    risk, quality = predict_demo(65, "F", sample, model, meta)
    assert risk == pytest.approx(model.predict_proba(predictors)[0, 1])
    assert quality.startswith(f"{predictors.isna().sum(axis=1).iloc[0]} feature")
    with pytest.raises(ValueError, match="4 righe"):
        predict_demo(65, "F", example_table(6), model, meta)
    with pytest.raises(ValueError, match="heart_rate"):
        predict_demo(65, "F", sample.assign(heart_rate=160), model, meta)
    del meta["bounds"]
    with pytest.raises(ValueError, match="incompleto"):
        predict_demo(65, "F", sample, model, meta)


# Verifica che l’inferenza rifiuti uno schema di predittori incompatibile con il modello.
def test_wrong_feature_schema_rejected(tmp_path):
    cohort = build_cohort(DATA)
    frame = make_features(cohort, load_vitals(DATA, cohort))
    save_release_artifact(frame, tmp_path)
    model, meta = load_release_artifact(tmp_path)
    meta["feature_columns"] = ["age"]
    with pytest.raises(ValueError, match="Schema"):
        predict_demo(65, "F", example_table(), model, meta)
