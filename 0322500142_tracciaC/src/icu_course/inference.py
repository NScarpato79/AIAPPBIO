"""Contratto di inferenza per la demo Gradio.

La UI riceve una riga di misure fittizie per ogni ora della finestra precoce.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost

from icu_course import __version__
from icu_course.modeling import feature_columns, fit_release_model
from icu_course.pipeline import make_features
from icu_course.settings import protocol, using_protocol

VITAL_COLUMNS = ["heart_rate", "sbp", "resp_rate", "spo2", "map"]
INPUT_COLUMNS = ["hour", *VITAL_COLUMNS]


# Controlla colonne, ore e plausibilità delle misure, poi ordina le righe per ora.
def validate_hourly_table(table: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(table, pd.DataFrame):
        table = pd.DataFrame(table, columns=INPUT_COLUMNS)
    if list(table.columns) != INPUT_COLUMNS or len(table) != protocol()["EARLY_HOURS"]:
        raise ValueError(
            f"Servono {protocol()['EARLY_HOURS']} righe con le colonne {INPUT_COLUMNS}"
        )
    try:
        numeric = table.apply(pd.to_numeric, errors="coerce")
    except (TypeError, ValueError) as exc:
        raise ValueError("La tabella contiene valori non numerici") from exc
    invalid = numeric.isna() & table.apply(
        lambda col: col.map(lambda value: pd.notna(value) and str(value).strip() != "")
    )
    if invalid.any().any():
        raise ValueError("La tabella contiene valori non numerici")
    if numeric["hour"].isna().any() or sorted(numeric["hour"].tolist()) != list(
        range(protocol()["EARLY_HOURS"])
    ):
        raise ValueError(
            "Le ore devono coprire la finestra scelta, partendo da zero e senza duplicati"
        )
    if np.isinf(numeric.to_numpy(dtype=float)).any():
        raise ValueError("Non sono ammessi valori infiniti")
    for column, (low, high) in protocol()["BOUNDS"].items():
        observed = numeric[column].dropna()
        if not observed.between(low, high).all():
            raise ValueError(f"{column}: valore fuori intervallo tecnico {low}–{high}")
    if numeric[VITAL_COLUMNS].notna().sum().sum() == 0:
        raise ValueError("Inserire almeno una misura vitale")
    return numeric.sort_values("hour").reset_index(drop=True)


# Trasforma età, sesso e misure orarie nei predittori usati dal modello.
def features_from_hourly(age: float, sex: str, table: pd.DataFrame) -> pd.DataFrame:
    try:
        age = float(age)
    except (TypeError, ValueError) as exc:
        raise ValueError("Età numerica richiesta") from exc
    if not np.isfinite(age) or not 18 <= age <= 110:
        raise ValueError("Età ammessa: 18–110 anni")
    if sex not in {"F", "M"}:
        raise ValueError("Sesso registrato ammesso: F o M")
    table = validate_hourly_table(table)
    start = pd.Timestamp("2020-01-01 00:00:00")
    cohort = pd.DataFrame(
        [
            {
                "subject_id": 1,
                "stay_id": 1,
                "intime": start,
                "age": age,
                "gender": sex,
                "death_30d": 0,
            }
        ]
    )
    records = []
    for rec in table.itertuples(index=False):
        for variable in VITAL_COLUMNS:
            value = getattr(rec, variable)
            if pd.notna(value):
                records.append(
                    {
                        "stay_id": 1,
                        "charttime": start + pd.Timedelta(hours=int(rec.hour)),
                        "variable": variable,
                        "measurement_value": float(value),
                    }
                )
    events = pd.DataFrame(
        records, columns=["stay_id", "charttime", "variable", "measurement_value"]
    )
    return make_features(cohort, events, hours=protocol()["EARLY_HOURS"])


# Legge le versioni importate anche quando XGBoost proviene dal pacchetto CPU.
def _runtime_versions() -> dict[str, str]:
    return {
        "scikit-learn": sklearn.__version__,
        "xgboost": xgboost.__version__,
        "numpy": np.__version__,
    }


# Addestra il modello finale e lo salva insieme ai metadati e all’impronta SHA-256.
def save_release_artifact(frame: pd.DataFrame, directory: str | Path) -> dict:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    model = fit_release_model(frame)
    model_file = directory / "model.joblib"
    joblib.dump(model, model_file)
    digest = hashlib.sha256(model_file.read_bytes()).hexdigest()
    meta = {
        "model_version": __version__,
        "early_hours": protocol()["EARLY_HOURS"],
        "forward_fill_hours": protocol()["FORWARD_FILL_HOURS"],
        "bounds": {k: list(v) for k, v in protocol()["BOUNDS"].items()},
        "model_type": "XGBoost fit sul MIMIC-IV Demo v2.2",
        "model_sha256": digest,
        "feature_columns": feature_columns(frame),
        "training_rows": int(len(frame)),
        "training_events": int(frame.death_30d.sum()),
        "clinical_use": False,
        "runtime": _runtime_versions(),
    }
    (directory / "metadata.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return meta


# Controlla integrità e compatibilità prima di caricare il modello e i suoi metadati.
def load_release_artifact(directory: str | Path):
    directory = Path(directory)
    meta = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    model_file = directory / "model.joblib"
    if meta.get("model_sha256") != hashlib.sha256(model_file.read_bytes()).hexdigest():
        raise ValueError("Impronta del modello non valida")
    if meta.get("model_version") != __version__ or meta.get("clinical_use") is not False:
        raise ValueError("Manifest incompatibile")
    runtime = _runtime_versions()
    for name in ("scikit-learn", "xgboost"):
        if meta.get("runtime", {}).get(name) != runtime[name]:
            raise ValueError(f"Versione {name} incompatibile: rigenerare l'artefatto")
    # joblib usa pickle: caricare solo file locali prodotti da questa pipeline.
    return joblib.load(model_file), meta


# Ricostruisce i predittori con il protocollo del modello e restituisce stima e qualità dei dati.
def predict_demo(age: float, sex: str, table: pd.DataFrame, model, meta: dict) -> tuple[float, str]:
    keys = {"early_hours", "forward_fill_hours", "bounds"}
    present = keys.intersection(meta)
    if present and present != keys:
        raise ValueError("Il manifest contiene un protocollo di preprocessing incompleto")
    # I primi modelli, privi dei tre campi, usavano esclusivamente il protocollo standard.
    with using_protocol({key.upper(): meta[key] for key in present}):
        frame = features_from_hourly(age, sex, table)
    names = meta["feature_columns"]
    if names != feature_columns(frame):
        raise ValueError("Schema delle feature incompatibile con l'artefatto")
    risk = float(model.predict_proba(frame[names])[:, 1][0])
    if not np.isfinite(risk) or not 0 <= risk <= 1:
        raise RuntimeError("Il modello ha restituito una probabilità non valida")
    missing = int(frame[names].isna().sum(axis=1).iloc[0])
    return risk, f"{missing} feature aggregate mancanti; imputazione appresa nel fit demo."
