"""Invarianti cliniche e temporali delle feature."""

from pathlib import Path

import pandas as pd
import pytest

from icu_course.pipeline import build_cohort, load_vitals, make_features

PROJECT = Path(__file__).resolve().parents[1]
DATA = PROJECT / "data/mimic-iv-demo-2.2"


# Controlla numerosità, eventi, unicità dei pazienti ed eleggibilità a sei ore.
def test_demo_cohort_is_unique_and_landmarked():
    cohort = build_cohort(DATA)
    assert len(cohort) == 97
    assert int(cohort.death_30d.sum()) == 12
    assert cohort.subject_id.is_unique
    assert (cohort.age >= 18).all()
    assert (cohort.outtime >= cohort.landmark).all()
    assert (cohort.landmark - cohort.intime == pd.Timedelta(hours=6)).all()


# Verifica che una misura successiva alla previsione non influenzi i predittori.
def test_future_measurement_does_not_enter_features():
    start = pd.Timestamp("2026-01-01 00:00")
    cohort = pd.DataFrame(
        [{"subject_id": 1, "stay_id": 2, "intime": start, "gender": "F", "age": 60, "death_30d": 0}]
    )
    events = pd.DataFrame(
        [
            {
                "stay_id": 2,
                "charttime": start + pd.Timedelta(hours=hour),
                "variable": "sbp",
                "measurement_value": value,
            }
            for hour, value in [(0, 110), (5, 90), (7, 50)]
        ]
    )
    x = make_features(cohort, events)
    assert x.sbp_observed_hours.iloc[0] == 2
    assert x.sbp_last.iloc[0] == 90
    assert x.sbp_mean.iloc[0] == pytest.approx(105)  # 0,1,2 -> 110; 5 -> 90
    assert pd.isna(x.qsofa_vitals_0to2.iloc[0])  # FR assente: non equivale a normale


# Verifica che l’ultima misura si propaghi per al massimo due ore e solo in avanti.
def test_forward_fill_stops_after_two_hours_and_does_not_backfill():
    start = pd.Timestamp("2020-01-01")
    cohort = pd.DataFrame(
        [{"subject_id": 1, "stay_id": 1, "intime": start, "gender": "F", "age": 60, "death_30d": 0}]
    )
    events = pd.DataFrame(
        [
            {"stay_id": 1, "charttime": start, "variable": "sbp", "measurement_value": 90},
            {
                "stay_id": 1,
                "charttime": start + pd.Timedelta(hours=5),
                "variable": "resp_rate",
                "measurement_value": 24,
            },
        ]
    )
    x = make_features(cohort, events)
    assert pd.isna(x.sbp_last.iloc[0])
    assert x.resp_rate_observed_hours.iloc[0] == 1
    assert pd.isna(x.qsofa_vitals_0to2.iloc[0])


# Verifica che la selezione della coorte rifiuti finestre temporali non valide.
@pytest.mark.parametrize("hours", [0, -1, 1.5, True])
def test_invalid_window_is_rejected(hours, tmp_path):
    with pytest.raises(ValueError, match="ore"):
        build_cohort(tmp_path, hours=hours)


# Verifica l’esclusione di misure registrate in ritardo o fuori dai limiti di plausibilità.
def test_storetime_filter_and_outlier_filter(tmp_path):
    path = tmp_path / "icu"
    path.mkdir()
    start = pd.Timestamp("2026-01-01 00:00")
    cohort = pd.DataFrame(
        [{"stay_id": 7, "intime": start, "landmark": start + pd.Timedelta(hours=6)}]
    )
    rows = pd.DataFrame(
        [
            [7, "2026-01-01 01:00:00", "2026-01-01 01:10:00", 220045, 80],
            [7, "2026-01-01 02:00:00", "2026-01-01 07:00:00", 220045, 90],
            [7, "2026-01-01 03:00:00", "2026-01-01 03:10:00", 220045, 500],
            [7, "2026-01-01 08:00:00", "2026-01-01 08:10:00", 220045, 75],
        ],
        columns=["stay_id", "charttime", "storetime", "itemid", "valuenum"],
    )
    rows.to_csv(path / "chartevents.csv.gz", index=False, compression="gzip")
    vitals = load_vitals(tmp_path, cohort)
    assert len(vitals) == 1
    assert vitals.measurement_value.iloc[0] == 80


# Verifica che le tabelle mancanti siano segnalate al caricamento dei dati.
def test_missing_data_files_fail_early(tmp_path):
    with pytest.raises(FileNotFoundError):
        build_cohort(tmp_path)
    with pytest.raises(FileNotFoundError):
        load_vitals(tmp_path, pd.DataFrame(columns=["stay_id", "intime", "landmark"]))
