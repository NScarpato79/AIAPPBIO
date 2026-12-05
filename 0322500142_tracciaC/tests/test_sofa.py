"""Test delle fonti temporali, dei componenti e delle metriche SOFA."""

import shutil
from pathlib import Path

import pandas as pd
import pytest

from icu_course.modeling import oof_intervals
from icu_course.pipeline import build_cohort
from icu_course.sofa import SOFA_DOMAINS, first_day_scores

DATA = Path(__file__).resolve().parents[1] / "data/mimic-iv-demo-2.2"


# Verifica i sei domini SOFA del demo, il punteggio totale e la coorte a 24 ore.
def test_sofa_real_domains_and_landmark():
    with pytest.raises(ValueError, match="24 ore"):
        first_day_scores(DATA, build_cohort(DATA))
    day = build_cohort(DATA, hours=24)
    scores = first_day_scores(DATA, day)
    components = scores[SOFA_DOMAINS]
    assert scores.stay_id.equals(day.stay_id)
    assert (len(day), day.death_30d.sum()) == (85, 10)
    assert components.fillna(0).isin(range(5)).all().all()
    assert scores.sofa_score.equals(
        components.fillna(0).sum(axis=1).astype(scores.sofa_score.dtype)
    )
    assert scores.domains_observed.eq(6).sum() == 17


# Verifica che un risultato piastrinico influisca sul SOFA solo se disponibile in tempo.
def test_sofa_excludes_lab_result_released_after_landmark(tmp_path):
    # Aggiungiamo lo stesso prelievo critico due volte. Cambia soltanto l'ora
    # di rilascio: un risultato noto in tempo porta il dominio coagulazione a 4.
    cohort = build_cohort(DATA, hours=24)
    full = first_day_scores(DATA, cohort)
    subject = full.loc[full.coagulation.eq(0), "subject_id"].iloc[0]
    one = cohort.loc[cohort.subject_id.eq(subject)].reset_index(drop=True)
    person = one.iloc[0]
    shutil.copytree(DATA / "icu", tmp_path / "icu")
    (tmp_path / "hosp").mkdir()
    labs = pd.read_csv(DATA / "hosp/labevents.csv.gz", low_memory=False)
    labs = labs[labs.subject_id.eq(subject)].copy()
    row = labs.loc[labs.itemid.eq(51265)].iloc[0].copy()
    row["specimen_id"] = int(labs.specimen_id.max()) + 1
    row["hadm_id"] = person.hadm_id
    row["value"] = "10"
    row["valuenum"] = 10
    row["charttime"] = str(person.landmark - pd.Timedelta(minutes=2))
    for minutes, expected in [(1, 0), (-1, 4)]:
        row["storetime"] = str(person.landmark + pd.Timedelta(minutes=minutes))
        pd.concat([labs, row.to_frame().T]).to_csv(tmp_path / "hosp/labevents.csv.gz", index=False)
        assert first_day_scores(tmp_path, one).coagulation.iloc[0] == expected


# Verifica che il bootstrap rifiuti predizioni e coorte con pazienti in ordine diverso.
def test_bootstrap_rejects_misaligned_patients():
    frame = pd.DataFrame({"subject_id": [1, 2], "death_30d": [0, 1]})
    predictions = pd.DataFrame({"XGBoost": [0.2, 0.8]}, index=[2, 1])
    with pytest.raises(ValueError, match="pazienti"):
        oof_intervals(frame, predictions)
