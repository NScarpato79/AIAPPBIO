"""Traccia C: coorte e feature ICU MIMIC-IV, con tempo di predizione esplicito."""

from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from icu_course.settings import BOUNDS, protocol

COHORT_QUERY = """
WITH stays AS (
    SELECT i.subject_id, i.hadm_id, i.stay_id, i.intime, i.outtime, p.gender, p.dod,
           p.anchor_age + YEAR(i.intime) - p.anchor_year AS age,
           i.intime + $hours * INTERVAL '1 hour' AS landmark,
           ROW_NUMBER() OVER (PARTITION BY i.subject_id ORDER BY i.intime, i.stay_id) AS stay_number
    FROM icustays AS i
    JOIN patients AS p USING (subject_id)
    JOIN admissions AS a USING (subject_id, hadm_id)
)
SELECT subject_id, hadm_id, stay_id, intime, outtime, gender, age, dod, landmark
FROM stays
WHERE stay_number = 1 AND age >= 18 AND outtime >= landmark
  AND (dod IS NULL OR CAST(dod AS DATE) > CAST(landmark AS DATE))
ORDER BY subject_id
"""

VITAL_IDS = {
    220045: "heart_rate",
    220179: "sbp",
    220210: "resp_rate",
    220277: "spo2",
    220052: "map",
}
FEATURE_COLUMNS = ["age", "female"] + [
    variable + suffix for variable in BOUNDS for suffix in ("_observed_hours", "_mean", "_last")
]


# Verifica che la finestra di osservazione sia un numero intero positivo di ore.
def _validate_hours(hours: int) -> None:
    if isinstance(hours, bool) or not isinstance(hours, int) or hours < 1:
        raise ValueError("La finestra deve essere un numero intero positivo di ore")


# Seleziona gli adulti eleggibili al primo soggiorno ICU e ricava l’esito a 30 giorni.
def build_cohort(root: str | Path, hours: int = 6) -> pd.DataFrame:
    _validate_hours(hours)
    root = Path(root)
    with duckdb.connect() as con:
        for table in ("hosp/patients", "hosp/admissions", "icu/icustays"):
            path = root / f"{table}.csv.gz"
            if not path.is_file():
                raise FileNotFoundError(f"Tabella MIMIC mancante: {path}")
            con.read_csv(str(path)).create_view(Path(table).name)
        df = con.execute(COHORT_QUERY, {"hours": hours}).df()
    # DOD ha precisione giornaliera: i decessi nel giorno del landmark sono
    # esclusi perché non è possibile stabilire se precedano il landmark.
    dod_day = df.dod.dt.normalize()
    landmark_day = df.landmark.dt.normalize()
    df["death_30d"] = (
        (dod_day.notna())
        & (dod_day > landmark_day)
        & (dod_day <= landmark_day + pd.Timedelta(days=30))
    ).astype(int)
    if not df.subject_id.is_unique:
        raise ValueError("La coorte contiene soggetti duplicati")
    return df


# Estrae i segni vitali disponibili entro la previsione e scarta le misure fuori intervallo.
def load_vitals(root: str | Path, cohort: pd.DataFrame) -> pd.DataFrame:
    file = Path(root) / "icu/chartevents.csv.gz"
    if not file.is_file():
        raise FileNotFoundError(file)
    con = duckdb.connect()
    con.register("cohort", cohort[["stay_id", "intime", "landmark"]])
    ids = ",".join(map(str, VITAL_IDS))
    q = f"""SELECT c.stay_id, e.charttime, e.itemid,
             try_cast(e.valuenum AS DOUBLE) AS measurement_value
      FROM read_csv_auto(?) e JOIN cohort c USING(stay_id)
      WHERE e.itemid IN ({ids}) AND e.charttime>=c.intime AND e.charttime<=c.landmark
        AND e.storetime<=c.landmark
        AND e.valuenum IS NOT NULL"""
    try:
        d = con.execute(q, [str(file)]).df()
    finally:
        con.close()
    d["variable"] = d.itemid.map(VITAL_IDS)
    for var, (lo, hi) in protocol()["BOUNDS"].items():
        d.loc[(d.variable == var) & ~d.measurement_value.between(lo, hi), "measurement_value"] = (
            np.nan
        )
    return d.dropna(subset=["measurement_value"])


# Calcola media, valore finale e numero di ore osservate per ciascun segno vitale.
def make_features(cohort: pd.DataFrame, vitals: pd.DataFrame, hours: int = 6) -> pd.DataFrame:
    _validate_hours(hours)
    if not cohort.gender.isin(["F", "M"]).all():
        raise ValueError("Sesso registrato non riconosciuto nella coorte")
    rows = []
    for rec in cohort.itertuples(index=False):
        events = vitals[
            (vitals.stay_id == rec.stay_id)
            & (vitals.charttime >= rec.intime)
            & (vitals.charttime <= rec.intime + pd.Timedelta(hours=hours))
        ].copy()
        events["hour"] = (
            ((events.charttime - rec.intime).dt.total_seconds() / 3600)
            .clip(0, hours - 1e-9)
            .astype(int)
        )
        row = {
            "subject_id": rec.subject_id,
            "stay_id": rec.stay_id,
            "age": rec.age,
            "female": int(rec.gender == "F"),
            "death_30d": rec.death_30d,
        }
        for var in BOUNDS:
            s = (
                events[events.variable == var]
                .groupby("hour")
                .measurement_value.median()
                .reindex(range(hours))
            )
            row[var + "_observed_hours"] = int(s.notna().sum())
            sf = (
                s.ffill(limit=protocol()["FORWARD_FILL_HOURS"])
                if protocol()["FORWARD_FILL_HOURS"]
                else s
            )
            row[var + "_mean"] = sf.mean()
            row[var + "_last"] = sf.iloc[-1]
        # qSOFA ridotto: manca lo stato mentale (GCS). Non è il punteggio qSOFA completo.
        # Un componente assente resta mancante: non equivale a un valore normale.
        if pd.notna(row["sbp_last"]) and pd.notna(row["resp_rate_last"]):
            row["qsofa_vitals_0to2"] = int(row["sbp_last"] <= 100) + int(
                row["resp_rate_last"] >= 22
            )
        else:
            row["qsofa_vitals_0to2"] = np.nan
        rows.append(row)
    return pd.DataFrame(rows)
