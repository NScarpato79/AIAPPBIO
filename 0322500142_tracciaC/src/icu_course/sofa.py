"""Benchmark a 24 ore con il SOFA del primo giorno (query MIT-LCP, licenza MIT)."""

from pathlib import Path

import duckdb
import pandas as pd

from icu_course.pipeline import build_cohort, load_vitals, make_features

SOFA_DOMAINS = ["respiration", "coagulation", "liver", "cardiovascular", "cns", "renal"]


# Applica le query di riferimento solo ai dati disponibili al landmark.
#
# Un ricovero per paziente rende univoca l'associazione dei prelievi privi di hadm_id. Se è
# presente, anche l'identificativo del ricovero deve coincidere. I NULL di dominio sono
# conservati accanto alla somma pubblicata da MIT-LCP.
def first_day_scores(root: Path, cohort: pd.DataFrame, sql: str | None = None) -> pd.DataFrame:
    if (
        cohort.subject_id.duplicated().any()
        or not (cohort.landmark - cohort.intime == pd.Timedelta(hours=24)).all()
    ):
        raise ValueError("Il SOFA del primo giorno richiede un primo stay unico e 24 ore")
    if sql is None:
        sql = (Path(__file__).with_name("sql") / "first_day.sql").read_text(encoding="utf-8")
    with duckdb.connect() as con:
        con.register("eligible", cohort[["subject_id", "hadm_id", "stay_id", "intime", "landmark"]])
        for schema in ("mimiciv_icu", "mimiciv_hosp", "mimiciv_derived"):
            con.execute(f"CREATE SCHEMA {schema}")
        con.execute("CREATE TABLE mimiciv_icu.icustays AS SELECT * FROM eligible")
        for table in ("chartevents", "labevents", "inputevents", "outputevents"):
            module = "hosp" if table == "labevents" else "icu"
            time = "starttime" if table == "inputevents" else "charttime"
            join = "e.stay_id = c.stay_id"
            if table == "labevents":
                join = "e.subject_id = c.subject_id AND (e.hadm_id IS NULL OR e.hadm_id=c.hadm_id)"
            # Restringiamo anche le query upstream che ammetterebbero ore pre-ICU.
            # I farmaci sono classificati dal tasso all'inizio dell'infusione.
            con.execute(
                f"""CREATE TABLE mimiciv_{module}.{table} AS
                SELECT e.* FROM read_csv_auto(?, sample_size=-1) e JOIN eligible c ON {join}
                WHERE e.{time} BETWEEN c.intime AND c.landmark AND e.storetime <= c.landmark""",
                [str(root / module / f"{table}.csv.gz")],
            )
        con.execute(sql)
        scores = con.execute(
            "SELECT * EXCLUDE(sofa), sofa AS sofa_score FROM mimiciv_derived.first_day_sofa "
            "ORDER BY subject_id"
        ).df()
    if not scores.subject_id.equals(cohort.subject_id.reset_index(drop=True)):
        raise ValueError("Coorte SOFA e pazienti del benchmark disallineati")
    scores["domains_observed"] = scores[SOFA_DOMAINS].notna().sum(axis=1)
    return scores


# Ricostruisce i predittori e l'esito a 24 ore per gli stessi casi del SOFA.
def first_day_features(root: Path, sql: str | None = None):
    cohort = build_cohort(root, hours=24)
    scores = first_day_scores(root, cohort, sql)
    features = make_features(cohort, load_vitals(root, cohort), hours=24)
    frame = features.merge(
        scores[["subject_id", "stay_id", "sofa_score"]],
        on=["subject_id", "stay_id"],
        validate="one_to_one",
    )
    return frame, scores
