# Calcola i sei punteggi SOFA del primo giorno con la query SQL di MIT-LCP.

import duckdb
import numpy as np

from .source import SQL_DIR

DOMAINS = ["Respirazione", "Coagulazione", "Fegato", "Circolo", "SNC", "Rene"]


def reference(cohort, tables, markers, gas):
    # Le viste temporanee espongono alla query MIT-LCP solo i dati del primo giorno.
    # Restituisce sei colonne per degenza. Lo zero per i domini assenti si applica
    # qui solo per verificare la somma, senza alterare i valori restituiti.
    if not cohort.person.is_unique or not cohort.index.equals(markers.index):
        raise ValueError("Il collegamento richiede una sola degenza allineata per persona")
    with duckdb.connect() as db:
        db.register("eligible", cohort[["person", "admission", "t0"]].reset_index())
        db.register("markers", markers.reset_index())
        db.register("gas", gas)
        db.register("procedures", tables["procedureevents"])
        db.register("drugs", tables["inputevents"])
        for path in ["interfaccia.sql", "first_day_sofa.sql"]:
            db.execute((SQL_DIR / path).read_text(encoding="utf-8"))
        frame = (
            db.sql("""
            SELECT stay_id AS stay, sofa, respiration, coagulation, liver, cardiovascular, cns, renal
            FROM mimiciv_derived.first_day_sofa ORDER BY stay_id
        """)
            .df()
            .set_index("stay")
            .astype(float)
        )
    if not cohort.index.equals(frame.index):
        raise ValueError("SOFA non allineato alla coorte")
    total = frame.pop("sofa")
    frame.columns = DOMAINS
    np.testing.assert_array_equal(total, frame.fillna(0).sum(axis=1))
    return frame
