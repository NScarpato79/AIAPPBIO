# Costruisce i 14 predittori per ciascuna degenza a 24 o 48 ore.

from .protocol import PROTOCOL
from .signals import vitals

EXAMS = ["creat", "bili", "plt", "lattato", "gcs"]
FEATURES = [
    "age",
    "FC_media", "FR_media", "PAM_media", "SpO2_media",
    "FC_max", "FR_max", "SpO2_min", "PAM_min",
    *EXAMS,
]


def build_features(cohort, chart, markers, hours=PROTOCOL.primary_hours):
    # Restituisce la matrice dei 14 predittori e le frazioni di dati mancanti.
    # chart e markers devono essere già filtrati per tempo di disponibilità.
    # La coorte determina le righe e il loro ordine. I marcatori del primo giorno
    # possono riferirsi a una coorte più ampia nel confronto appaiato.
    if not cohort.index.is_unique or not cohort.index.isin(markers.index).all():
        raise ValueError("Degenze duplicate o senza riga di marcatori")
    signals, missing = vitals(chart, cohort.index, hours=hours)
    x = cohort[["age"]].join(signals).join(markers.loc[cohort.index, EXAMS])
    # L'elenco chiuso tiene fuori identificativi, esito e score SOFA.
    return x[FEATURES].astype(float), missing
