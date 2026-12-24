# Confronta le stime di XGBoost su un profilo sintetico con e senza dati mancanti.

import numpy as np
import pandas as pd

from .features import FEATURES
from .protocol import PROTOCOL

FIELDS = {
    "Creatinina": "creat",
    "Bilirubina": "bili",
    "Piastrine": "plt",
    "Lattato": "lattato",
    "Glasgow": "gcs",
}


def scenario(
    models,
    age=64,
    pulse=88,
    resp=18,
    pressure=78,
    saturation=96,
    creat=1.2,
    bili=0.9,
    plt=180,
    lactate=1.8,
    gcs=14,
    hidden=(),
):
    # Varia un profilo fittizio di 24 ore con estremi derivati dalle medie.
    values = [age, pulse, resp, pressure, saturation, creat, bili, plt, lactate, gcs]
    ranges = [
        (18, 90),
        (40, 160),
        (6, 45),
        (35, 130),
        (70, 100),
        (0.2, 10),
        (0.1, 20),
        (5, 500),
        (0.2, 15),
        (3, 15),
    ]
    if not all(lo <= v <= hi for v, (lo, hi) in zip(values, ranges)) or not float(gcs).is_integer():
        raise ValueError("Valore esterno ai limiti del simulatore")
    if len(models) != PROTOCOL.outer_folds or not set(hidden).issubset(FIELDS):
        raise ValueError("Controllare i modelli e le variabili selezionate")
    # Scostamenti prefissati a scopo didattico, senza pretesa fisiologica.
    row = {
        "age": age, "FC_media": pulse, "FR_media": resp,
        "PAM_media": pressure, "SpO2_media": saturation,
        "FC_max": pulse + 16, "FR_max": resp + 5,
        "SpO2_min": saturation - 3, "PAM_min": pressure - 9,
        "creat": creat, "bili": bili, "plt": plt, "lattato": lactate, "gcs": gcs,
    }
    pair = pd.DataFrame([row, row], dtype=float)[FEATURES]
    for label in hidden:
        pair.loc[1, FIELDS[label]] = np.nan
    pred = np.array([m.predict_proba(pair)[:, 1] for m in models])
    return pd.DataFrame(
        {
            "Fold": range(1, len(models) + 1),
            "Completo (%)": pred[:, 0] * 100,
            "Con lacune (%)": pred[:, 1] * 100,
            "Δ pp": (pred[:, 1] - pred[:, 0]) * 100,
        }
    )
