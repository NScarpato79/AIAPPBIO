# Confronta le previsioni alla 48ª ora usando i dati delle prime 24 o 48 ore.

import numpy as np
import pandas as pd

from .features import build_features
from .models import LEARNERS
from .organs import organ_data
from .protocol import PROTOCOL
from .reference import reference
from .source import extract
from .validation import validate


def paired_windows(root):
    # L'esito parte dalla stessa data di previsione a 48 ore per entrambe le finestre.
    # Restituisce (persone, eventi), metriche per modello e ore, differenze appaiate.
    # Il Δ Brier è il valore a 48 ore meno quello a 24 ore, a parità di pazienti.
    first, second = PROTOCOL.primary_hours, PROTOCOL.secondary_hours
    early, _, events = extract(root, first)
    late, _, later_events = extract(root, second)
    if not late.index.isin(early.index).all():
        raise ValueError("Le due coorti non sono annidate")
    ids = late.index
    y = late.target.astype(int)
    # Conserviamo SOFA del primo giorno come controllo invariato in entrambi i fit.
    markers, gas = organ_data(events, early.index, with_gas=True)
    raw = reference(early, events, markers, gas).loc[ids].fillna(0).sum(axis=1)
    predictions, folds, rows = {}, {}, []
    for h, tables in [(first, events), (second, later_events)]:
        labs = markers if h == first else organ_data(tables, ids)
        x, _ = build_features(late, tables["chartevents"], labs, hours=h)
        x["SOFA"] = raw
        result = validate(x, y)
        folds[h] = result.assignment
        predictions[h] = result.oof
        for model in LEARNERS:
            rows.append({"Modello": model, "Ore": h, **result.scores.loc[model].to_dict()})
    np.testing.assert_array_equal(folds[first], folds[second])
    pd.testing.assert_series_equal(
        predictions[first]["SOFA + logit"], predictions[second]["SOFA + logit"]
    )
    errors = {h: p.sub(y, axis=0).pow(2) for h, p in predictions.items()}
    draw = np.random.default_rng(PROTOCOL.seed).integers(
        len(y), size=(PROTOCOL.bootstrap_repeats, len(y))
    )
    shifts = []
    for name in LEARNERS:
        diff = (errors[second][name] - errors[first][name]).to_numpy()
        lo, hi = np.quantile(diff[draw].mean(axis=1), [0.025, 0.975])
        shifts.append({"Modello": name, "Δ Brier": diff.mean(), "P2.5": lo, "P97.5": hi})
    return (
        (len(y), int(y.sum())),
        pd.DataFrame(rows).set_index(["Modello", "Ore"]),
        pd.DataFrame(shifts).set_index("Modello"),
    )
