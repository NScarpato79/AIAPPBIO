# Aggrega i parametri vitali per ora e misura le lacune prima e dopo il riempimento.

import pandas as pd

from .protocol import PROTOCOL


def hourly(chart, ids, limit=PROTOCOL.forward_fill_hours, hours=PROTOCOL.primary_hours):
    # grid e filled hanno indice (degenza, ora) e una colonna per parametro.
    # missing riporta la frazione di celle mancanti prima e dopo la propagazione.
    # Con limit=0 si conservano soltanto le mediane orarie osservate.
    if limit not in PROTOCOL.coverage_limits:
        raise ValueError("Durata del forward-fill non prevista")
    definitions = {
        220045: ("FC", 0, 300),
        220210: ("FR", 0, 100),
        220052: ("PAM", 0, 300),
        220181: ("PAM", 0, 300),
        220277: ("SpO2", 0, 100),
    }
    parts = []
    for code, (name, lo, hi) in definitions.items():
        subset = chart[chart.code.eq(code) & chart.x.gt(lo) & chart.x.le(hi)].copy()
        subset["name"] = name
        parts.append(subset)
    events = pd.concat(parts)
    # L'ora corrisponde alla disponibilità effettiva del dato.
    events["hour"] = (
        (events[["t", "logged"]].max(axis=1) - events.t0).dt.total_seconds() // 3600
    ).astype(int)
    index = pd.MultiIndex.from_product([ids, range(hours)], names=["stay", "hour"])
    signals = ["FC", "FR", "PAM", "SpO2"]
    grid = events.pivot_table(
        index=["stay", "hour"], columns="name", values="x", aggfunc="median"
    ).reindex(index=index, columns=signals)
    grid = grid.astype(float)
    filled = grid.groupby(level=0).ffill(limit=limit) if limit else grid.copy()
    # Il dato originario rimane disponibile per l'audit di completezza.
    missing = pd.DataFrame({"prima": grid.isna().mean(), "dopo": filled.isna().mean()})
    return grid, filled, missing


def vitals(chart, ids, limit=PROTOCOL.forward_fill_hours, hours=PROTOCOL.primary_hours):
    # Medie ed estremi nelle prime 24 o 48 ore per degenza.
    _, filled, missing = hourly(chart, ids, limit, hours)
    means = filled.groupby(level=0).mean().add_suffix("_media")
    extremes = filled.groupby(level=0).agg({"FC": "max", "FR": "max", "SpO2": "min", "PAM": "min"})
    extremes.columns = ["FC_max", "FR_max", "SpO2_min", "PAM_min"]
    return means.join(extremes), missing
