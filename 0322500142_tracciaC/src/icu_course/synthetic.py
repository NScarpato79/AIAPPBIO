"""Coorte artificiale separata dal MIMIC-IV Demo per la verifica del ramo SOFA.

Il punteggio SOFA qui è generato, non ricostruito da dati ICU. La coorte serve
solo a verificare il ramo di benchmarking e non deve entrare nel report come
risultato clinico.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# Genera una coorte artificiale con segni vitali, SOFA ed esiti per testare il benchmark.
def make_synthetic_benchmark(n: int = 300, seed: int = 42) -> pd.DataFrame:
    if n < 60:
        raise ValueError("Servono almeno 60 soggetti per la demo di CV")
    rng = np.random.default_rng(seed)
    acuity = rng.normal(0, 1, n)
    age = rng.integers(18, 91, n)
    sofa = np.clip(np.rint(6 + 3 * acuity), 0, 24).astype(int)
    logit = -3.5 + 0.28 * sofa + 0.015 * (age - 60)
    probability = 1 / (1 + np.exp(-logit))
    death = rng.binomial(1, probability)
    frame = pd.DataFrame(
        {
            "subject_id": np.arange(1, n + 1),
            "stay_id": np.arange(100_001, 100_001 + n),
            "age": age,
            "female": rng.integers(0, 2, n),
            "death_30d": death,
            "sofa_score": sofa,
        }
    )
    base = {
        "heart_rate": 86 + 9 * acuity,
        "sbp": 117 - 8 * acuity,
        "resp_rate": 19 + 3 * acuity,
        "spo2": 96 - 1.5 * acuity,
        "map": 78 - 6 * acuity,
    }
    for name, center in base.items():
        frame[name + "_mean"] = center + rng.normal(0, 4, n)
        frame[name + "_last"] = center + rng.normal(0, 5, n)
        frame[name + "_observed_hours"] = rng.integers(1, 7, n)
        missing = rng.random(n) < 0.08
        frame.loc[missing, name + "_last"] = np.nan
    # Come nella coorte osservata, il riferimento richiede entrambi i segni vitali.
    available = frame[["sbp_last", "resp_rate_last"]].notna().all(axis=1)
    score = (frame.sbp_last <= 100).astype(int) + (frame.resp_rate_last >= 22).astype(int)
    frame["qsofa_vitals_0to2"] = score.where(available)
    return frame
