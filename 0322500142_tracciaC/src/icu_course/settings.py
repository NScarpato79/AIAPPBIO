"""Protocollo di analisi condiviso fra CLI, Gradio e avvio Colab."""

from __future__ import annotations

import math
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy

# Finestra di osservazione e gestione dei dati mancanti
EARLY_HOURS = 6  # Ore dall’ingresso in terapia intensiva alla previsione precoce (da 1 a 23).
FORWARD_FILL_HOURS = (
    2  # Ore consecutive in cui riusare l’ultima misura osservata. Usa 0 per disattivarlo.
)

# Validazione e intervalli di incertezza
SEED = 42  # Seme casuale per ripetere split, addestramento e bootstrap.
OUTER_FOLDS = (
    3  # Numero di fold esterni per stimare le prestazioni su pazienti esclusi dal training.
)
INNER_FOLDS = 2  # Numero di fold interni per scegliere gli iperparametri nel solo training esterno.
BOOTSTRAP_REPEATS = (
    1000  # Ricampionamenti dei pazienti, stratificati per esito, per gli intervalli al 95%.
)

# Calibrazione, interpretabilità e figure
ECE_BINS = (
    5  # Intervalli di probabilità di uguale ampiezza per l’errore di calibrazione atteso (ECE).
)
CALIBRATION_BINS = 4  # Gruppi per quantili di rischio usati per disegnare la curva di calibrazione.
SHAP_CASES = 20  # Numero massimo di pazienti da spiegare con TreeSHAP, in ordine di identificativo.
FIGURE_DPI = 180  # Risoluzione in punti per pollice dei grafici PNG salvati su Drive.

# Imputazione dei valori mancanti
IMPUTER_ITERATIONS = 20  # Cicli massimi di aggiornamento delle stime dei valori mancanti.
IMPUTER_TOLERANCE = (
    0.01  # Soglia relativa di convergenza. Un valore minore richiede stime più stabili.
)

# Regressione logistica con penalizzazione L1
LOGISTIC_C = [0.1, 1.0, 10.0]  # Valori di C da provare. Un C minore rafforza la regolarizzazione.
LOGISTIC_ITERATIONS = (
    10000  # Numero massimo di iterazioni del solver SAGA per ciascun addestramento.
)

# Random Forest
RF_DEPTHS = [
    3,
    None,
]  # Profondità massime da provare. None toglie il limite esplicito di profondità.
RF_TREES = 100  # Numero di alberi che compongono ciascuna foresta.

# XGBoost
XGB_DEPTHS = [2, 3]  # Profondità massime degli alberi confrontate nella validazione interna.
XGB_RELEASE_DEPTH = (
    2  # Profondità scelta per il modello finale, usato per inferenza e spiegazioni SHAP.
)
XGB_TREES = 60  # Passaggi di boosting. Qui ogni passaggio aggiunge un albero.
XGB_LEARNING_RATE = 0.05  # Frazione del contributo di ogni nuovo albero aggiunta alla previsione.

# Intervalli tecnici di plausibilità (minimo e massimo inclusi).
# Le misure fuori intervallo sono scartate nel dataset e segnalate durante l’inferenza.
BOUNDS = {
    "heart_rate": (20, 250),  # Frequenza cardiaca, battiti al minuto.
    "sbp": (40, 300),  # Pressione arteriosa sistolica non invasiva, mmHg.
    "resp_rate": (4, 80),  # Frequenza respiratoria, atti al minuto.
    "spo2": (50, 100),  # Saturazione periferica di ossigeno, percentuale.
    "map": (20, 200),  # Pressione arteriosa media invasiva, mmHg.
}

# Ogni richiesta Gradio ha il proprio contesto. I valori iniziali restano immutati.
DEFAULTS = {
    "EARLY_HOURS": EARLY_HOURS,
    "FORWARD_FILL_HOURS": FORWARD_FILL_HOURS,
    "SEED": SEED,
    "OUTER_FOLDS": OUTER_FOLDS,
    "INNER_FOLDS": INNER_FOLDS,
    "BOOTSTRAP_REPEATS": BOOTSTRAP_REPEATS,
    "ECE_BINS": ECE_BINS,
    "CALIBRATION_BINS": CALIBRATION_BINS,
    "SHAP_CASES": SHAP_CASES,
    "FIGURE_DPI": FIGURE_DPI,
    "IMPUTER_ITERATIONS": IMPUTER_ITERATIONS,
    "IMPUTER_TOLERANCE": IMPUTER_TOLERANCE,
    "LOGISTIC_C": LOGISTIC_C,
    "LOGISTIC_ITERATIONS": LOGISTIC_ITERATIONS,
    "RF_DEPTHS": RF_DEPTHS,
    "RF_TREES": RF_TREES,
    "XGB_DEPTHS": XGB_DEPTHS,
    "XGB_RELEASE_DEPTH": XGB_RELEASE_DEPTH,
    "XGB_TREES": XGB_TREES,
    "XGB_LEARNING_RATE": XGB_LEARNING_RATE,
    "BOUNDS": BOUNDS,
}
_current = ContextVar("icu_protocol", default=DEFAULTS)


# Restituisce i parametri del protocollo in esecuzione.
def protocol():
    return _current.get()


# Controlla tipi, intervalli e griglie prima di scaricare dati o avviare il training.
def validate_settings(overrides):
    unknown = set(overrides) - DEFAULTS.keys()
    if unknown:
        raise ValueError(f"Impostazioni sconosciute: {sorted(unknown)}")
    values = deepcopy(DEFAULTS)
    values.update(overrides)
    for key, default in DEFAULTS.items():
        v = values[key]
        if isinstance(default, int):
            minimum = 0 if key in {"FORWARD_FILL_HOURS", "SEED"} else 1
            if type(v) is not int or v < minimum:
                raise ValueError(f"{key} deve essere un intero ≥ {minimum}")
        elif isinstance(default, float):
            if type(v) not in (int, float) or not math.isfinite(v) or v <= 0:
                raise ValueError(f"{key} deve essere un numero positivo e finito")
        elif isinstance(default, list):
            if not isinstance(v, list) or not v:
                raise ValueError(f"{key} richiede una lista non vuota")
            for item in v:
                if item is None and key == "RF_DEPTHS":
                    continue
                types = (int, float) if key == "LOGISTIC_C" else (int,)
                if type(item) not in types or not math.isfinite(item) or item <= 0:
                    raise ValueError(f"Valore non ammesso nella griglia {key}")
    if values["EARLY_HOURS"] >= 24 or min(values["INNER_FOLDS"], values["OUTER_FOLDS"]) < 2:
        raise ValueError("Scegli una finestra di 1–23 ore e almeno due fold per livello")
    if values["SEED"] + values["OUTER_FOLDS"] >= 2**32:
        raise ValueError("Il seme è troppo grande per i fold richiesti")
    bounds = values["BOUNDS"]
    if not isinstance(bounds, dict) or set(bounds) != set(BOUNDS):
        raise ValueError("Indicare i limiti per tutti e cinque i segni vitali")
    for key, pair in bounds.items():
        if (
            not isinstance(pair, (list, tuple))
            or len(pair) != 2
            or not all(type(v) in (float, int) and math.isfinite(v) for v in pair)
            or pair[0] >= pair[1]
        ):
            raise ValueError(f"Limiti tecnici non validi per {key}")
    return values


# Applica le impostazioni alla singola analisi e ripristina il contesto anche in caso di errore.
@contextmanager
def using_protocol(overrides):
    token = _current.set(validate_settings(overrides))
    try:
        yield _current.get()
    finally:
        _current.reset(token)
