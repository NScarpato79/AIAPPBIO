# Calcola AUC-ROC, AUC-PR, precisione media, ECE e Brier score.

import numpy as np
import pandas as pd
from sklearn.metrics import (
    auc,
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
)


def calibration(y, p):
    # L'ECE pesa lo scarto assoluto di ogni fascia per il numero di osservazioni.
    # Le soglie sono fisse e il valore sul confine entra nella fascia superiore.
    # I quantili usati nel grafico di calibrazione non intervengono nel calcolo.
    p = np.asarray(p, dtype=float)
    y = np.asarray(y)
    if p.ndim != 1 or y.shape != p.shape or not len(p) or not np.isin(y, [0, 1]).all():
        raise ValueError("Esiti non validi")
    if not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
        raise ValueError("Probabilità non valide")
    z = pd.DataFrame(dict(bin=np.searchsorted([0.05, 0.10, 0.15, 0.25], p, side="right"), p=p, y=y))
    bins = z.groupby("bin").agg(n=("p", "size"), stima=("p", "mean"), osservata=("y", "mean"))
    return bins, float(np.average(abs(bins.stima - bins.osservata), weights=bins.n))


def metrics(y, p, rank=None):
    # p contiene probabilità per Brier ed ECE. Per ROC, PR e AP si può fornire
    # un ordinamento distinto, ad esempio lo score SOFA grezzo tramite rank.
    # AUC-PR interpola con trapezi, AP somma i contributi a ogni salto di richiamo.
    rank = p if rank is None else rank
    _, ece = calibration(y, p)
    prec, recall, _ = precision_recall_curve(y, rank)
    return {
        "AUC-ROC": roc_auc_score(y, rank),
        "AUC-PR": auc(recall, prec),
        "AP": average_precision_score(y, rank),
        "ECE": ece,
        "Brier": brier_score_loss(y, p),
    }
