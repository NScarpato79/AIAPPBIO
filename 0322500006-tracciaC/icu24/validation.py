# Validazione incrociata annidata e calcolo dei contributi TreeSHAP sui dati di test.

from dataclasses import dataclass

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.special import expit
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from .features import FEATURES
from .metrics import metrics
from .models import BOOST, LEARNERS, candidates, sofa_calibrator
from .protocol import PROTOCOL


@dataclass
class ValidationResult:
    # Previsioni e contributi nell'ordine originario, modelli in ordine di fold.

    oof: pd.DataFrame
    scores: pd.DataFrame
    folds: pd.DataFrame
    shap: pd.DataFrame
    assignment: np.ndarray
    xgb_models: list[Pipeline]


def validate(x, y, seed=PROTOCOL.seed) -> ValidationResult:
    # x contiene i 14 predittori più SOFA. L'indice deve coincidere con quello di y.
    # Il ciclo interno seleziona gli iperparametri per Brier. Il fold esterno di
    # test fornisce un'unica previsione per paziente e modello e i contributi
    # TreeSHAP di XGBoost. assignment permette di riutilizzare gli stessi fold.
    if not x.index.equals(y.index) or not x.index.is_unique:
        raise ValueError("Servono righe univoche e allineate")
    if set(y.unique()) != {0, 1} or y.value_counts().min() < PROTOCOL.outer_folds:
        raise ValueError("Classi insufficienti per il piano 5 × 3")
    # I predittori sono una lista chiusa. Nessun campo di dimissione o di esito.
    ml = x[FEATURES]
    models = []
    names = ["Prevalenza", "SOFA + logit", *LEARNERS]
    oof = pd.DataFrame(np.nan, index=x.index, columns=names)
    contrib = pd.DataFrame(index=x.index, columns=list(ml.columns) + ["base"], dtype=float)
    folds = []
    audit = np.zeros(len(x), dtype=int)
    assignment = np.zeros(len(x), dtype=int)
    outer = StratifiedKFold(PROTOCOL.outer_folds, shuffle=True, random_state=seed)
    for k, (tr, te) in enumerate(outer.split(ml, y), 1):
        assert not np.intersect1d(tr, te).size
        audit[te] += 1
        assignment[te] = k
        yt = y.iloc[tr]
        oof.loc[x.index[te], "Prevalenza"] = yt.mean()
        baseline = sofa_calibrator()
        baseline.fit(x[["SOFA"]].iloc[tr], yt)
        oof.loc[x.index[te], "SOFA + logit"] = baseline.predict_proba(x[["SOFA"]].iloc[te])[:, 1]
        inner = StratifiedKFold(PROTOCOL.inner_folds, shuffle=True, random_state=seed + k)
        for name, spec in candidates(seed + k).items():
            search = GridSearchCV(
                spec.pipeline,
                spec.grid,
                cv=inner,
                scoring="neg_brier_score",
                n_jobs=1,
                error_score="raise",
                refit=True,
            )
            search.fit(ml.iloc[tr], yt)
            pred = search.predict_proba(ml.iloc[te])[:, 1]
            oof.loc[x.index[te], name] = pred
            folds.append(
                {
                    "modello": name,
                    "fold": k,
                    "n": len(te),
                    "eventi": int(y.iloc[te].sum()),
                    **metrics(y.iloc[te], pred),
                    "scelta": str(search.best_params_).replace("model__", ""),
                }
            )
            if name == BOOST:
                # TreeSHAP nativo di XGBoost. L'ultima colonna è il contributo di base.
                best = search.best_estimator_
                models.append(best)
                test = best["fill"].transform(ml.iloc[te])
                phi = (
                    best["model"]
                    .get_booster()
                    .predict(xgb.DMatrix(test, nthread=1), pred_contribs=True)
                )
                np.testing.assert_allclose(expit(phi.sum(axis=1)), pred, atol=2e-6)
                contrib.iloc[te] = phi
    assert (audit == 1).all() and oof.notna().all().all() and contrib.notna().all().all()
    scores = pd.DataFrame(
        {
            name: metrics(y, p, x["SOFA"] if name == "SOFA + logit" else None)
            for name, p in oof.items()
        }
    ).T
    return ValidationResult(
        oof=oof, scores=scores, folds=pd.DataFrame(folds), shap=contrib,
        assignment=assignment, xgb_models=models,
    )
