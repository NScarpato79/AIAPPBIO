# Definisce le pipeline dei modelli e le griglie di iperparametri.

from dataclasses import dataclass

import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FOREST = "Random Forest"
BOOST = "XGBoost"
LOGIT = "Logistica L1"
LEARNERS = (FOREST, BOOST, LOGIT)


@dataclass(frozen=True)
class Candidate:
    pipeline: Pipeline
    grid: dict


def _pipeline(model, *, scale=False):
    # Stima mediana ed eventuale standardizzazione solo sui dati di training.
    return Pipeline([
        ("fill", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler() if scale else "passthrough"),
        ("model", model),
    ])


def sofa_calibrator():
    # Stessa regressione univariata nella prova principale e nelle varianti SOFA.
    return LogisticRegression(C=1.0, max_iter=1000)


def candidates(seed):
    # Crea stimatori indipendenti a ogni fold esterno, indicizzati per nome.
    return {
        FOREST: Candidate(
            _pipeline(RandomForestClassifier(n_estimators=150, random_state=seed, n_jobs=1)),
            {"model__min_samples_leaf": [3, 8], "model__max_depth": [3, None]},
        ),
        BOOST: Candidate(
            _pipeline(xgb.XGBClassifier(
                learning_rate=0.05, subsample=0.9, min_child_weight=2,
                eval_metric="logloss", tree_method="hist", n_jobs=1, random_state=seed,
            )),
            {"model__n_estimators": [30, 80], "model__max_depth": [1, 2]},
        ),
        LOGIT: Candidate(
            _pipeline(
                LogisticRegression(
                    max_iter=3000, solver="liblinear", penalty="l1",
                    intercept_scaling=100, random_state=seed,
                ),
                scale=True,
            ),
            {"model__C": [0.01, 0.1, 0.5, 1.0]},
        ),
    }
