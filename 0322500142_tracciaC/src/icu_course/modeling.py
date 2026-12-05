"""Validazione annidata, metriche, interpretabilità e fit del modello demo.

Il modulo non legge file né avvia servizi: riceve una matrice di feature già
costruita. Ogni trasformazione stimata dai dati rimane all'interno della
Pipeline di scikit-learn per evitare leakage fra i fold.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from icu_course.pipeline import FEATURE_COLUMNS
from icu_course.settings import protocol

NON_PREDICTORS = {"subject_id", "stay_id", "death_30d", "qsofa_vitals_0to2", "sofa_score"}


# Verifica la presenza dei predittori previsti e ne restituisce i nomi nell’ordine atteso.
def feature_columns(frame: pd.DataFrame) -> list[str]:
    missing = set(FEATURE_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"Feature mancanti: {sorted(missing)}")
    return FEATURE_COLUMNS.copy()


# Verifica che esiti binari e punteggi finiti siano vettori della stessa lunghezza.
def _binary_arrays(y, score):
    y = np.asarray(y)
    score = np.asarray(score, dtype=float)
    if y.ndim != 1 or score.ndim != 1 or len(y) == 0 or len(y) != len(score):
        raise ValueError("Outcome e score devono essere vettori non vuoti di pari lunghezza")
    if not np.isin(y, [0, 1]).all() or not np.isfinite(score).all():
        raise ValueError("Outcome binario e score finiti richiesti")
    return y.astype(int), score


# Calcola l’ECE ponderando lo scarto tra rischio medio e frequenza osservata in ogni fascia.
def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int | None = None) -> float:
    bins = protocol()["ECE_BINS"] if bins is None else bins
    y, p = _binary_arrays(y, p)
    if isinstance(bins, bool) or not isinstance(bins, int) or bins < 1:
        raise ValueError("Il numero di bin deve essere intero positivo")
    if ((p < 0) | (p > 1)).any():
        raise ValueError("Le probabilità devono essere comprese tra 0 e 1")
    edges = np.linspace(0, 1, bins + 1)
    result = 0.0
    for left, right in zip(edges[:-1], edges[1:], strict=False):
        mask = (p >= left) & ((p < right) if right < 1 else (p <= right))
        if mask.any():
            result += mask.mean() * abs(y[mask].mean() - p[mask].mean())
    return float(result)


# Calcola AUC ROC e average precision e, per le probabilità, anche Brier score ed ECE.
def metrics(y, score, *, probabilistic: bool = True) -> dict[str, float]:
    y, score = _binary_arrays(y, score)
    if probabilistic and ((score < 0).any() or (score > 1).any()):
        raise ValueError("Le probabilità devono essere comprese tra 0 e 1")
    has_both = len(np.unique(y)) == 2
    return {
        "n_evaluated": int(len(y)),
        "events_evaluated": int(y.sum()),
        "auc_roc": float(roc_auc_score(y, score)) if has_both else float("nan"),
        "auc_pr": float(average_precision_score(y, score)) if has_both else float("nan"),
        "brier": float(brier_score_loss(y, score)) if probabilistic else float("nan"),
        "ece": expected_calibration_error(y, score) if probabilistic else float("nan"),
    }


# Configura l’imputatore che stima ciascun predittore mancante a partire dagli altri.
def _imputer() -> IterativeImputer:
    return IterativeImputer(
        random_state=protocol()["SEED"],
        max_iter=protocol()["IMPUTER_ITERATIONS"],
        tol=protocol()["IMPUTER_TOLERANCE"],
        keep_empty_features=True,
        skip_complete=True,
    )


# Combina imputazione, standardizzazione facoltativa e modello in una pipeline scikit-learn.
def _pipeline(estimator, *, scale: bool = False) -> Pipeline:
    steps = [("impute", _imputer())]
    if scale:
        steps.append(("scale", StandardScaler()))
    steps.append(("model", estimator))
    return Pipeline(steps)


# Prepara i tre modelli e le griglie di iperparametri da confrontare nei fold interni.
def _candidates() -> dict[str, tuple[Pipeline, dict]]:
    return {
        "Regressione logistica L1": (
            _pipeline(
                LogisticRegression(
                    l1_ratio=1.0,
                    solver="saga",
                    max_iter=protocol()["LOGISTIC_ITERATIONS"],
                    random_state=protocol()["SEED"],
                ),
                scale=True,
            ),
            {"model__C": protocol()["LOGISTIC_C"]},
        ),
        "Random Forest": (
            _pipeline(
                RandomForestClassifier(
                    random_state=protocol()["SEED"], n_jobs=1, class_weight="balanced"
                )
            ),
            {
                "model__max_depth": protocol()["RF_DEPTHS"],
                "model__n_estimators": [protocol()["RF_TREES"]],
            },
        ),
        "XGBoost": (
            _pipeline(
                XGBClassifier(
                    random_state=protocol()["SEED"],
                    n_jobs=1,
                    eval_metric="logloss",
                    tree_method="hist",
                )
            ),
            {
                "model__max_depth": protocol()["XGB_DEPTHS"],
                "model__n_estimators": [protocol()["XGB_TREES"]],
                "model__learning_rate": [protocol()["XGB_LEARNING_RATE"]],
            },
        ),
    }


# Seleziona i parametri nei fold interni e valuta modelli e riferimento sui pazienti esclusi.
#
# Se ``sofa_score`` è disponibile, confronta anche il SOFA grezzo per discriminazione e una
# mappatura logistica addestrata nel training esterno per Brier/ECE. Nel demo reale senza SOFA
# mostra soltanto il riferimento vitale parziale, chiaramente etichettato come tale.
def nested_benchmark(
    frame: pd.DataFrame,
    outer_splits: int | None = None,
    inner_splits: int | None = None,
    *,
    on_step=None,
):
    outer_splits = protocol()["OUTER_FOLDS"] if outer_splits is None else outer_splits
    inner_splits = protocol()["INNER_FOLDS"] if inner_splits is None else inner_splits
    if frame.empty or frame.subject_id.duplicated().any():
        raise ValueError("Servono pazienti unici e una coorte non vuota")
    if set(frame.death_30d.unique()) != {0, 1}:
        raise ValueError("Sono necessarie entrambe le classi dell'outcome")
    if any(
        isinstance(n, bool) or not isinstance(n, int) or n < 2 for n in (outer_splits, inner_splits)
    ):
        raise ValueError("Servono almeno due fold esterni e interni")
    y = frame.death_30d.to_numpy(dtype=int)
    if min(np.bincount(y)) < outer_splits:
        raise ValueError("Eventi insufficienti per la CV esterna")
    X = frame[feature_columns(frame)]
    candidates = _candidates()
    baseline = "SOFA score" if "sofa_score" in frame else "qSOFA vitali incompleto"
    names = [*candidates, baseline]
    oof = {name: np.full(len(frame), np.nan) for name in names}
    folds = []
    outer = StratifiedKFold(n_splits=outer_splits, shuffle=True, random_state=protocol()["SEED"])
    for fold, (train, test) in enumerate(outer.split(X, y), start=1):
        if min(np.bincount(y[train], minlength=2)) < inner_splits:
            raise ValueError("Eventi insufficienti nel training esterno per la CV interna")
        inner = StratifiedKFold(
            n_splits=inner_splits, shuffle=True, random_state=protocol()["SEED"] + fold
        )
        for index, (name, (pipeline, grid)) in enumerate(candidates.items()):
            if on_step is not None:
                on_step(
                    (fold - 1) * len(candidates) + index,
                    outer_splits * len(candidates),
                    f"fold {fold}/{outer_splits} · {name}",
                )
            search = GridSearchCV(
                pipeline,
                grid,
                cv=inner,
                scoring="average_precision",
                refit=True,
                n_jobs=1,
                error_score="raise",
            )
            search.fit(X.iloc[train], y[train])
            prob = search.predict_proba(X.iloc[test])[:, 1]
            oof[name][test] = prob
            folds.append(
                {
                    "fold": fold,
                    "model": name,
                    "n_test": len(test),
                    "events_test": int(y[test].sum()),
                    **metrics(y[test], prob),
                }
            )
        if baseline == "SOFA score":
            raw_train = frame.sofa_score.to_numpy(dtype=float)[train]
            raw_test = frame.sofa_score.to_numpy(dtype=float)[test]
            if not np.isfinite(raw_train).all() or not np.isfinite(raw_test).all():
                raise ValueError("SOFA mancante: il confronto richiede score osservati")
            # La calibrazione non usa il test: il SOFA grezzo rimane un ranking.
            cal = LogisticRegression(random_state=protocol()["SEED"]).fit(
                raw_train.reshape(-1, 1), y[train]
            )
            prob = cal.predict_proba(raw_test.reshape(-1, 1))[:, 1]
            oof[baseline][test] = prob
            fold_metrics = metrics(y[test], prob)
            fold_metrics["auc_roc"] = metrics(y[test], raw_test, probabilistic=False)["auc_roc"]
            fold_metrics["auc_pr"] = metrics(y[test], raw_test, probabilistic=False)["auc_pr"]
        else:
            raw = frame.qsofa_vitals_0to2.to_numpy(dtype=float)[test]
            oof[baseline][test] = raw
            valid = np.isfinite(raw)
            fold_metrics = (
                metrics(y[test][valid], raw[valid], probabilistic=False)
                if valid.any()
                else {
                    "n_evaluated": 0,
                    "events_evaluated": 0,
                    "auc_roc": np.nan,
                    "auc_pr": np.nan,
                    "brier": np.nan,
                    "ece": np.nan,
                }
            )
        folds.append(
            {
                "fold": fold,
                "model": baseline,
                "n_test": len(test),
                "events_test": int(y[test].sum()),
                **fold_metrics,
            }
        )
    summaries = []
    for name, predictions in oof.items():
        if name == "qSOFA vitali incompleto":
            valid = np.isfinite(predictions)
            row = (
                metrics(y[valid], predictions[valid], probabilistic=False)
                if valid.any()
                else {
                    "n_evaluated": 0,
                    "events_evaluated": 0,
                    "auc_roc": np.nan,
                    "auc_pr": np.nan,
                    "brier": np.nan,
                    "ece": np.nan,
                }
            )
        elif name == "SOFA score":
            row = metrics(y, predictions)
            raw = frame.sofa_score.to_numpy(dtype=float)
            rank = metrics(y, raw, probabilistic=False)
            row.update({"auc_roc": rank["auc_roc"], "auc_pr": rank["auc_pr"]})
        else:
            row = metrics(y, predictions)
        summaries.append({"model": name, **row})
    summary = pd.DataFrame(summaries)
    oof_frame = pd.DataFrame(oof, index=frame.subject_id)
    if baseline == "SOFA score":
        # La colonna separata consente di ricostruire esattamente AUC su score grezzo
        # e Brier/ECE sulla probabilità calibrata in training.
        oof_frame["SOFA grezzo"] = frame.sofa_score.to_numpy(dtype=float)
    return pd.DataFrame(folds), summary, oof_frame


# Confronta tutte le predizioni OOF sui soli casi con riferimento disponibile.
def paired_reference_metrics(frame: pd.DataFrame, oof: pd.DataFrame) -> pd.DataFrame:
    baseline = "qSOFA vitali incompleto"
    if baseline not in oof:
        return pd.DataFrame()
    valid = np.isfinite(oof[baseline].to_numpy(dtype=float))
    if not oof.index.equals(pd.Index(frame.subject_id)):
        raise ValueError("Ordine dei pazienti incoerente tra feature e predizioni OOF")
    if not valid.any():
        return pd.DataFrame()
    y = frame.death_30d.to_numpy(dtype=int)[valid]
    return pd.DataFrame(
        [
            {
                "model": name,
                **metrics(y, oof[name].to_numpy()[valid], probabilistic=name != baseline),
            }
            for name in oof.columns
        ]
    )


# Addestra XGBoost sull’intera coorte per le previsioni dimostrative e le spiegazioni SHAP.
def fit_release_model(frame: pd.DataFrame) -> Pipeline:
    X = frame[feature_columns(frame)]
    y = frame.death_30d
    model = _pipeline(
        XGBClassifier(
            random_state=protocol()["SEED"],
            n_jobs=1,
            eval_metric="logloss",
            tree_method="hist",
            max_depth=protocol()["XGB_RELEASE_DEPTH"],
            n_estimators=protocol()["XGB_TREES"],
            learning_rate=protocol()["XGB_LEARNING_RATE"],
        )
    )
    model.fit(X, y)
    return model


# Restituisce i nomi dei predittori e i contributi TreeSHAP sui primi casi della coorte.
def shap_xgboost(frame: pd.DataFrame, max_samples: int | None = None):
    max_samples = protocol()["SHAP_CASES"] if max_samples is None else max_samples
    import shap

    X = frame[feature_columns(frame)]
    model = fit_release_model(frame)
    Xt = model.named_steps["impute"].transform(X.iloc[:max_samples])
    values = shap.TreeExplainer(model.named_steps["model"])(Xt)
    # Le attribuzioni spiegano il margine del modello; la sigmoide lo converte in rischio.
    margin = values.base_values + values.values.sum(axis=1)
    if not np.allclose(
        1 / (1 + np.exp(-margin)), model.predict_proba(X.iloc[:max_samples])[:, 1], atol=1e-5
    ):
        raise ValueError("I contributi TreeSHAP non ricostruiscono le predizioni")
    return X.columns.tolist(), values


# Stima gli intervalli al 95% delle metriche ricampionando i pazienti a predizioni fissate.
#
# Gli stessi indici ricampionati sono usati per tutti i modelli. La stratificazione mantiene la
# prevalenza e impedisce repliche prive di eventi. Il processo non ristima i modelli e non
# misura l'incertezza del riaddestramento.
def oof_intervals(
    frame: pd.DataFrame, oof: pd.DataFrame, repeats: int | None = None, *, on_step=None
) -> pd.DataFrame:
    repeats = protocol()["BOOTSTRAP_REPEATS"] if repeats is None else repeats
    if not oof.index.equals(pd.Index(frame.subject_id)) or not oof.index.is_unique:
        raise ValueError("Ordine o unicità dei pazienti non valido per il bootstrap")
    y = frame.death_30d.to_numpy()
    rng = np.random.default_rng(protocol()["SEED"])
    cases, controls = (np.flatnonzero(y == label) for label in (1, 0))
    samples = np.column_stack(
        [rng.choice(group, (repeats, len(group))) for group in (cases, controls)]
    )
    rows = []
    models = [name for name in oof if name not in {"SOFA grezzo", "qSOFA vitali incompleto"}]
    for model_index, name in enumerate(models):
        prob = oof[name].to_numpy()
        rank = oof["SOFA grezzo"].to_numpy() if name == "SOFA score" else prob
        estimators = [
            ("auc_roc", roc_auc_score, rank),
            ("auc_pr", average_precision_score, rank),
            ("brier", brier_score_loss, prob),
        ]
        for metric_index, (key, estimator, scores) in enumerate(estimators):
            if on_step is not None:
                on_step(
                    model_index * len(estimators) + metric_index,
                    len(models) * len(estimators),
                    f"{name} · {key}",
                )
            values = [estimator(y[idx], scores[idx]) for idx in samples]
            lower, upper = np.quantile(values, [0.025, 0.975])
            rows.append(
                dict(
                    model=name, metric=key, estimate=estimator(y, scores), lower=lower, upper=upper
                )
            )
    return pd.DataFrame(rows)
