# Confronta i modelli a 24 ore e misura quanto cambia la stima se manca un esame.

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .audit import paired_deltas, recalibrate_sofa, sofa_sensitivity, subgroup_audit
from .features import EXAMS, FEATURES, build_features
from .metrics import metrics
from .organs import organ_data, sofa_components
from .protocol import DEFAULT_CACHE, PROTOCOL
from .reference import reference
from .signals import hourly
from .source import download_demo, extract
from .validation import validate


@dataclass
class Study:
    # y, oof, domains e shap condividono l'indice di degenza. I modelli XGBoost
    # seguono l'ordine dei fold esterni. export.archive seleziona i soli aggregati.

    flow: pd.Series
    missing: pd.DataFrame
    coverage: dict
    domains: pd.DataFrame
    y: pd.Series
    oof: pd.DataFrame
    scores: pd.DataFrame
    folds: pd.DataFrame
    shap: pd.DataFrame
    models: list
    sensitivity: pd.DataFrame
    deltas: pd.DataFrame
    groups: pd.DataFrame
    variants: pd.DataFrame
    masking: pd.DataFrame


def mask_test(x, y, models, assignment, original):
    # Per ogni esame si riusa la pipeline del fold che ha escluso il paziente.
    # Lo scarto in punti percentuali riguarda i valori osservati. Il Δ Brier
    # è la differenza tra gli errori medi dopo e prima sull'intera coorte.
    rows = []
    for field in EXAMS:
        z = x[FEATURES].copy()
        observed = z[field].notna()
        z[field] = np.nan
        p = pd.Series(index=x.index, dtype=float)
        for k, model in enumerate(models, 1):
            test = assignment == k
            p.loc[test] = model.predict_proba(z.loc[test])[:, 1]
        np.testing.assert_allclose(p[~observed], original[~observed], atol=2e-6)
        gap = (p - original).abs()
        rows.append(
            [
                field,
                int(observed.sum()),
                100 * gap[observed].mean(),
                ((p - y) ** 2).mean() - ((original - y) ** 2).mean(),
            ]
        )
    return pd.DataFrame(
        rows, columns=["Variabile", "Osservati", "Scarto assoluto pp", "Δ Brier"]
    ).set_index("Variabile")


def run(cache=DEFAULT_CACHE):
    # cache è la directory con hosp/ e icu/. Restituisce lo Study a 24 ore.
    # Per il confronto a 48 ore usare windows.paired_windows sulla stessa cache.
    return analyse(*extract(download_demo(cache)))


def analyse(cohort, flow, tables):
    # Gli argomenti sono le tre uscite di source.extract a 24 ore.
    # I domini mancanti restano NaN per poter verificare entrambe le imputazioni.
    if not (cohort.cutoff - cohort.t0).eq(pd.Timedelta(hours=PROTOCOL.primary_hours)).all():
        raise ValueError("Il confronto SOFA richiede il primo giorno")
    ids = cohort.index
    markers, gas = organ_data(tables, ids, with_gas=True)
    domains = reference(cohort, tables, markers, gas)
    historical = sofa_components(markers)
    x, missing = build_features(cohort, tables["chartevents"], markers)
    coverage = {}
    for h in PROTOCOL.coverage_limits:
        _, grid, _ = hourly(tables["chartevents"], ids, h)
        coverage[h] = grid.notna().groupby(level=1).mean().T
    x["SOFA"] = domains.fillna(0).sum(axis=1)
    y = cohort.target.astype(int)
    result = validate(x, y)
    oof, assignment = result.oof, result.assignment
    alternatives = []
    for name, components, points in [
        ("SQL MIT-LCP", domains, 0),
        ("SQL con +1", domains, 1),
        ("Regole precedenti", historical, 0),
    ]:
        raw = components.fillna(points).sum(axis=1)
        p = recalibrate_sofa(components, y, assignment, points)
        alternatives.append(
            dict(regola=name, modificati=int(raw.ne(x.SOFA).sum()), **metrics(y, p, raw))
        )
    return Study(
        flow=flow,
        missing=missing,
        coverage=coverage,
        domains=domains,
        y=y,
        oof=oof,
        scores=result.scores,
        folds=result.folds,
        shap=result.shap,
        models=result.xgb_models,
        sensitivity=sofa_sensitivity(domains, y, oof, assignment),
        deltas=paired_deltas(y, oof),
        groups=subgroup_audit(cohort, oof),
        variants=pd.DataFrame(alternatives).set_index("regola"),
        masking=mask_test(x, y, result.xgb_models, assignment, oof.XGBoost),
    )
