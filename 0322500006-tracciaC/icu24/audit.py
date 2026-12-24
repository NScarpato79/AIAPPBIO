# Confronta i Brier score per variante del SOFA, modello e sottogruppo.

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss

from .metrics import metrics
from .models import sofa_calibrator
from .protocol import PROTOCOL


def recalibrate_sofa(comps, y, assignment, missing_points):
    # Stessi fold esterni del benchmark. Nessuna etichetta di test nel fit.
    fold = np.asarray(assignment)
    if not comps.index.equals(y.index) or not y.index.is_unique:
        raise ValueError("Indici non allineati o duplicati")
    fold_ids = range(1, PROTOCOL.outer_folds + 1)
    if fold.shape != (len(y),) or set(fold) != set(fold_ids):
        raise ValueError("Servono i cinque fold esterni originali")
    if missing_points not in (0, 1) or comps.shape[1] != 6:
        raise ValueError("Sono previste sei componenti e due sole ipotesi")
    if not (comps.isna() | comps.isin([0, 1, 2, 3, 4])).all().all():
        raise ValueError("Componenti SOFA non valide")
    score = comps.fillna(missing_points).sum(axis=1).to_frame("SOFA")
    predictions = np.full(len(y), np.nan)
    for k in fold_ids:
        tr, te = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        lr = sofa_calibrator().fit(score.iloc[tr], y.iloc[tr])
        predictions[te] = lr.predict_proba(score.iloc[te])[:, 1]
    assert np.isfinite(predictions).all() and ((0 <= predictions) & (predictions <= 1)).all()
    return predictions


def sofa_sensitivity(comps, y, oof, assignment):
    # Confronto appaiato sulla sola demo, mantenendo fisse le predizioni ML.
    if not oof.index.equals(y.index):
        raise ValueError("Previsioni non allineate agli esiti")
    results = []
    for points in (0, 1):
        p = recalibrate_sofa(comps, y, assignment, points)
        if points == 0:
            np.testing.assert_allclose(p, oof["SOFA + logit"], atol=1e-8)
        b = brier_score_loss(y, p)
        row = {"Punti per componente assente": points, "Brier SOFA": b}
        for name in ("Random Forest", "XGBoost"):
            row["Δ " + name] = brier_score_loss(y, oof[name]) - b
        results.append(row)
    return pd.DataFrame(results).set_index("Punti per componente assente")


def paired_deltas(y, oof, seed=PROTOCOL.seed, n=PROTOCOL.bootstrap_repeats):
    # Il confronto usa la differenza con segno tra errore del modello e di SOFA.
    # Si ricampionano le differenze per paziente senza riaddestrare i modelli.
    rng = np.random.default_rng(seed)
    losses = oof.sub(y, axis=0).pow(2)
    result = []
    for model in ["Random Forest", "XGBoost"]:
        diff = (losses[model] - losses["SOFA + logit"]).to_numpy()
        d = np.array([diff[rng.integers(len(diff), size=len(diff))].mean() for _ in range(n)])
        result.append(
            {
                "modello": model,
                "Δ Brier": diff.mean(),
                "P2.5": np.quantile(d, 0.025),
                "P97.5": np.quantile(d, 0.975),
            }
        )
    return pd.DataFrame(result).set_index("modello")


def subgroup_audit(c, oof):
    # Sopprime l'intera partizione se un gruppo non supera entrambe le soglie.
    if not c.index.is_unique or not c.index.equals(oof.index):
        raise ValueError("Indici non allineati o duplicati")
    if not c.target.isin([0, 1]).all():
        raise ValueError("Esito non binario")
    models = ["SOFA + logit", "Random Forest", "XGBoost"]
    rows = []
    # Si pubblicano solo etichette ammesse. Identificativi e indici restano interni.
    sex = c.sex.where(c.sex.isin(["F", "M"]))
    age = c.age.ge(65).map({True: "≥65", False: "<65"}).where(c.age.notna())
    for axis, group in [("Sesso", sex), ("Età", age)]:
        groups = group.groupby(group, observed=True).groups
        eligible = (
            not group.isna().any()
            and len(groups) == 2
            and all(
                c.loc[idx, "target"].eq(0).sum() >= 5 and c.loc[idx, "target"].eq(1).sum() >= 5
                for idx in groups.values()
            )
        )
        if not eligible:
            # Una riga di avviso, senza etichette di categoria, misure o numerosità.
            rows.append(
                {"Asse": axis, "Gruppo": "Soppresso", "n": "ND", **{name: "ND" for name in models}}
            )
            continue
        for label, idx in groups.items():
            y = c.loc[idx, "target"]
            rows.append(
                {
                    "Asse": axis,
                    "Gruppo": label,
                    "n": len(idx),
                    **{name: round(brier_score_loss(y, oof.loc[idx, name]), 3) for name in models},
                }
            )
    return pd.DataFrame(rows)


def pr_note(y, oof):
    # Interpreta l'area PR del predittore di prevalenza in modo verificabile.
    p = oof["Prevalenza"]
    if p.nunique() != 1:
        return "Per confrontare precisione e richiamo preferire AP, che non interpola i punti."
    m = metrics(y, p)
    return (
        f"**Attenzione all’area PR.** Il riferimento di prevalenza è costante. "
        f"L’AUC-PR di {m['AUC-PR']:.3f} è un artefatto del trapezio tra la precisione "
        f"convenzionale 1 a richiamo zero e la prevalenza {y.mean():.3f} a richiamo uno. "
        f"**Per il confronto precisione–richiamo preferire AP**, qui pari a {m['AP']:.3f}. "
        f"La AUC-ROC è {m['AUC-ROC']:.3f}."
    ).replace("0.", "0,")
