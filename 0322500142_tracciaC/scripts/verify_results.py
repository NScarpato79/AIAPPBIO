"""Ricostruisce le metriche esportate dalle predizioni, senza un nuovo training."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from icu_course.data import verify_demo_data
from icu_course.inference import load_release_artifact
from icu_course.modeling import metrics, oof_intervals, paired_reference_metrics
from icu_course.pipeline import build_cohort, load_vitals, make_features
from icu_course.sofa import SOFA_DOMAINS, first_day_scores

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/mimic-iv-demo-2.2"
verify_demo_data(DATA)
cohort = build_cohort(DATA)
frame = make_features(cohort, load_vitals(DATA, cohort))
oof = pd.read_csv(ROOT / "results/predictions_oof.csv", index_col="subject_id")
if not oof.index.equals(pd.Index(frame.subject_id)):
    raise ValueError("Ordine dei pazienti nelle predizioni non valido")
summary = pd.read_csv(ROOT / "results/metrics.csv").set_index("model")
for name in oof:
    score = oof[name].to_numpy()
    observed = np.isfinite(score)
    expected = metrics(
        frame.death_30d.to_numpy()[observed],
        score[observed],
        probabilistic=name != "qSOFA vitali incompleto",
    )
    for key, value in expected.items():
        if not np.isclose(value, summary.loc[name, key], equal_nan=True):
            raise ValueError(f"Metrica incoerente: {name}, {key}")
paired = paired_reference_metrics(frame, oof)
stored = pd.read_csv(ROOT / "results/reference_comparison.csv")
pd.testing.assert_frame_equal(paired, stored, check_dtype=False, rtol=1e-9, atol=1e-12)
info = json.loads(
    (ROOT / "results/summary.json").read_text(),
    parse_constant=lambda item: (_ for _ in ()).throw(ValueError(item)),
)
if (info["n"], info["events"]) != (len(cohort), int(cohort.death_30d.sum())):
    raise ValueError("Numerosità incoerenti nel riepilogo")
load_release_artifact(ROOT / "artifacts")
print("Verificati: hash, ordine dei pazienti, metriche OOF, confronto sui casi comuni e artefatto")

# Controllo indipendente delle due uscite SOFA. Gli indici di discriminazione
# usano il punteggio intero, mentre gli errori probabilistici usano il fit OOF.

day = build_cohort(DATA, hours=24)
scores = first_day_scores(DATA, day)
disk_scores = pd.read_csv(ROOT / "results/sofa_domains_24h.csv")
pd.testing.assert_frame_equal(scores.astype(float), disk_scores.astype(float))
assert scores[SOFA_DOMAINS].fillna(0).sum(axis=1).eq(scores.sofa_score).all()
day_oof = pd.read_csv(ROOT / "results/predictions_oof_24h.csv", index_col="subject_id")
pd.testing.assert_index_equal(day_oof.index, pd.Index(day.subject_id))
np.testing.assert_array_equal(day_oof["SOFA grezzo"], scores.sofa_score)
day_summary = pd.read_csv(ROOT / "results/metrics_24h.csv").set_index("model")
for name in day_summary.index:
    expected = metrics(day.death_30d, day_oof[name])
    if name == "SOFA score":
        rank = metrics(day.death_30d, scores.sofa_score, probabilistic=False)
        expected.update({key: rank[key] for key in ("auc_roc", "auc_pr")})
    np.testing.assert_allclose(day_summary.loc[name, list(expected)], list(expected.values()))
for row in pd.read_csv(ROOT / "results/intervals.csv").itertuples():
    table = summary if row.hours == 6 else day_summary
    assert np.isclose(table.loc[row.model, row.metric], row.estimate)
    assert 0 <= row.lower <= row.estimate <= row.upper <= 1
print("Verificati dominio per dominio il SOFA reale e i risultati a 24 ore")

# Questi due riepiloghi riproducono l'analisi di sensibilità e la tabella
# sull'equità della relazione riutilizzando le predizioni, senza nuovi fit.
complete = scores.domains_observed.eq(6).to_numpy()
print("AUC ROC nel sottogruppo con sei domini osservati:")
for name in day_summary.index:
    rank = day_oof["SOFA grezzo"] if name == "SOFA score" else day_oof[name]
    value = metrics(
        day.death_30d.to_numpy()[complete], rank.to_numpy()[complete], probabilistic=False
    )["auc_roc"]
    print(f"  {name}: {value:.3f}")

for hours, population, predictions in [(6, cohort, oof), (24, day, day_oof)]:
    patients = population.set_index("subject_id")
    for label, mask in [
        ("F", patients.gender.eq("F")),
        ("M", patients.gender.eq("M")),
        ("<65", patients.age.lt(65)),
        ("≥65", patients.age.ge(65)),
    ]:
        subgroup = patients.loc[mask].reset_index()
        # Si riutilizzano le predizioni OOF e il bootstrap stratificato del protocollo
        # entro ciascun gruppo. Gli intervalli sono condizionati agli eventi osservati.
        intervals = oof_intervals(subgroup, predictions.loc[subgroup.subject_id, ["XGBoost"]])
        brier = intervals.set_index("metric").loc["brier"]
        print(
            f"{hours} h, {label}: {len(subgroup)} casi, {subgroup.death_30d.sum()} eventi, "
            f"Brier {brier.estimate:.3f} [{brier.lower:.3f}–{brier.upper:.3f}]"
        )
