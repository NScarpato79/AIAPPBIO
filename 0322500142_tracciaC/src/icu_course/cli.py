"""Entrypoint CLI per preparare dati, benchmark e modello demo."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd

from icu_course.data import ensure_demo_data, verify_demo_data
from icu_course.figures import report_figures
from icu_course.inference import save_release_artifact
from icu_course.modeling import nested_benchmark, oof_intervals, paired_reference_metrics
from icu_course.pipeline import build_cohort, load_vitals, make_features
from icu_course.settings import protocol
from icu_course.sofa import first_day_features


# Esegue i confronti alla finestra precoce scelta e a 24 ore e salva metriche, predizioni,
# grafici e modello finale.
def analyze(project_dir: Path, *, data_dir: Path | None = None, progress=None) -> dict:
    # Un tracker Gradio senza iterabili ha lunghezza zero ma può già inviare aggiornamenti.
    report = progress if progress is not None else (lambda fraction, desc: None)

    # Converte i passi di una fase nella frazione corrispondente della barra complessiva.
    def phase(start, end, label):
        return lambda done, total, detail: report(
            start + (end - start) * done / total, desc=f"{label} · {detail}"
        )

    data = data_dir if data_dir is not None else project_dir / "data/mimic-iv-demo-2.2"
    hours = protocol()["EARLY_HOURS"]
    output = project_dir / "results"
    verify_demo_data(data)
    output.mkdir(parents=True, exist_ok=True)
    report(0.1, desc="Selezione della coorte e controlli di qualità")
    cohort = build_cohort(data, hours=hours)
    vitals = load_vitals(data, cohort)
    features = make_features(cohort, vitals, hours=hours)
    report(0.22, desc="Validazione annidata alla finestra precoce")
    folds, summary, oof = nested_benchmark(
        features, on_step=phase(0.22, 0.37, f"Validazione a {hours} ore")
    )
    folds.to_csv(output / "folds.csv", index=False)
    summary.to_csv(output / "metrics.csv", index=False)
    oof.to_csv(output / "predictions_oof.csv")
    paired_reference_metrics(features, oof).to_csv(output / "reference_comparison.csv", index=False)
    # Il secondo landmark ridefinisce eleggibilità, serie temporali ed esito.
    # Il confronto con il SOFA usa esclusivamente i predittori e gli esiti ricalcolati a 24 ore.
    report(0.37, desc="Ricostruzione dei sei domini SOFA")
    day, domains = first_day_features(data)
    report(0.48, desc="Validazione annidata a 24 ore")
    day_folds, day_summary, day_oof = nested_benchmark(
        day, on_step=phase(0.48, 0.62, "Validazione a 24 ore")
    )
    day_folds.to_csv(output / "folds_24h.csv", index=False)
    day_summary.to_csv(output / "metrics_24h.csv", index=False)
    day_oof.to_csv(output / "predictions_oof_24h.csv")
    domains.to_csv(output / "sofa_domains_24h.csv", index=False)
    report(0.62, desc="Intervalli bootstrap sulle predizioni fuori campione")
    intervals = pd.concat(
        [
            oof_intervals(
                features, oof, on_step=phase(0.62, 0.72, f"Bootstrap a {hours} ore")
            ).assign(hours=hours),
            oof_intervals(day, day_oof, on_step=phase(0.72, 0.82, "Bootstrap a 24 ore")).assign(
                hours=24
            ),
        ],
        ignore_index=True,
    )
    intervals.to_csv(output / "intervals.csv", index=False)
    total = pd.read_csv(data / "hosp/patients.csv.gz").subject_id.nunique()
    report(0.82, desc="Figure e interpretabilità TreeSHAP")
    report_figures(output / "figures", total, cohort, vitals, features, day, oof, intervals)
    report(0.95, desc="Salvataggio del modello e delle metriche")
    artifact_meta = save_release_artifact(features, project_dir / "artifacts")
    info = {
        "settings": protocol(),
        "n": len(cohort),
        "events": int(cohort.death_30d.sum()),
        "n_vitals": len(vitals),
        "day_n": len(day),
        "day_events": int(day.death_30d.sum()),
        "summary": summary.to_dict(orient="records"),
        "missingness": features.isna().mean().to_dict(),
        "artifact": artifact_meta,
    }

    # Converte i mancanti in null, mantenendo JSON valido anche per altri lettori.
    def json_safe(value):
        if isinstance(value, dict):
            return {key: json_safe(item) for key, item in value.items()}
        if isinstance(value, list):
            return [json_safe(item) for item in value]
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value

    info = json_safe(info)
    (output / "summary.json").write_text(
        json.dumps(info, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )
    print(summary.round(3).to_string(index=False))
    return info


# Legge le opzioni da riga di comando, avvia il download se richiesto ed esegue l’analisi.
def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Benchmark ICU su tabelle locali del demo")
    parser.add_argument(
        "--project-dir",
        type=Path,
        default=Path.cwd(),
        help="Cartella contenente data/; default: directory corrente",
    )
    parser.add_argument("--download", action="store_true", help="Scarica solo il demo pubblico")
    args = parser.parse_args(argv)
    if args.download:
        ensure_demo_data(args.project_dir / "data/mimic-iv-demo-2.2")
    analyze(args.project_dir.resolve())


if __name__ == "__main__":
    main()
