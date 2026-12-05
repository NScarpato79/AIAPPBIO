"""Smoke test dell'analisi completa e dell'artefatto release."""

import json
import shutil
from pathlib import Path

from icu_course import cli
from icu_course.cli import analyze

PROJECT = Path(__file__).resolve().parents[1]


# Verifica che la pipeline completa produca un riepilogo coerente, metriche e modello.
def test_complete_analysis_writes_consistent_outputs(tmp_path):
    target = tmp_path / "data/mimic-iv-demo-2.2"
    target.parent.mkdir(parents=True)
    shutil.copytree(PROJECT / "data/mimic-iv-demo-2.2", target)
    info = analyze(tmp_path)
    saved = json.loads(
        (tmp_path / "results/summary.json").read_text(),
        parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)),
    )
    assert saved["n"] == info["n"] == 97
    assert saved["events"] == 12
    assert (tmp_path / "results/metrics.csv").exists()
    assert (tmp_path / "artifacts/model.joblib").exists()
    assert saved["artifact"]["clinical_use"] is False
    baseline = next(row for row in saved["summary"] if row["model"] == "qSOFA vitali incompleto")
    assert baseline["brier"] is None and baseline["ece"] is None


# Verifica che la CLI usi la directory corrente quando il percorso del progetto è omesso.
def test_cli_uses_working_directory_after_installation(tmp_path, monkeypatch):
    calls = []
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "analyze", lambda project: calls.append(project))
    cli.main([])
    assert calls == [tmp_path]
