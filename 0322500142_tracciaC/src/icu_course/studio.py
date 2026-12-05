"""Esecuzioni persistenti, risultati e figure dell'interfaccia Gradio."""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd
from PIL import Image

from icu_course.cli import analyze
from icu_course.data import ensure_demo_data
from icu_course.settings import using_protocol

# La generazione delle figure usa Matplotlib. Una sola analisi alla volta per processo.
_analysis_lock = Lock()
FIGURES = (
    ("coorte", "Selezione della coorte"),
    ("copertura_oraria", "Copertura oraria dei segni vitali"),
    ("mancanti", "Predittori mancanti"),
    ("curve_{hours}h", "Discriminazione e calibrazione"),
    ("benchmark_24h", "Modelli e SOFA a 24 ore"),
    ("shap_globale", "TreeSHAP · contributi globali"),
    ("shap_locale", "TreeSHAP · spiegazione individuale"),
)


# Elenca solo esecuzioni pubblicate integralmente; una directory temporanea è invisibile alla GUI.
def runs(root: Path) -> list[str]:
    folder = root / "analisi"
    if not folder.is_dir():
        return []
    return sorted(
        (
            p.name
            for p in folder.iterdir()
            if not p.name.startswith(".") and (p / "risultati.zip").is_file()
        ),
        reverse=True,
    )


# Risolve soltanto identificativi prodotti dal servizio sotto la sua cartella delle analisi.
def run_path(root: Path, key: str) -> Path:
    if key not in runs(root):
        raise ValueError("Seleziona un’analisi completata.")
    return root / "analisi" / key


# Calcola i risultati in isolamento e li rende visibili insieme al modello solo a fine analisi.
def run_analysis(
    root: Path, name: str, values: dict, *, initial: bool = False, progress=None
) -> str:
    if not isinstance(name, str) or not re.fullmatch(r"[\w -]{1,48}", name) or not name.strip():
        raise ValueError("Usa da 1 a 48 lettere, cifre, spazi, trattini o underscore per il nome.")
    with _analysis_lock, using_protocol(values):
        existing = runs(root)
        if initial and existing:
            return existing[0]

        # La preparazione dei dati occupa la prima parte della barra, anche al primo download.
        def table_progress(fraction, label):
            if progress is not None:
                progress(0.04 + 0.05 * fraction, desc=label)

        data = ensure_demo_data(root / "cache/mimic-iv-demo-2.2", on_table=table_progress)
        folder = root / "analisi"
        folder.mkdir(parents=True, exist_ok=True)
        key = f"{datetime.now():%Y%m%d-%H%M%S} · {name.strip()} · {uuid4().hex[:6]}"
        with TemporaryDirectory(dir=folder, prefix=".in-corso-") as tmp:
            work = Path(tmp) / "output"
            analyze(work, data_dir=data, progress=progress)
            result = work / "results"
            with ZipFile(work / "risultati.zip", "w", ZIP_DEFLATED) as archive:
                for file in sorted(result.rglob("*")):
                    if file.is_file():
                        archive.write(file, file.relative_to(result))
            work.rename(folder / key)
    return key


FIGURE_GROUPS = {
    "Tutte": FIGURES,
    "Coorte e dati": FIGURES[:3],
    "Prestazioni": FIGURES[3:5],
    "Interpretabilità": FIGURES[5:],
}


# Mostra gli SVG originali e usa i PNG per le analisi salvate prima dell’esportazione vettoriale.
def render_figures(result: Path, hours: int, group: str = "Tutte"):
    pictures = []
    for stem, caption in FIGURE_GROUPS[group]:
        svg = result / "figures" / (stem.format(hours=hours) + ".svg")
        if svg.is_file():
            # Gradio incorpora il contenuto SVG quando il percorso è passato come stringa.
            pictures.append((str(svg), caption))
        else:
            with Image.open(svg.with_suffix(".png")) as image:
                pictures.append((image.copy(), caption))
    return pictures


# Carica figure e tabelle dalla stessa esecuzione.
def read_results(root: Path, key: str):
    directory = run_path(root, key)
    result = directory / "results"
    info = json.loads((result / "summary.json").read_text(encoding="utf-8"))
    hours = info["settings"]["EARLY_HOURS"]
    pictures = render_figures(result, hours)
    tables = [
        pd.read_csv(result / name)
        for name in ("metrics.csv", "metrics_24h.csv", "intervals.csv", "sofa_domains_24h.csv")
    ]
    early, day, intervals, domains = tables
    completeness = (
        domains.groupby("domains_observed", as_index=False)
        .agg(pazienti=("sofa_score", "size"), sofa_medio=("sofa_score", "mean"))
        .rename(columns={"domains_observed": "Domini osservati"})
    )
    return info, pictures, early, day, intervals, completeness
