"""Interfaccia Gradio per esplorare, riprodurre e applicare l’analisi ICU."""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from pathlib import Path

import gradio as gr
import pandas as pd

from icu_course.inference import INPUT_COLUMNS, load_release_artifact, predict_demo
from icu_course.settings import DEFAULTS
from icu_course.studio import (
    FIGURE_GROUPS,
    read_results,
    render_figures,
    run_analysis,
    run_path,
    runs,
)
from icu_course.ui_progress import SessionProgress

PROJECT_FOLDER = "elaborato_0322508INGINF05II_0322500142"

# I nomi delle chiavi seguono le impostazioni del protocollo scientifico.
GROUPS = {
    "Coorte e validazione": {
        "EARLY_HOURS": "Finestra precoce (ore)",
        "FORWARD_FILL_HOURS": "Propagazione massima (ore)",
        "SEED": "Seme casuale",
        "OUTER_FOLDS": "Fold esterni",
        "INNER_FOLDS": "Fold interni",
        "BOOTSTRAP_REPEATS": "Repliche bootstrap",
    },
    "Imputazione e regressione logistica": {
        "IMPUTER_ITERATIONS": "Iterazioni di imputazione",
        "IMPUTER_TOLERANCE": "Tolleranza",
        "LOGISTIC_C": "Griglia C",
        "LOGISTIC_ITERATIONS": "Iterazioni della regressione",
    },
    "Random Forest e XGBoost": {
        "RF_DEPTHS": "Profondità Random Forest",
        "RF_TREES": "Alberi Random Forest",
        "XGB_DEPTHS": "Profondità XGBoost",
        "XGB_RELEASE_DEPTH": "Profondità del modello finale",
        "XGB_TREES": "Alberi XGBoost",
        "XGB_LEARNING_RATE": "Learning rate XGBoost",
    },
    "Calibrazione, TreeSHAP e figure": {
        "ECE_BINS": "Intervalli per ECE",
        "CALIBRATION_BINS": "Gruppi per la calibrazione",
        "SHAP_CASES": "Casi da spiegare",
        "FIGURE_DPI": "Risoluzione PNG (DPI)",
    },
}
COLUMNS = {
    "model": "Modello",
    "n_evaluated": "Pazienti",
    "events_evaluated": "Decessi",
    "auc_roc": "AUC ROC",
    "auc_pr": "Average precision",
    "brier": "Brier",
    "ece": "ECE",
}
UNITS = {
    "heart_rate": "FC (bpm)",
    "sbp": "PAS (mmHg)",
    "resp_rate": "FR (atti/min)",
    "spo2": "SpO₂ (%)",
    "map": "PAM (mmHg)",
}
STYLE = """
.gradio-container {max-width:1280px!important;margin:auto!important}
.icu-hero {background:#123d44;color:#fff;padding:clamp(20px,3vw,34px);border-radius:16px;
  border-left:7px solid #65cdb0;margin:6px 0 15px}
.icu-hero h1 {font-size:clamp(1.75rem,4vw,3rem);letter-spacing:-.035em;line-height:1.13;
  color:#fff;margin:6px 0 12px;max-width:1060px;text-wrap:balance}
.icu-hero p {color:#dcf2ef;margin:0;max-width:830px}
.icu-course {display:flex;flex-wrap:wrap;gap:3px 20px;margin-bottom:16px;
  padding-bottom:12px;border-bottom:1px solid #477174;font-size:.85rem;color:#d1ede9}
.icu-course strong {width:100%;letter-spacing:.035em;color:#a6f4df;font-size:.82rem}
.icu-course span {overflow-wrap:anywhere}
#icu-figures .gallery-item .thumbnail-item {aspect-ratio:1.75/1;background:white}
#icu-figures .gallery-item img {padding:8px 6px 26px;box-sizing:border-box}
#icu-figures .caption-label {opacity:1;color:#123d44;background:#eff6f5;font-weight:600}
@media (max-width:680px) {
  #icu-figures .grid-container {grid-template-columns:repeat(2,minmax(0,1fr))!important}
  .icu-hero h1 {font-size:1.75rem}
}
.icu-stats {display:grid;grid-template-columns:repeat(auto-fit,minmax(145px,1fr));gap:10px}
.icu-stat {padding:14px 18px;border:1px solid var(--border-color-primary,#a8bcc1);
  border-radius:12px;background:var(--block-background-fill,#fff)}
.icu-stat strong {display:block;font-size:1.6rem;line-height:1.25;color:var(--body-text-color)}
.icu-stat span {font-size:.86rem;color:var(--body-text-color)}
#icu-run-actions {scroll-margin-block:12px}
.icu-progress {padding:12px 16px;border:1px solid var(--border-color-primary,#a8bcc1);
  border-radius:12px;color:var(--body-text-color)}
.icu-progress > div {display:flex;align-items:baseline;gap:12px;margin-bottom:8px}
.icu-progress strong {font-variant-numeric:tabular-nums;white-space:nowrap}
.icu-progress progress {display:block;width:100%;height:12px;border:0;border-radius:6px;
  overflow:hidden;accent-color:#078776}
.icu-progress progress[value]::-webkit-progress-bar {background:#dce7e6}
.icu-progress progress[value]::-webkit-progress-value {background:#078776}
.icu-progress progress[value]::-moz-progress-bar {background:#078776}
.gradio-container {width:100%!important;min-width:0!important;box-sizing:border-box}
.icu-hero .icu-course span {color:#dcf2ef!important}
@media (max-width:680px) {
  .gradio-container .main.fillable {width:100%;min-width:0;
    padding:12px!important;box-sizing:border-box}
  .gradio-container main.contain, .gradio-container .tabs {min-width:0;max-width:100%}
  .gradio-container .tab-wrapper, .gradio-container .tab-container
    {min-width:0;max-width:100%}
  .icu-stats {grid-template-columns:repeat(2,minmax(0,1fr))}
  .icu-stat {padding:10px 12px}
  .icu-course span {width:100%}
}

"""


# Prepara le righe del caso fittizio per la finestra temporale del modello selezionato.
def example_table(hours: int = 6) -> pd.DataFrame:
    rows = [
        [0, 88, 122, 19, 97, 82],
        [1, 91, 118, 20, 97, 80],
        [2, 94, 116, 21, 96, 78],
        [3, 96, 112, 22, 96, 76],
        [4, 98, 109, 23, 95, 74],
        [5, 101, 106, 24, 95, 72],
    ]
    rows.extend([[i, None, None, None, None, None] for i in range(6, hours)])
    return pd.DataFrame(rows[:hours], columns=INPUT_COLUMNS)


# Mostra le numerosità osservate nelle due coorti dell’esecuzione corrente.
def cohort_cards(info):
    hours = info["settings"]["EARLY_HOURS"]
    items = (
        (info["n"], f"Pazienti a {hours} h"),
        (info["events"], "Decessi nella coorte precoce"),
        (info["day_n"], "Pazienti a 24 h"),
        (info["day_events"], "Decessi nella coorte a 24 h"),
    )
    return (
        '<div class="icu-stats">'
        + "".join(
            f'<div class="icu-stat"><strong>{value}</strong><span>{label}</span></div>'
            for value, label in items
        )
        + "</div>"
    )


# Crea i campi Gradio a partire dai valori predefiniti e conserva l’ordine per la lettura.
def settings_controls():
    fields = {}
    for idx, (title, labels) in enumerate(GROUPS.items()):
        with gr.Accordion(title, open=idx == 0):
            keys = list(labels)
            for offset in range(0, len(keys), 3):
                with gr.Row():
                    for key in keys[offset : offset + 3]:
                        value = DEFAULTS[key]
                        if isinstance(value, list):
                            field = gr.Textbox(
                                label=f"{labels[key]} · {key}",
                                value=json.dumps(value),
                                info="Lista JSON; null indica profondità illimitata."
                                if key == "RF_DEPTHS"
                                else "Lista di valori in formato JSON.",
                            )
                        else:
                            field = gr.Number(
                                label=f"{labels[key]} · {key}",
                                value=value,
                                precision=0 if isinstance(value, int) else None,
                            )
                        fields[key] = field
    with gr.Accordion("Limiti di plausibilità dei segni vitali", open=False):
        bounds = gr.Dataframe(
            headers=["Misura", "Minimo", "Massimo"],
            value=[[UNITS[k], *v] for k, v in DEFAULTS["BOUNDS"].items()],
            datatype=["str", "number", "number"],
            type="array",
            interactive=True,
            label="Intervalli inclusivi nelle unità indicate · BOUNDS",
        )
    return fields, bounds


# Costruisce l’applicazione Gradio condivisa da Docker e dal notebook Colab.
def build_app(artifact_dir: str | Path | None = None, *, workspace: str | Path | None = None):
    root = Path(workspace or os.environ.get("ICU_WORKSPACE", Path.cwd() / PROJECT_FOLDER)).resolve()

    default_folder = os.environ.get("ICU_PROJECT_FOLDER", PROJECT_FOLDER)

    # La cartella standard conserva il percorso storico. Ogni altro progetto ha un’area distinta.
    def project_path(folder):
        if not isinstance(folder, str) or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", folder
        ):
            raise ValueError(
                "PROJECT_FOLDER richiede da 1 a 80 lettere, cifre, trattini o underscore."
            )
        return root if folder == default_folder else root / "progetti" / folder

    # Compone il selettore con nomi leggibili e chiavi univoche, anche fra cartelle diverse.
    def choices():
        folders = [default_folder]
        projects = root / "progetti"
        if projects.is_dir():
            folders.extend(
                p.name
                for p in projects.iterdir()
                if p.is_dir()
                and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", p.name)
                and p.name != default_folder
            )
        entries = []
        for folder in folders:
            for run in runs(project_path(folder)):
                stamp, title, _ = run.split(" · ", 2)
                when = f"{stamp[6:8]}/{stamp[4:6]}/{stamp[:4]} {stamp[9:11]}:{stamp[11:13]}"
                label = (
                    f"{title} · {when}"
                    if folder == default_folder
                    else f"{folder} / {title} · {when}"
                )
                key = run if folder == default_folder else f"{folder}/{run}"
                entries.append((label, key))
        return sorted(entries, key=lambda entry: entry[1].split("/")[-1], reverse=True)

    # Separa il progetto dal nome di esecuzione e verifica che il risultato sia completo.
    def locate(key):
        folder, separator, run = key.partition("/")
        if not separator:
            folder, run = default_folder, key
        location = project_path(folder)
        return folder, location, run, run_path(location, run)

    # Prepara tutti i componenti con risultati, impostazioni e modello della stessa esecuzione.
    def select_run(key, progress=gr.Progress()):  # noqa: B008
        if not key:
            saved = choices()
            key = (
                saved[0][1]
                if saved
                else run_analysis(root, "Protocollo standard", {}, initial=True, progress=progress)
            )
        folder, location, run, directory = locate(key)
        info, pictures, early, day, intervals, domains = read_results(location, run)
        settings = info["settings"]
        hours = settings["EARLY_HOURS"]
        # Serviamo un archivio di soli risultati dall'area temporanea consentita da Gradio.
        archive = Path(tempfile.gettempdir()) / "icu-exports" / key / "risultati.zip"
        archive.parent.mkdir(parents=True, exist_ok=True)
        if not archive.exists():
            with tempfile.NamedTemporaryFile(dir=archive.parent, delete=False) as handle:
                with (directory / "risultati.zip").open("rb") as source:
                    shutil.copyfileobj(source, handle)
            Path(handle.name).replace(archive)
        return (
            key,
            gr.Dropdown(choices=choices(), value=key),
            cohort_cards(info),
            pictures,
            gr.Dataframe(
                value=early.rename(columns=COLUMNS).round(3), label=f"Previsione a {hours} ore"
            ),
            day.rename(columns=COLUMNS).round(3),
            intervals.replace(
                {"metric": {"auc_roc": "AUC ROC", "auc_pr": "Average precision", "brier": "Brier"}}
            )
            .rename(
                columns={
                    "hours": "Ore",
                    "model": "Modello",
                    "metric": "Metrica",
                    "estimate": "Stima",
                    "lower": "Limite inferiore",
                    "upper": "Limite superiore",
                }
            )
            .round(3),
            domains.rename(columns={"pazienti": "Pazienti", "sofa_medio": "SOFA medio"}).round(1),
            {"PROJECT_FOLDER": folder, "RUN_NAME": run.split(" · ")[1], **settings},
            str(archive),
            example_table(hours),
            f"**{run.split(' · ')[1]}** · modello XGBoost a **{hours} ore**. "
            "Inserisci una riga per ora.",
            "",
            "",
            gr.Radio(value="Tutte", interactive=True),
        )

    # Cambia il gruppo di figure senza avviare un nuovo addestramento.
    def filter_figures(key, group):
        if not key:
            return []
        result = locate(key)[3] / "results"
        settings = json.loads((result / "summary.json").read_text())["settings"]
        return render_figures(result, settings["EARLY_HOURS"], group)

    # Usa l’analisi visibile e apre la prima figura del nuovo gruppo, anche dopo uno zoom.
    def show_group(key, group):
        if not key:
            return gr.skip()
        return gr.update(value=filter_figures(key, group), selected_index=0, preview=True)

    # Registra la preparazione iniziale per chi richiede un’analisi mentre è ancora in corso.
    def initial_run(session, progress=gr.Progress()):  # noqa: B008
        with session.track("initial", progress) as report:
            selected = select_run(None, progress=report)
            report(1, desc="Analisi iniziale pronta")
            return selected

    # Mostra subito la richiesta e attiva le letture brevi anche se il calcolo è ancora in coda.
    def begin_run(session):
        session.enqueue()
        return (
            gr.update(value=session.current().html(), visible=True),
            gr.Timer(active=True),
            gr.Button(interactive=False),
        )

    # Legge il progresso senza attendere la fine del calcolo e ferma il timer al termine.
    def read_progress(session):
        step = session.current()
        if step.finished:
            return step.html(), gr.Timer(active=False), gr.Button(interactive=True)
        return step.html(), gr.skip(), gr.skip()

    # Valida i controlli, esegue il protocollo e apre i risultati appena calcolati.
    def calculate(folder, name, session, progress=gr.Progress(), *args):  # noqa: B008
        try:
            with session.track("manual", progress) as report:
                report(0, desc="Richiesta ricevuta · attesa del turno di calcolo")
                values = {}
                for key, raw in zip(fields, args[:-1], strict=True):
                    values[key] = json.loads(raw) if isinstance(DEFAULTS[key], list) else raw
                rows = args[-1]
                if [r[0] for r in rows] != list(UNITS.values()):
                    raise ValueError("Mantieni le cinque misure nell’ordine indicato.")
                values["BOUNDS"] = {k: [r[1], r[2]] for k, r in zip(UNITS, rows, strict=True)}
                run = run_analysis(project_path(folder), name, values, progress=report)
                key = run if folder == default_folder else f"{folder}/{run}"
                report(0.98, desc="Preparazione delle figure e delle tabelle")
                selected = select_run(key)
                report(1, desc="Analisi completata")
                return (*selected, gr.Tabs(selected="risultati"))
        except (ValueError, OSError) as exc:
            raise gr.Error(str(exc)) from exc

    # Applica il modello selezionato con gli stessi limiti e la stessa imputazione temporale.
    def respond(age, sex, table, key):
        try:
            if key:
                directory = locate(key)[3]
                artifact = directory / "artifacts"
            elif artifact_dir and (Path(artifact_dir) / "model.joblib").is_file():
                artifact = Path(artifact_dir)
            else:
                raise ValueError("Attendi il caricamento o seleziona un’analisi nei risultati.")
            model, meta = load_release_artifact(artifact)
            risk, quality = predict_demo(age, sex, table, model, meta)
            return f"Rischio dimostrativo: {risk:.1%} | modello {meta['model_version']}", quality
        except (ValueError, RuntimeError) as exc:
            return "Input non valido", str(exc)

    with gr.Blocks(title="Mortalità a 30 giorni · ICU", analytics_enabled=False) as app:
        state = gr.State()
        session = gr.State(SessionProgress())
        gr.HTML(
            '<header class="icu-hero"><div class="icu-course">'
            "<strong>INTELLIGENZA ARTIFICIALE PER APPLICAZIONI BIOMEDICHE"
            " - 0322508INGINF05II</strong>"
            "<span>Prof.ssa Noemi Scarpato</span>"
            "<span>ELABORATO_DEL_2026_10_13_15_00_17 Traccia C</span></div>"
            "<h1>Mortalità a 30 giorni in terapia intensiva</h1>"
            "<p>MIMIC-IV Clinical Database Demo v2.2 · Validazione interna per paziente. "
            "Confronto tra regressione logistica, Random Forest, XGBoost e SOFA a 24 ore."
            "</p></header>"
        )
        # Il clic attiva il timer, che continua a leggere lo stato anche cambiando scheda.
        progress_timer = gr.Timer(1.0, active=False)
        with gr.Tabs(selected="configura") as tabs:
            with gr.Tab("Settings", id="configura"):
                gr.Markdown(
                    "### Configura il protocollo\nIl confronto con il SOFA resta fissato a 24 ore."
                )
                with gr.Row():
                    folder_input = gr.Textbox(
                        label="Cartella del progetto · PROJECT_FOLDER",
                        value=default_folder,
                        info="Le cartelle aggiuntive sono salvate in progetti/ nel workspace.",
                    )
                    name = gr.Textbox(
                        label="Nome dell’analisi · RUN_NAME",
                        value="analisi_standard",
                        info="Ogni esecuzione conserva i propri risultati.",
                    )
                fields, bounds = settings_controls()
                with gr.Column(elem_id="icu-run-actions"):
                    # La barra appare al clic, subito sopra la riga dei pulsanti.
                    analysis_progress = gr.HTML(visible=False, elem_id="icu-analysis-progress")
                    with gr.Row():
                        submit = gr.Button("Esegui analisi", variant="primary")
                        reset = gr.Button("Ripristina parametri standard")
                defaults = [
                    json.dumps(DEFAULTS[k]) if isinstance(DEFAULTS[k], list) else DEFAULTS[k]
                    for k in fields
                ]
                reset.click(
                    lambda: (
                        default_folder,
                        "analisi_standard",
                        *defaults,
                        [[UNITS[k], *v] for k, v in DEFAULTS["BOUNDS"].items()],
                    ),
                    outputs=[folder_input, name, *fields.values(), bounds],
                    api_visibility="private",
                )
            with gr.Tab("Risultati", id="risultati"):
                selector = gr.Dropdown(choices=choices(), label="Analisi salvata", interactive=True)
                cards = gr.HTML(
                    "<p>Caricamento risultati. Al primo accesso si calcola lo studio standard.</p>"
                )
                with gr.Tabs():
                    with gr.Tab("Figure"):
                        group = gr.Radio(
                            choices=list(FIGURE_GROUPS),
                            value="Tutte",
                            label="Gruppo di figure",
                            interactive=False,
                        )
                        gallery = gr.Gallery(
                            label="Figure dell’analisi · seleziona per ingrandire",
                            elem_id="icu-figures",
                            columns=3,
                            rows=2,
                            height=510,
                            object_fit="contain",
                            format="png",
                            interactive=False,
                        )
                    with gr.Tab("Metriche"):
                        early_table = gr.Dataframe(label="Previsione precoce", interactive=False)
                        day_table = gr.Dataframe(
                            label="Confronto a 24 ore con SOFA", interactive=False
                        )
                        ci = gr.Dataframe(label="Intervalli bootstrap al 95%", interactive=False)
                    with gr.Tab("Completezza SOFA"):
                        gr.Markdown(
                            "Nel totale SOFA ogni dominio mancante contribuisce zero. "
                            "La tabella indica quanti domini sono osservati per paziente."
                        )
                        domains = gr.Dataframe(label="Domini osservati a 24 ore", interactive=False)
                    with gr.Tab("Protocollo applicato"):
                        gr.Markdown(
                            "I pazienti dei fold esterni sono esclusi dalla scelta degli "
                            "iperparametri. A 24 ore il SOFA grezzo serve per il ranking; "
                            "Brier ed ECE usano la calibrazione stimata nel training. "
                            "Il bootstrap ricampiona i pazienti entro ciascuna classe. "
                            "TreeSHAP spiega il margine del modello XGBoost finale."
                        )
                        applied = gr.JSON(label="Parametri di questa esecuzione")
                download = gr.DownloadButton("Scarica figure e tabelle (.zip)")
            with gr.Tab("Caso dimostrativo", id="caso"):
                case_info = gr.Markdown("Caricamento del modello dell’analisi selezionata…")
                gr.Markdown(
                    "Usa misure fittizie. Il modello non è validato per decisioni cliniche."
                )
                with gr.Row():
                    age = gr.Number(label="Età (anni)", value=65, minimum=18, maximum=110)
                    sex = gr.Radio(["F", "M"], label="Sesso registrato", value="F")
                table = gr.Dataframe(
                    value=example_table(),
                    headers=INPUT_COLUMNS,
                    type="pandas",
                    datatype=["number"] * 6,
                    interactive=True,
                    label="Misure orarie",
                )
                predict = gr.Button("Calcola stima dimostrativa", variant="primary")
                result = gr.Textbox(label="Stima", interactive=False)
                quality = gr.Textbox(label="Qualità dei dati", interactive=False)
        outputs = [
            state,
            selector,
            cards,
            gallery,
            early_table,
            day_table,
            ci,
            domains,
            applied,
            download,
            table,
            case_info,
            result,
            quality,
            group,
        ]
        # L’API restituisce la lista delle figure. La GUI aggiorna anche la modalità di anteprima.
        gr.on([], filter_figures, inputs=[state, group], outputs=gallery, api_name="figure")
        group.input(
            show_group,
            inputs=[selector, group],
            outputs=gallery,
            api_visibility="private",
            trigger_mode="always_last",
            show_progress="minimal",
        )
        status_outputs = [analysis_progress, progress_timer, submit]
        progress_timer.tick(
            read_progress,
            inputs=session,
            outputs=status_outputs,
            queue=False,
            show_progress="hidden",
            api_visibility="private",
        )
        app.load(initial_run, inputs=session, outputs=outputs, api_name="carica")
        selector.input(select_run, inputs=selector, outputs=outputs, api_name="seleziona")
        started = submit.click(
            begin_run,
            inputs=session,
            outputs=status_outputs,
            queue=False,
            show_progress="hidden",
            api_visibility="private",
        )
        # Dopo il clic porta in vista l’intero gruppo una volta, senza spostarlo a ogni tick.
        started.success(
            fn=None,
            js="""() => {
                const actions = document.getElementById("icu-run-actions");
                requestAnimationFrame(() => actions?.scrollIntoView({block: "nearest"}));
            }""",
        )
        started.success(
            calculate,
            inputs=[folder_input, name, session, *fields.values(), bounds],
            outputs=[*outputs, tabs],
            api_name="analizza",
            show_progress="hidden",
            concurrency_limit=1,
        )
        predict.click(
            respond, inputs=[age, sex, table, state], outputs=[result, quality], api_name="respond"
        )
    return app


# Applica lo stesso tema e la stessa coda alle interfacce Docker e Colab.
def launch_studio(app, **options):
    return app.queue().launch(
        css=STYLE,
        theme=gr.themes.Soft(primary_hue="teal", neutral_hue="slate"),
        footer_links=[],
        **options,
    )


# Avvia la GUI Docker sulla porta configurata.
def main():
    launch_studio(
        build_app(),
        server_name=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"),
        server_port=int(os.environ.get("GRADIO_SERVER_PORT", "7860")),
        share=False,
    )


if __name__ == "__main__":
    main()
