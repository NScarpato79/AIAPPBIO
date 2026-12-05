"""Verifiche di isolamento dei protocolli e di pubblicazione dei risultati Gradio."""

from pathlib import Path

import pytest

from icu_course import studio
from icu_course.settings import DEFAULTS, protocol, using_protocol, validate_settings
from icu_course.ui import GROUPS, example_table
from icu_course.ui_progress import SessionProgress


# Controlla la copertura della GUI e il ripristino dei parametri dopo un errore.
def test_settings_are_complete_and_isolated():
    assert {k for group in GROUPS.values() for k in group} | {"BOUNDS"} == set(DEFAULTS)
    with pytest.raises(RuntimeError), using_protocol({"EARLY_HOURS": 4, "FORWARD_FILL_HOURS": 0}):
        assert protocol()["EARLY_HOURS"] == len(example_table(4))
        raise RuntimeError("interruzione simulata")
    assert protocol()["EARLY_HOURS"] == 6


# Respinge griglie, finestre e limiti incoerenti prima di iniziare un training.
@pytest.mark.parametrize(
    "value",
    [
        {"EARLY_HOURS": 24},
        {"XGB_DEPTHS": []},
        {"RF_DEPTHS": [True]},
        {"BOUNDS": {}},
        {"INNER_FOLDS": 1},
    ],
)
def test_invalid_settings(value):
    with pytest.raises(ValueError):
        validate_settings(value)


# Un training interrotto non lascia analisi selezionabili o archivi parziali.
def test_failed_analysis_is_not_published(tmp_path, monkeypatch):
    monkeypatch.setattr(studio, "ensure_demo_data", lambda path, **kwargs: path)

    # Simula un errore dopo la creazione della prima tabella.
    def interrupted(path: Path, **kwargs):
        path.mkdir()
        (path / "partial.csv").write_text("parziale")
        raise ValueError("errore simulato")

    monkeypatch.setattr(studio, "analyze", interrupted)
    with pytest.raises(ValueError, match="simulato"):
        studio.run_analysis(tmp_path, "Prova", {})
    assert studio.runs(tmp_path) == []
    assert list((tmp_path / "analisi").iterdir()) == []


# Impedisce di selezionare directory estranee all’elenco delle analisi concluse.
def test_run_selection_requires_completed_output(tmp_path):
    with pytest.raises(ValueError):
        studio.run_path(tmp_path, "../altro")


# Esegue una configurazione diversa dallo standard e controlla i callback pubblicati in Gradio.
def test_gradio_run_figures_and_prediction(tmp_path):
    import json
    from xml.etree import ElementTree
    from zipfile import ZipFile

    import gradio as gr

    from icu_course.ui import UNITS, build_app

    source = Path(__file__).resolve().parents[1] / "data/mimic-iv-demo-2.2"
    cache = tmp_path / "progetti" / "Laboratorio" / "cache"
    cache.mkdir(parents=True)
    (cache / source.name).symlink_to(source, target_is_directory=True)
    app = build_app(workspace=tmp_path)
    tabs = next(block for block in app.blocks.values() if isinstance(block, gr.Tabs))
    assert [tab.label for tab in tabs.children] == ["Settings", "Risultati", "Caso dimostrativo"]
    assert tabs.selected == "configura"
    callbacks = {event.api_name: event.fn for event in app.fns.values()}
    values = {
        **DEFAULTS,
        "EARLY_HOURS": 4,
        "FORWARD_FILL_HOURS": 0,
        "SHAP_CASES": 3,
        "BOOTSTRAP_REPEATS": 5,
        "FIGURE_DPI": 72,
        "RF_TREES": 8,
        "XGB_TREES": 8,
    }
    inputs = [
        json.dumps(values[k]) if isinstance(values[k], list) else values[k]
        for group in GROUPS.values()
        for k in group
    ]
    bounds = [[UNITS[k], *v] for k, v in values["BOUNDS"].items()]

    class Recorder(gr.Progress):
        # Registra le notifiche sfruttando lo stesso tracker inizialmente vuoto usato da Gradio.
        def __call__(self, value, desc=None):
            updates.append((value, desc))

    updates = []
    session = SessionProgress()
    assert next(f for f in app.fns.values() if f.api_name == "analizza").tracks_progress
    outputs = callbacks["analizza"](
        "Laboratorio", "Protocollo di prova", session, Recorder(), *inputs, bounds
    )
    fractions = [value for value, _ in updates]
    assert fractions[0] == 0 and fractions[-1] == 1 and fractions == sorted(fractions)
    assert any("fold 1/" in desc for _, desc in updates)
    assert any("Bootstrap a 24 ore" in desc for _, desc in updates)
    assert any("tabella 8/8" in desc for _, desc in updates)
    assert session.current().percent == 100 and session.current().finished
    key, _, _, gallery = outputs[:4]
    assert outputs[-1].selected == "risultati"
    assert len(gallery) == 7
    assert outputs[8]["PROJECT_FOLDER"] == "Laboratorio"
    assert outputs[8]["RUN_NAME"] == "Protocollo di prova"
    for group, expected in studio.FIGURE_GROUPS.items():
        images = callbacks["figure"](key, group)
        assert [caption for _, caption in images] == [caption for _, caption in expected]
        assert all(Path(path).suffix == ".svg" for path, _ in images)
    assert outputs[8]["EARLY_HOURS"] == len(outputs[10]) == 4
    with ZipFile(outputs[9]) as archive:
        assert "figures/curve_4h.png" in archive.namelist()
        assert "figures/curve_6h.png" not in archive.namelist()
        vectors = [name for name in archive.namelist() if name.endswith(".svg")]
        assert len(vectors) == 7
        for name in vectors:
            svg = ElementTree.fromstring(archive.read(name))
            assert svg.find(".//{*}path") is not None and svg.find(".//{*}text") is not None
            assert svg.find(".//{*}image") is None
        assert json.loads(archive.read("summary.json"))["settings"]["FORWARD_FILL_HOURS"] == 0
    assert callbacks["carica"](session)[0] == callbacks["seleziona"](key)[0] == key
    case = example_table(4)
    assert "0.4.0" in callbacks["respond"](65, "F", case, key)[0]
    assert callbacks["respond"](65, "F", case.assign(sbp=3000), key)[0] == "Input non valido"
    # Un’esecuzione precedente può avere soltanto PNG, anche dopo aver aggiornato la GUI.
    directory = studio.run_path(tmp_path / "progetti/Laboratorio", key.split("/", 1)[1])
    for svg in (directory / "results/figures").glob("*.svg"):
        svg.unlink()
    pictures = callbacks["figure"](key, "Prestazioni")
    assert len(pictures) == 2 and all(image.width > 0 for image, _ in pictures)


# Verifica posizione e visibilità della barra e l’attivazione del timer al clic in Settings.
def test_progress_appears_above_submit_on_click(tmp_path):
    import gradio as gr

    from icu_course.ui import build_app

    app = build_app(workspace=tmp_path)
    settings = next(b for b in app.blocks.values() if isinstance(b, gr.Tab) and b.id == "configura")
    actions = next(b for b in settings.children if b.elem_id == "icu-run-actions")
    bar, button_row = actions.children
    assert bar.elem_id == "icu-analysis-progress"
    submit = button_row.children[0]
    assert submit.value == "Esegui analisi" and bar.visible is False
    timer = next(b for b in app.blocks.values() if isinstance(b, gr.Timer))
    assert timer.active is False

    click = next(f for f in app.fns.values() if f.api_name == "begin_run")
    tick = next(f for f in app.fns.values() if f.api_name == "read_progress")
    assert click.targets == [(submit._id, "click")] and tick.targets == [(timer._id, "tick")]
    assert click.outputs == tick.outputs == [bar, timer, submit]
    session = SessionProgress()
    display, clock, button = click.fn(session)
    assert display["visible"] is True and "<progress" in display["value"]
    assert clock.active and button.interactive is False
    with session.track("manual", lambda value, desc: None) as report:
        report(0.42, desc="Validazione")
        html, _, _ = tick.fn(session)
        assert 'value="42"' in html and "Validazione" in html
        report(1, desc="Analisi completata")
    html, clock, button = tick.fn(session)
    assert 'value="100"' in html and not clock.active and button.interactive


# Controlla la lettura in coda, l’isolamento tra sessioni e il recupero dopo un errore.
def test_session_progress_reports_waiting_work_and_errors():
    session = SessionProgress()
    guest = SessionProgress()

    # Il test osserva lo stato letto dal browser e non usa il trasporto degli eventi nativi.
    def native(value, desc):
        pass

    with session.track("initial", native) as initial:
        initial(0.25, desc="Validazione")
        session.enqueue()
        assert 'value="25"' in session.current().html()
        assert "Analisi in coda. Preparazione iniziale · Validazione" in session.current().html()
        initial(1, desc="Analisi iniziale pronta")
    with pytest.raises(ValueError), session.track("manual", native) as update:
        update(0.42, desc="Controllo <SOFA>")
        assert 'value="42"' in session.current().html()
        assert "&lt;SOFA&gt;" in session.current().html()
        raise ValueError("Configurazione errata")
    assert session.current().finished and session.current().percent == 42
    assert "Analisi interrotta" in session.current().label
    session.enqueue()
    assert session.current().percent is None and not session.current().finished
    assert guest.manual is None and guest.initial.percent is None
