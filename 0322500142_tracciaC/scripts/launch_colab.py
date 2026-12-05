"""Avvia Gradio dal clone corrente e mostra i collegamenti in Google Colab."""

import json
import os
import secrets
import signal
import socket
import subprocess
import sys
import tempfile
import time
from html import escape
from pathlib import Path
from urllib.parse import urlsplit

import httpx
from google.colab import output
from IPython.display import HTML, IFrame, display


# Visualizza soltanto collegamenti HTTPS, anche quando il browser blocca l’iframe.
def show_link(label, url):
    address = urlsplit(url) if isinstance(url, str) else None
    if address and address.scheme == "https" and address.hostname:
        print(f"{label}: {url}", flush=True)
        display(HTML(
            f'<a href="{escape(url, quote=True)}" target="_blank" rel="noopener noreferrer">'
            f'{escape(label)}</a>'
        ))


# Accede al server appena avviato e controlla che il timer aggiorni proprio la barra visibile.
def check_progress(local_url, password=None):
    with httpx.Client(base_url=local_url, timeout=8, trust_env=False) as client:
        if password is not None:
            if client.get("/config").status_code != 401:
                raise RuntimeError("Il servizio pubblico deve richiedere il login.")
            login = client.post("/login", data={"username": "gradio", "password": password})
            login.raise_for_status()
        response = client.get("/config")
        response.raise_for_status()
        config = response.json()
    bars = {
        c["id"] for c in config["components"]
        if c["type"] == "html" and c["props"].get("elem_id") == "icu-analysis-progress"
    }
    timers = {c["id"] for c in config["components"] if c["type"] == "timer"}
    if not any(
        bars.intersection(event["outputs"])
        and any(target in timers and action == "tick" for target, action in event["targets"])
        for event in config["dependencies"]
    ):
        raise RuntimeError("La configurazione di Gradio non collega il timer alla barra.")


# Attende il file atomico di stato e riporta il log del server in caso di errore o timeout.
def wait_for_status(process, status_file, log):
    for second in range(150):
        if process.poll() is not None:
            raise RuntimeError("Gradio si è fermato durante l’avvio.\n" + log.read_text()[-4000:])
        if status_file.is_file():
            return json.loads(status_file.read_text())
        if second in (15, 45, 90):
            print(f"Avvio ancora in corso ({second} s)…", flush=True)
        time.sleep(1)
    raise TimeoutError("Tempo di avvio scaduto.\n" + log.read_text()[-3000:])


# Chiude esclusivamente il processo creato dal notebook, anche se non risponde al primo segnale.
def stop_process(process):
    if process is not None and process.poll() is None:
        # Gradio gestisce SIGINT chiudendo sia il server sia il processo del tunnel HTTPS.
        process.send_signal(signal.SIGINT)
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


# Richiede a Colab l’indirizzo HTTPS temporaneo che il browser può usare per la porta privata.
def preview_proxy(port, path):
    try:
        url = output.eval_js(
            f"google.colab.kernel.proxyPort({port}, {{cache: false}})", timeout_sec=15
        )
        address = urlsplit(url) if isinstance(url, str) else None
        if address and address.scheme == "https" and address.hostname:
            return address._replace(path=address.path.rstrip("/") + path + "/").geturl()
    except Exception:
        # La visualizzazione può ancora chiedere il proxy direttamente dal frontend di Colab.
        pass
    return None


# Incorpora la GUI della porta privata senza inserire credenziali o un link locale nell’output.
def show_preview(port, path, url):
    print("Anteprima Gradio nella cella", flush=True)
    if url:
        display(IFrame(src=url, width="100%", height=920))
    else:
        output.serve_kernel_port_as_iframe(
            port, path="." + path + "/", height=920, cache_in_notebook=False
        )


# Avvia il codice del clone corrente e mantiene la cache sul Drive montato.
def start_gradio(workspace, previous_process=None):
    project = Path(__file__).resolve().parents[1]
    revision = subprocess.check_output(
        ["git", "-C", str(project), "rev-parse", "HEAD"], text=True
    ).strip()
    print("Revisione del progetto (main):", revision, flush=True)
    # Si scelgono le due porte mentre entrambi i socket sono ancora riservati.
    with socket.socket() as private_socket, socket.socket() as public_socket:
        private_socket.bind(("127.0.0.1", 0))
        public_socket.bind(("127.0.0.1", 0))
        preview_port = private_socket.getsockname()[1]
        public_port = public_socket.getsockname()[1]
    # La sola porta locale non concede accesso: il percorso cambia a ogni sessione.
    preview_path = "/preview-" + secrets.token_urlsafe(24)
    proxy_url = preview_proxy(preview_port, preview_path)
    # Il frontend deve caricare le API dal proxy HTTPS anche se il server ascolta su loopback.
    preview_root = urlsplit(proxy_url)._replace(query="", fragment="").geturl() if proxy_url else ""
    session_dir = Path(tempfile.mkdtemp(prefix="icu-gradio-"))
    log = session_dir / "gradio.log"
    password = secrets.token_urlsafe(15)
    env = {
        **os.environ,
        "PYTHONPATH": str(project / "src"),
        "ICU_WORKSPACE": str(workspace),
        "ICU_PROJECT_FOLDER": workspace.name,
        "ICU_COLAB_STATUS_DIR": str(session_dir),
        "ICU_COLAB_PASSWORD": password,
        "ICU_PREVIEW_PATH": preview_path,
        "ICU_PREVIEW_PORT": str(preview_port),
        "ICU_PUBLIC_PORT": str(public_port),
        "ICU_PREVIEW_ROOT": preview_root,
        "MPLBACKEND": "Agg",
        "GRADIO_ANALYTICS_ENABLED": "False",
    }
    with log.open("w") as stream:
        process = subprocess.Popen(
            [sys.executable, "-u", str(project / "scripts" / "serve_colab.py")],
            cwd=project, env=env, stdout=stream, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    try:
        preview = wait_for_status(process, session_dir / "preview.json", log)
        check_progress(preview["local_url"])
        print("\n")
        try:
            show_preview(preview_port, preview_path, proxy_url)
        except Exception as exc:
            print(f"Anteprima incorporata indisponibile ({exc}).", flush=True)
        print("\n")
        try:
            public = wait_for_status(process, session_dir / "public.json", log)
        except TimeoutError:
            public = {}
        if public.get("share_url"):
            check_progress(public["local_url"], password)
            show_link("URL remoto di Gradio", public["share_url"])
            print("\n")
            print("Utente: gradio")
            print("Password di questa sessione:", password, flush=True)
        else:
            print("URL remoto di Gradio indisponibile per questa sessione.", flush=True)
    except BaseException:
        stop_process(process)
        raise
    # Sostituisce la sessione precedente soltanto quando il nuovo server è pronto.
    stop_process(previous_process)
    return process
