"""Serve l’anteprima Colab e il collegamento pubblico su due porte distinte."""

import json
import os
import time
from pathlib import Path
from threading import Thread
from urllib.parse import urlsplit

import gradio as gr
import uvicorn
from fastapi import FastAPI
from starlette.datastructures import MutableHeaders

from icu_course.ui import STYLE, build_app, launch_studio


# Pubblica uno stato completo prima che il notebook lo legga.
def write_status(path, **values):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(values), encoding="utf-8")
    pending.replace(path)


# Monta la GUI solo sul percorso casuale della cella, senza tunnel pubblico né cookie di login.
def preview_server(port, path, root_url):
    host = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    gr.mount_gradio_app(
        host,
        build_app().queue(),
        path=path,
        server_name="127.0.0.1",
        server_port=port,
        ssr_mode=False,
        css=STYLE,
        theme=gr.themes.Soft(primary_hue="teal", neutral_hue="slate"),
        footer_links=[],
    )
    proxy = urlsplit(root_url)

    # Ricostruisce l’origine usata dal browser anche se il proxy inoltra Host come localhost.
    async def serve(scope, receive, send):
        if proxy.netloc and scope["type"] in {"http", "websocket"}:
            headers = MutableHeaders(scope=scope)
            headers["x-forwarded-host"] = proxy.netloc
            headers["x-forwarded-proto"] = proxy.scheme
        await host(scope, receive, send)

    prefix = proxy.path.rstrip("/").removesuffix(path)
    config = uvicorn.Config(serve, host="127.0.0.1", port=port, root_path=prefix, access_log=False)
    return uvicorn.Server(config)


# Le due GUI condividono la cache, i risultati e il lock di calcolo nello stesso processo.
def main():
    status_dir = Path(os.environ["ICU_COLAB_STATUS_DIR"])
    password = os.environ.pop("ICU_COLAB_PASSWORD")
    port = int(os.environ["ICU_PREVIEW_PORT"])
    path = os.environ.pop("ICU_PREVIEW_PATH")
    server = preview_server(port, path, os.environ.pop("ICU_PREVIEW_ROOT"))
    worker = Thread(target=server.run, daemon=True)
    worker.start()
    public = None
    try:
        # Uvicorn segnala l’avvio dopo il caricamento della GUI e l’apertura della porta.
        while not server.started:
            if not worker.is_alive():
                raise RuntimeError("Il server dell’anteprima non si è avviato.")
            time.sleep(0.1)
        write_status(status_dir / "preview.json", local_url=f"http://127.0.0.1:{port}{path}/")
        try:
            public = build_app()
            _, public_local_url, share_url = launch_studio(
                public,
                server_name="127.0.0.1",
                server_port=int(os.environ["ICU_PUBLIC_PORT"]),
                share=True,
                inline=False,
                ssr_mode=False,
                prevent_thread_lock=True,
                auth=("gradio", password),
                auth_message="Inserire il nome utente gradio e la password riportata in Colab.",
            )
        except Exception as exc:
            # L’anteprima rimane utilizzabile anche in caso di indisponibilità del tunnel.
            write_status(status_dir / "public.json", share_url=None, error=type(exc).__name__)
        else:
            write_status(
                status_dir / "public.json", local_url=public_local_url, share_url=share_url
            )
        worker.join()
    except KeyboardInterrupt:
        pass
    finally:
        server.should_exit = True
        if public is not None:
            public.close()
        worker.join(timeout=5)


if __name__ == "__main__":
    main()
