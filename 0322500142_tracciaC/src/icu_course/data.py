"""Integrità delle tabelle del MIMIC-IV Demo pubblico v2.2."""

import hashlib
import tempfile
from pathlib import Path
from urllib.request import urlretrieve

BASE_URL = "https://physionet.org/files/mimic-iv-demo/2.2/"
DEMO_FILES = {
    "hosp/admissions.csv.gz": "910b9f160ffdf1e08ea673585393f347c773ccc87d66875c627584a903ae8493",
    "hosp/patients.csv.gz": "59dcc6cd8450ddf03ad32cc7d76e41caa4c9633541715987f590c74835cf6fae",
    "icu/icustays.csv.gz": "e05e81aa52a3022e522b6832a898101a69b84e64c17bb344d819e458d5bc21b3",
    "icu/chartevents.csv.gz": "90f096ad3db847ed1aaec073f8d86053c51fea7b616d3b046410e030f083d560",
    "icu/d_items.csv.gz": "1690467a822345226a041c1149237c418aa60098c6b699fb4cef64d73588a01f",
    "hosp/labevents.csv.gz": "d51a4cf1ea63245abe7d544b0d50a928e9ee2ec5eb9a5ce85500aed0bd6c6dfc",
    "icu/inputevents.csv.gz": "69597dca47e554e16645ca505167e9f39b07c1724e915ba54ccfb40f5fa0078a",
    "icu/outputevents.csv.gz": "3bcf68adaa11070d6c24e13d4bfaaf718606cd33b0df7f28e0de240c357a869e",
}


# Calcola l’impronta SHA-256 del file leggendolo a blocchi.
def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


# Verifica che ogni tabella del demo sia presente e corrisponda al suo hash SHA-256.
def verify_demo_data(root: str | Path) -> None:
    for name, expected in DEMO_FILES.items():
        path = Path(root) / name
        if not path.is_file():
            raise FileNotFoundError(f"File demo mancante: {path}")
        if file_sha256(path) != expected:
            raise ValueError(f"SHA-256 non valido: {name}")


# Riusa i file validi del demo e scarica una copia verificata di quelli mancanti o corrotti.
def ensure_demo_data(root: str | Path, *, on_table=None) -> Path:
    root = Path(root)
    total = len(DEMO_FILES)
    for index, (name, expected) in enumerate(DEMO_FILES.items()):
        table = f"tabella {index + 1}/{total} · {name}"
        if on_table is not None:
            on_table(index / total, f"Verifica {table}")
        path = root / name
        if path.is_file() and file_sha256(path) == expected:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
        try:
            if on_table is not None:
                on_table(index / total, f"Download {table}")
            urlretrieve(BASE_URL + name, temporary)
            if file_sha256(temporary) != expected:
                raise ValueError(f"SHA-256 non valido dopo download: {name}")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    verify_demo_data(root)
    return root
