# Verifica i file di MIMIC-IV Demo ed estrae con DuckDB la coorte e le misure cliniche.

from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path

import duckdb
import requests

from .protocol import PROTOCOL

BASE = "https://physionet.org/files/mimic-iv-demo/2.2/"
# PhysioNet, SHA256SUMS.txt di MIMIC-IV Clinical Database Demo 2.2.
FILES = {
    "hosp/labevents.csv.gz": "d51a4cf1ea63245abe7d544b0d50a928e9ee2ec5eb9a5ce85500aed0bd6c6dfc",
    "hosp/patients.csv.gz": "59dcc6cd8450ddf03ad32cc7d76e41caa4c9633541715987f590c74835cf6fae",
    "icu/chartevents.csv.gz": "90f096ad3db847ed1aaec073f8d86053c51fea7b616d3b046410e030f083d560",
    "icu/icustays.csv.gz": "e05e81aa52a3022e522b6832a898101a69b84e64c17bb344d819e458d5bc21b3",
    "icu/inputevents.csv.gz": "69597dca47e554e16645ca505167e9f39b07c1724e915ba54ccfb40f5fa0078a",
    "icu/outputevents.csv.gz": "3bcf68adaa11070d6c24e13d4bfaaf718606cd33b0df7f28e0de240c357a869e",
    "icu/procedureevents.csv.gz": "37454f286dc1eee6cef666b4fdf91452eb8bea6bfc3cf98d4ad179ebb4a741fa",
}


def download_demo(root: Path) -> Path:
    # Scarica solo le sette tabelle aperte. Non contatta database protetti.
    root = Path(root)
    for name, digest in FILES.items():
        dest = root / name
        if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() == digest:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(3):
            try:
                resp = requests.get(BASE + name, timeout=(15, 120))
                resp.raise_for_status()
                if hashlib.sha256(resp.content).hexdigest() != digest:
                    raise ValueError(f"Checksum errato per {name}")
                with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
                    tmp.write(resp.content)
                Path(tmp.name).replace(dest)
                break
            except (requests.RequestException, ValueError):
                if attempt == 2:
                    raise
    return root


SQL_DIR = Path(__file__).with_name("sql")
INDEX_SQL = (SQL_DIR / "coorte.sql").read_text(encoding="utf-8")


def extract(root, hours=PROTOCOL.primary_hours):
    # Restituisce coorte indicizzata per stay, conteggi per motivo e un dizionario
    # di cinque tabelle di eventi. Il filtro temporale vale per le misure e per
    # la registrazione. Solo il calcolo dell'esito usa la data di morte successiva.
    if hours not in (PROTOCOL.primary_hours, PROTOCOL.secondary_hours):
        raise ValueError("Finestre ammesse 24 e 48 ore")
    with duckdb.connect(config={"threads": 2}) as db:
        for name in FILES:
            p = Path(root) / name
            if not p.exists():
                raise FileNotFoundError(name)
            table = p.name.split(".")[0]
            db.read_csv(
                str(p),
                header=True,
                all_varchar=True,
                compression="gzip",
                delimiter=",",
                quotechar='"',
                escapechar='"',
            ).create_view(table)
        # La query ordina tutti i soggiorni prima di applicare i criteri di
        # inclusione. Una prima degenza breve esclude anche i ricoveri successivi.
        idx = db.execute(INDEX_SQL, {"hours": int(hours)}).df()
        cohort = idx[idx.reason.eq("Incluso")].copy().set_index("stay").sort_index()
        if not (cohort.person.is_unique and cohort.index.is_unique):
            raise ValueError("Identificativo duplicato")
        db.register(
            "eligible", cohort.reset_index()[["stay", "person", "admission", "t0", "cutoff"]]
        )
        tables = {}
        for table, fields, codes in [
            (
                "chartevents",
                "e.valuenum::DOUBLE x, e.value AS raw, e.valueuom AS unit",
                (220045, 220210, 220052, 220181, 220277, 220739, 223900, 223901, 223835),
            ),
            (
                "labevents",
                "e.valuenum::DOUBLE x, e.value AS raw, e.valueuom AS unit, e.specimen_id",
                (50813, 50821, 50816, 50885, 50912, 51265, 52033),
            ),
            (
                "inputevents",
                "e.rate::DOUBLE x, e.rateuom AS unit, e.statusdescription AS state",
                (221906, 221289, 221662, 221653),
            ),
            (
                "outputevents",
                "e.value::DOUBLE x, e.valueuom AS unit",
                (
                    226559,
                    226560,
                    226563,
                    226557,
                    226558,
                    226561,
                    226565,
                    226567,
                    226564,
                    226584,
                    226627,
                    226631,
                    227489,
                    227488,
                ),
            ),
            ("procedureevents", "e.endtime::TIMESTAMP stop_at", (225792, 225794)),
        ]:
            join = (
                "e.hadm_id = c.admission::VARCHAR"
                if table == "labevents"
                else "e.stay_id = c.stay::VARCHAR"
            )
            ts = "starttime" if table in ("procedureevents", "inputevents") else "charttime"
            q = f"""
            SELECT c.stay, e.itemid::INT code, e.{ts}::TIMESTAMP t,
                   e.storetime::TIMESTAMP AS logged, c.t0, c.cutoff, {fields}
            FROM {table} e JOIN eligible c ON {join} AND e.subject_id = c.person::VARCHAR
            WHERE e.itemid::INT IN {codes} AND e.{ts}::TIMESTAMP >= c.t0
              AND e.{ts}::TIMESTAMP < c.cutoff AND e.storetime::TIMESTAMP < c.cutoff
            """
            part = db.sql(q).df()
            assert (part.t.lt(part.cutoff) & part.logged.lt(part.cutoff) & part.t.ge(part.t0)).all()
            tables[table] = part
    return cohort, idx.reason.value_counts(), tables
