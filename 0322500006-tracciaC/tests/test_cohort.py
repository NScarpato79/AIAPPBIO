# Controlla i file scaricati e i limiti temporali di inclusione dei dati.

import hashlib
import unittest

import duckdb
import pandas as pd
import pytest

from icu24 import source


class TestCohort(unittest.TestCase):
    def test_calendar_boundaries(self):
        # Previsione il 2 gennaio. Il primo febbraio è il giorno +30.
        with duckdb.connect() as db:
            db.execute("""
            CREATE TABLE icustays AS SELECT i AS subject_id, i AS hadm_id, i AS stay_id,
              TIMESTAMP '2021-01-01 06:00' intime, TIMESTAMP '2021-01-03 06:00' outtime
              FROM range(1,5) q(i)
            """)
            db.execute("""
            CREATE TABLE patients AS SELECT i subject_id, 51 anchor_age, 2021 anchor_year, 'F' gender,
              CASE i WHEN 1 THEN '2021-01-02' WHEN 2 THEN '2021-02-01'
                     WHEN 3 THEN '2021-02-02' END dod FROM range(1,5) q(i)
            """)
            # Una seconda ammissione non deve ricomparire nel test.
            db.execute("INSERT INTO icustays VALUES (4,14,24,'2021-04-04','2021-04-08')")
            z = db.execute(source.INDEX_SQL, {"hours": 24}).df()
        self.assertEqual(list(z.reason).count("Incluso"), 3)
        self.assertEqual(z.target.tolist(), [0, 1, 0, 0, 0])
        self.assertEqual(z.reason.iloc[-1], "Ricovero successivo")


def test_invalid_download(monkeypatch, tmp_path):
    class Response:
        content = b"errore"

        def raise_for_status(self):
            pass

    monkeypatch.setattr(source.requests, "get", lambda *a, **k: Response())
    with pytest.raises(ValueError, match="Checksum"):
        source.download_demo(tmp_path)
    assert not list(tmp_path.rglob("*.gz"))


def test_cached_hash(monkeypatch, tmp_path):
    (tmp_path / "file").write_bytes(b"esempio")
    monkeypatch.setattr(source, "FILES", {"file": hashlib.sha256(b"esempio").hexdigest()})
    monkeypatch.setattr(source.requests, "get", lambda *a, **k: pytest.fail("richiesta inattesa"))
    assert source.download_demo(tmp_path) == tmp_path


def test_extract_cutoff(tmp_path):
    # La query deve escludere misure registrate esattamente al limite o dopo di esso.
    t = pd.Timestamp("2021-01-02")
    for filename in source.FILES:
        dest = tmp_path / filename
        dest.parent.mkdir(exist_ok=True)
        if "patients" in filename:
            rows = dict(
                subject_id=[1], anchor_age=[50], anchor_year=[2021], gender=["F"], dod=[None]
            )
        elif "icustays" in filename:
            rows = dict(
                subject_id=[1],
                hadm_id=[2],
                stay_id=[3],
                intime=[t],
                outtime=[t + pd.Timedelta(days=2)],
            )
        else:
            codes = dict(
                labevents=50912,
                chartevents=220045,
                inputevents=221906,
                outputevents=226559,
                procedureevents=225792,
            )
            rows = dict(
                subject_id=1,
                hadm_id=2,
                stay_id=3,
                itemid=codes[dest.name.split(".")[0]],
                charttime=t,
                starttime=t,
                endtime=t,
                value=2,
                valuenum=2,
                valueuom="u",
                specimen_id=1,
                rate=1,
                rateuom="u",
                statusdescription="ok",
                storetime=[t + pd.Timedelta(hours=h) for h in [23, 24, 25]],
            )
        pd.DataFrame(rows).to_csv(dest, index=False)
    _, _, tables = source.extract(tmp_path)
    assert all(len(table) == 1 for table in tables.values())


def test_secondary_cutoff(tmp_path):
    with pytest.raises(ValueError, match="Finestre"):
        source.extract(tmp_path, hours=36)
    with duckdb.connect() as db:
        db.execute("""
            CREATE TABLE icustays AS SELECT 1 subject_id, 2 hadm_id, 3 stay_id,
              TIMESTAMP '2021-01-01' intime, TIMESTAMP '2021-01-03' outtime
        """)
        db.execute("""
            CREATE TABLE patients AS SELECT 1 subject_id, 50 anchor_age, 2021 anchor_year,
              'F' gender, NULL::DATE dod
        """)
        early = db.execute(source.INDEX_SQL, {"hours": 24}).df()
        late = db.execute(source.INDEX_SQL, {"hours": 48}).df()
    assert early.reason.iloc[0] == "Incluso"
    assert late.reason.iloc[0] == "Uscita entro 48 h"
    assert late.cutoff.iloc[0] == pd.Timestamp("2021-01-03")
