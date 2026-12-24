# Verifica le soglie SOFA e l'integrità della query originale di MIT-LCP.

import hashlib
import unittest

import numpy as np
import pandas as pd
import pytest

from icu24 import organs, source
from icu24.reference import reference


class TestSofa(unittest.TestCase):
    def test_sofa(self):
        normal = dict(
            pf=450,
            pf_vent=np.nan,
            plt=150,
            bili=0.7,
            na=np.nan,
            adr=np.nan,
            dopa=np.nan,
            dobu=np.nan,
            map=80,
            gcs=15,
            creat=0.9,
            urine=900,
        )
        high = dict(normal, pf=90, pf_vent=90, plt=19, bili=12, na=0.11, gcs=5, urine=199)
        edge = dict(normal, pf=200, pf_vent=200, plt=50, bili=2, na=0.1, gcs=12, creat=2)
        comps = organs.sofa_components(pd.DataFrame([normal, high, edge, {}]))
        self.assertEqual(comps.iloc[0].sum(), 0)
        self.assertEqual(comps.iloc[1].sum(), 24)
        self.assertEqual(comps.iloc[2].tolist(), [2, 2, 2, 3, 2, 2])
        self.assertTrue(comps.iloc[3].isna().all())


def test_upstream_blob():
    raw = (source.SQL_DIR / "first_day_sofa.sql").read_bytes()
    blob = b"blob " + str(len(raw)).encode() + b"\0" + raw
    assert hashlib.sha1(blob).hexdigest() == "ea3305a71281ee0c72f34a3b754a417027efd537"


@pytest.mark.parametrize("ventilation,expected", [(225792, 4), (225794, 2)])
def test_reference_sql(ventilation, expected):
    t = pd.Timestamp("2020-01-01")
    ids = pd.Index([1], name="stay")
    cohort = pd.DataFrame(dict(person=[2], admission=[3], t0=[t]), index=ids)
    markers = pd.DataFrame(
        dict(plt=[50], creat=[0.8], bili=[2.0], gcs=[14], map=[70], urine=[100]), index=ids
    )
    gas = pd.DataFrame(dict(stay=[1], t=[t], pf=[90.0]))
    tables = {
        "procedureevents": pd.DataFrame(dict(stay=[1], t=[t], stop_at=[t], code=[ventilation])),
        "inputevents": pd.DataFrame(
            dict(stay=[1], t=[t], unit=["mcg/kg/min"], state=["ok"], code=[221906], x=[0.1])
        ),
    }
    assert reference(cohort, tables, markers, gas).iloc[0].tolist() == [expected, 2, 2, 3, 1, 4]
