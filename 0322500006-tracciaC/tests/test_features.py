# Verifica la propagazione dei valori e i predittori a 24 e 48 ore.

import unittest

import numpy as np
import pandas as pd
import pytest

from icu24 import signals
from icu24.features import EXAMS, FEATURES, build_features
from icu24.signals import hourly
from icu24.simulator import scenario


class TestFeatures(unittest.TestCase):
    def test_fill_boundaries(self):
        t = pd.Timestamp("2024-01-01")
        chart = pd.DataFrame(
            {
                "stay": [1, 1, 2],
                "code": [220045] * 3,
                "x": [80.0, 100.0, 60.0],
                "t0": [t] * 3,
                "t": [t, t + pd.Timedelta(hours=7), t + pd.Timedelta(hours=23)],
                "logged": [t, t + pd.Timedelta(hours=7), t + pd.Timedelta(hours=23)],
            }
        )
        v, m = signals.vitals(chart, [1, 2, 3], limit=2)
        self.assertEqual(v.loc[1, "FC_media"], 90.0)
        self.assertEqual(v.loc[2, "FC_media"], 60.0)
        self.assertTrue(np.isnan(v.loc[3, "FC_media"]))
        self.assertAlmostEqual(m.loc["FC", "dopo"], 1 - 7 / 72)
        with self.assertRaises(ValueError):
            signals.vitals(chart, [1, 2], -1)


def test_available_hour():
    t = pd.Timestamp("2020-03-01")
    chart = pd.DataFrame(
        dict(stay=[1], code=[220045], x=[78], t0=[t], t=[t], logged=[t + pd.Timedelta(hours=3)])
    )
    g, f, _ = hourly(chart, [1], 2)
    assert g.FC.dropna().index.tolist() == [(1, 3)]
    assert f.FC.dropna().index.tolist() == [(1, 3), (1, 4), (1, 5)]


@pytest.mark.parametrize(
    "kwargs", [dict(gcs=14.1), dict(hidden=["nome"]), dict(age=-1), dict(creat=np.nan)]
)
def test_reject_input(kwargs):
    with pytest.raises(ValueError):
        scenario([None] * 5, **kwargs)


def test_common_features():
    # Stesse misure e medesima degenza danno gli stessi valori a 24 e 48 ore.
    t = pd.Timestamp("2022-01-01")
    chart = pd.DataFrame(dict(stay=[1, 2], code=220045, x=[80, 90], t0=t, t=t, logged=t))
    cohort = pd.DataFrame({"age": [55, 75], "target": [1, 0], "person": [8, 9]}, index=[1, 2])
    markers = pd.DataFrame(1.0, index=[1, 2], columns=EXAMS + ["SOFA"])
    markers.loc[2, "creat"] = 2.5
    main, _ = build_features(cohort, chart, markers, 24)
    paired, _ = build_features(cohort.loc[[2]], chart, markers, 48)
    assert list(main) == FEATURES and len(FEATURES) == 14
    assert not set(FEATURES).intersection({"target", "person", "SOFA", "stay"})
    assert paired.loc[2, "creat"] == 2.5
    pd.testing.assert_frame_equal(main.loc[[2]], paired)
