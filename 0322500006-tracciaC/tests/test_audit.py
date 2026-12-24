# Verifica le varianti del SOFA e la soppressione dei risultati nei gruppi piccoli.

import unittest

import numpy as np
import pandas as pd

from icu24 import audit
from icu24.audit import paired_deltas


class TestAudit(unittest.TestCase):
    def test_sensitivity(self):
        y = pd.Series([0, 1] * 5)
        folds = np.repeat(np.arange(1, 6), 2)
        c = pd.DataFrame(np.tile([0.0, 1.0] * 5, (6, 1)).T)
        p0 = audit.recalibrate_sofa(c, y, folds, 0)
        # Nessuna differenza se le sei componenti sono sempre presenti.
        np.testing.assert_allclose(p0, audit.recalibrate_sofa(c, y, folds, 1))
        c.iloc[0, 0] = np.nan
        p1 = audit.recalibrate_sofa(c, y, folds, 1)
        self.assertNotAlmostEqual(p0[0], p1[0])
        # Cambiare gli esiti del primo test non deve alterare le sue stime.
        changed = y.copy()
        changed.iloc[:2] = [1, 0]
        np.testing.assert_allclose(p1[:2], audit.recalibrate_sofa(c, changed, folds, 1)[:2])
        oof = pd.DataFrame({"SOFA + logit": p0, "Random Forest": p0, "XGBoost": p0})
        sensitivity = audit.sofa_sensitivity(c, y, oof, folds)
        self.assertAlmostEqual(sensitivity.loc[0, "Δ XGBoost"], 0.0)
        with self.assertRaises(ValueError):
            audit.recalibrate_sofa(c, y, folds, 2)
        with self.assertRaises(ValueError):
            audit.recalibrate_sofa(c, y, np.ones(len(y)), 1)
        with self.assertRaises(ValueError):
            audit.recalibrate_sofa(c.iloc[::-1], y, folds, 1)
        c.iloc[0, 1] = 5
        with self.assertRaises(ValueError):
            audit.recalibrate_sofa(c, y, folds, 1)

    def test_complementary_suppression(self):
        # Due gruppi inventati, ciascuno con 5 eventi e 5 non-eventi.
        ids = pd.Index(range(710, 730), name="stay")
        c = pd.DataFrame(
            {"sex": ["F"] * 10 + ["M"] * 10, "target": [0, 1] * 10, "age": [42] * 10 + [70] * 10},
            index=ids,
        )
        p = pd.DataFrame(0.5, index=ids, columns=["SOFA + logit", "Random Forest", "XGBoost"])
        ok = audit.subgroup_audit(c, p)
        self.assertEqual(len(ok), 4)
        self.assertTrue(ok["n"].eq(10).all())
        self.assertTrue(ok["XGBoost"].eq(0.25).all())
        # Le categorie di sesso sono ancora valide. Una sola classe di età
        # sotto soglia nasconde anche la classe complementare e la numerosità.
        for pos in (0, 1):
            partial = c.copy()
            partial.iloc[pos, partial.columns.get_loc("age")] = 70
            result = audit.subgroup_audit(partial, p)
            hidden = result[result.Asse.eq("Età")]
            self.assertEqual(len(hidden), 1)
            self.assertEqual(hidden.iloc[0].Gruppo, "Soppresso")
            self.assertTrue(hidden.drop(columns=["Asse", "Gruppo"]).eq("ND").all().all())
            self.assertEqual(result.Asse.eq("Sesso").sum(), 2)
            self.assertNotIn("eventi", result)
            self.assertNotIn("stay", result)
            self.assertFalse(result.index.isin(ids).any())
        unknown = c.copy()
        unknown.iloc[0, 0] = "etichetta_riservata"
        self.assertNotIn("etichetta_riservata", audit.subgroup_audit(unknown, p).to_string())


def test_identical_models():
    oof = pd.DataFrame(0.5, index=range(4), columns=["SOFA + logit", "Random Forest", "XGBoost"])
    assert (paired_deltas(pd.Series([0, 1, 0, 1]), oof, n=10) == 0).all().all()
