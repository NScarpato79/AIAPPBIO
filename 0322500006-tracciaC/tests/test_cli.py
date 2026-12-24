# Verifica i comandi e i file prodotti usando dati sintetici.

from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from icu24 import __main__ as cli
from icu24.charts import COLORS


@pytest.fixture
def study(monkeypatch):
    # Esempio minimo per esercitare grafici, opzioni e archivio reale.
    y = pd.Series([0, 1, 0, 1])
    table = pd.DataFrame({"n": [4]})
    data = SimpleNamespace(
        scores=table, variants=table, masking=table, missing=table, deltas=table,
        sensitivity=table, groups=table, flow=table, y=y,
        domains=pd.DataFrame({"Rene": [1, 2, 0, 3]}),
        coverage={2: pd.DataFrame(np.ones((4, 24)))},
        oof=pd.DataFrame({name: [0.2, 0.3, 0.1, 0.7] for name in COLORS}),
        shap=pd.DataFrame({"age": [0.1, 0.2, -0.3, 0.0], "base": -1.0}),
    )
    monkeypatch.setattr(cli, "run", lambda cache: data)
    return data


@pytest.mark.parametrize("args", [["--case", "0"], ["--case", "-1"], ["--case", "4"]])
def test_invalid_case(study, tmp_path, args):
    folder = tmp_path / "fig"
    if args[-1] != "0":
        args += ["--figures", str(folder)]
    with pytest.raises(SystemExit) as exc:
        cli.main(args)
    assert exc.value.code == 2 and not folder.exists()


def test_no_local_figure_by_default(study, tmp_path):
    cli.main(["--figures", str(tmp_path)])
    assert {p.name for p in tmp_path.iterdir()} == {"prestazioni.png", "copertura.png"}


def test_full_analysis(study, monkeypatch, tmp_path, capsys):
    def paired(root):
        assert root == tmp_path
        return (4, 2), study.scores, study.deltas

    monkeypatch.setattr(cli, "paired_windows", paired)
    out = tmp_path / "risultati.zip"
    cli.main(["--full", "--cache", str(tmp_path), "--export", str(out),
              "--figures", str(tmp_path), "--case", "0"])
    assert "48 ore su 4 persone" in capsys.readouterr().out
    assert (tmp_path / "shap_caso_0.png").stat().st_size > 0
    with ZipFile(out) as z:
        assert len(z.namelist()) == 10
        assert [p for p in z.namelist() if p.endswith(".png")] == ["prestazioni.png"]
        assert "shap_globale.csv" in z.namelist()
