# Esporta in un unico ZIP le tabelle aggregate e il grafico delle prestazioni.

from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib.pyplot as plt

from .charts import performance


def archive(study, destination):
    # Scrive solo gli aggregati elencati qui e restituisce il percorso dello ZIP.
    # Le figure locali create con --case restano fuori anche se la cartella
    # di destinazione dell'archivio contiene già file di singoli casi.
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "metriche": study.scores,
        "lacune": study.missing,
        "sensibilita": study.sensitivity,
        "bootstrap": study.deltas,
        "regole": study.variants,
        "mascheramento": study.masking,
        "shap_globale": study.shap.drop(columns="base")
        .abs()
        .mean()
        .sort_values(ascending=False)
        .rename("media_assoluta"),
        "domini": study.domains.count().rename("valutabili"),
        "coorte": study.flow,
    }
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as z:
        for name, table in data.items():
            z.writestr(name + ".csv", table.to_csv(float_format="%.8f"))
        fig = performance(study.y, study.oof, study.domains.fillna(0).sum(axis=1))
        buffer = BytesIO()
        fig.savefig(buffer, format="png", dpi=150)
        plt.close(fig)
        z.writestr("prestazioni.png", buffer.getvalue())
    return path
