# Grafici delle prestazioni, della copertura oraria e dei contributi SHAP.

import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve

INK = "#17364A"
COLORS = {
    "Logistica L1": "#366A9D",
    "SOFA + logit": "#6655A4",
    "Random Forest": "#087A73",
    "XGBoost": "#C25820",
}


def performance(y, oof, raw):
    # Le curve usano previsioni fuori campione. Per SOFA, raw ordina i casi
    # nelle curve ROC e PR, mentre la calibrazione usa le probabilità in oof.
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3), layout="constrained")
    for ax, title, xlabel, ylabel in zip(
        axes,
        ["Discriminazione", "Ricerca degli eventi", "Calibrazione"],
        ["Falsi positivi / negativi reali", "Richiamo", "Probabilità media"],
        ["Sensibilità", "Precisione", "Frequenza osservata"],
    ):
        ax.set(xlim=(-0.02, 1.02), ylim=(-0.02, 1.02), xlabel=xlabel, ylabel=ylabel)
        ax.set_title(title, loc="left", fontweight="bold", color=INK)
        ax.grid(alpha=0.14)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].plot([0, 1], [0, 1], "--", color="0.7")
    axes[1].axhline(y.mean(), ls="--", color="0.6")
    axes[2].plot([0, 1], [0, 1], "--", color="0.7")
    for name, color in COLORS.items():
        p = oof[name]
        rank = raw if name == "SOFA + logit" else p
        fpr, tpr, _ = roc_curve(y, rank)
        prec, rec, _ = precision_recall_curve(y, rank)
        observed, estimated = calibration_curve(y, p, n_bins=3, strategy="quantile")
        axes[0].plot(
            fpr, tpr, color=color, label=("SOFA grezzo" if name == "SOFA + logit" else name), lw=2
        )
        axes[1].plot(rec, prec, color=color, lw=2)
        axes[2].plot(estimated, observed, "o-", color=color, lw=2, ms=6)
    axes[0].legend(frameon=False, fontsize=9, loc="lower right")
    return fig


def explain(contrib, case=0):
    # Esempio locale e importanza media assoluta. Scala log-odds.
    phi = contrib.drop(columns="base")
    if not 0 <= case < len(phi):
        raise IndexError("Caso non disponibile")
    local = phi.iloc[case]
    avg = phi.abs().mean().sort_values().tail(8)
    local_order = local.abs().sort_values().tail(8).index
    local8 = local[local_order]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    axes[0].barh(avg.index, avg, color=COLORS["Random Forest"])
    axes[1].barh(local8.index, local8, color=np.where(local8.ge(0), "#C25820", "#26669A"))
    axes[1].axvline(0, color=INK, lw=0.8)
    axes[0].set_title("Globale  ·  media di |SHAP|", loc="left", color=INK, fontweight="bold")
    axes[1].set_title(
        f"Locale  ·  esempio {case + 1} del test", loc="left", color=INK, fontweight="bold"
    )
    axes[0].set_xlabel("Impatto medio assoluto, log-odds")
    axes[1].set_xlabel("Contributo con segno, log-odds")
    for ax in axes:
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=0.14)

    return fig


def completeness(matrix):
    # Una colonna per ora e una riga per segnale, su scala invariata.
    fig, ax = plt.subplots(figsize=(11, 2.7), layout="constrained")
    heat = ax.imshow(100 * matrix, cmap="GnBu", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(24), range(1, 25))
    ax.set_yticks(range(4), matrix.index)
    ax.set_xlabel("Ora dall’ingresso")
    ax.tick_params(length=0, pad=7)
    ax.spines[:].set_visible(False)
    fig.colorbar(heat, ax=ax, label="Copertura (%)", shrink=0.87)
    return fig
