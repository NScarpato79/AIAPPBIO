"""Figure della relazione, prodotte dagli stessi input in CLI e in Jupyter."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve

from icu_course.modeling import shap_xgboost
from icu_course.pipeline import BOUNDS
from icu_course.settings import protocol

MODEL_COLORS = {
    "Regressione logistica L1": "#557447",
    "Random Forest": "#306790",
    "XGBoost": "#b15527",
    "SOFA score": "#674f80",
}
VITAL_LABELS = {
    "heart_rate": "Freq. cardiaca",
    "sbp": "PAS",
    "resp_rate": "Freq. respiratoria",
    "spo2": "SpO₂",
    "map": "PAM invasiva",
}


# Disegna il diagramma con i pazienti inclusi e i decessi ai due istanti di previsione.
def _flow(total, features, day):
    hours = protocol()["EARLY_HOURS"]
    fig, ax = plt.subplots(figsize=(7.1, 2.1))
    ax.axis("off")
    for x, label in [
        (0.15, f"{total} soggetti\nnel demo"),
        (
            0.50,
            f"A {hours} ore\n{len(features)} eleggibili\n{features.death_30d.sum()} eventi",
        ),
        (0.85, f"A 24 ore\n{len(day)} eleggibili\n{day.death_30d.sum()} eventi"),
    ]:
        ax.text(
            x,
            0.5,
            label,
            transform=ax.transAxes,
            ha="center",
            va="center",
            linespacing=1.5,
            bbox=dict(boxstyle="round,pad=.60", fc="#edf4f6", ec="#52758b"),
        )
    for x in (0.32, 0.67):
        ax.annotate(
            "",
            xy=(x + 0.035, 0.5),
            xytext=(x - 0.035, 0.5),
            xycoords="axes fraction",
            arrowprops=dict(arrowstyle="->", color="#52758b"),
        )
    return fig


# Genera i grafici della copertura oraria delle misure e della quota di predittori mancanti.
def _quality(cohort, vitals, features):
    events = vitals.merge(cohort[["stay_id", "intime"]], on="stay_id", validate="many_to_one")
    # Una sola presenza per soggetto, parametro e ora; nessun valore propagato.
    events["hour"] = ((events.charttime - events.intime).dt.total_seconds() // 3600).clip(
        0, protocol()["EARLY_HOURS"] - 1
    )
    measured = events.drop_duplicates(["stay_id", "variable", "hour"])
    rates = measured.groupby(["variable", "hour"]).size().unstack(fill_value=0)
    rates = (
        rates.reindex(index=BOUNDS, columns=range(protocol()["EARLY_HOURS"]), fill_value=0)
        * 100
        / len(cohort)
    )
    fig, ax = plt.subplots(figsize=(max(7.2, 0.65 * protocol()["EARLY_HOURS"]), 2.9))
    # Una cella vettoriale per misura e ora mantiene nitida la mappa anche ingrandendo l’SVG.
    ax.pcolormesh(
        np.arange(rates.shape[1] + 1) - 0.5,
        np.arange(rates.shape[0] + 1) - 0.5,
        rates,
        cmap="Blues",
        vmin=0,
        vmax=100,
        shading="flat",
    )
    ax.invert_yaxis()
    ax.set(
        yticks=range(5),
        yticklabels=list(VITAL_LABELS.values()),
        xticks=range(protocol()["EARLY_HOURS"]),
        xticklabels=range(1, protocol()["EARLY_HOURS"] + 1),
        xlabel="Ora dall’ingresso in ICU",
    )
    for (row, col), pct in np.ndenumerate(rates.to_numpy()):
        ax.text(
            col,
            row,
            f"{pct:.0f}%",
            ha="center",
            va="center",
            color="white" if pct > 59 else "#162937",
        )
    yield "copertura_oraria", fig

    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    for offset, suffix, label, color in [
        (-0.18, "_mean", "Media delle ore", "#3b6b85"),
        (0.18, "_last", "Ultima ora", "#c27a40"),
    ]:
        missing = [100 * features[key + suffix].isna().mean() for key in BOUNDS]
        bars = ax.barh(np.arange(5) + offset, missing, 0.34, label=label, color=color)
        ax.bar_label(bars, fmt="%.0f%%", padding=3, fontsize=8)
    ax.set(
        yticks=range(5),
        yticklabels=list(VITAL_LABELS.values()),
        xlim=(0, 100),
        xlabel="Pazienti con predittore mancante (%)",
    )
    ax.legend(loc="lower right", fontsize=8)
    yield "mancanti", fig


# Traccia le curve ROC, precisione-richiamo e calibrazione dalle predizioni fuori campione.
def _curves(frame, oof):
    y = frame.death_30d.to_numpy()
    fig, axes = plt.subplots(1, 3, figsize=(9.4, 3.25))
    for name, color in MODEL_COLORS.items():
        if name not in oof:
            continue
        prob = oof[name].to_numpy()
        fpr, tpr, _ = roc_curve(y, prob)
        prec, rec, _ = precision_recall_curve(y, prob)
        obs, pred = calibration_curve(
            y, prob, n_bins=protocol()["CALIBRATION_BINS"], strategy="quantile"
        )
        axes[0].plot(fpr, tpr, color=color, label=name)
        axes[1].step(rec, prec, where="post", color=color)
        axes[2].plot(pred, obs, "o-", color=color, markersize=3)
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.45)
    axes[1].axhline(y.mean(), ls="--", color="#666", lw=1)
    axes[2].plot([0, 1], [0, 1], "k--", alpha=0.45)
    for ax, title, x, ylabel in zip(
        axes,
        ["ROC", "Precisione e richiamo", "Calibrazione"],
        ["1 − specificità", "Richiamo", "Rischio previsto"],
        ["Sensibilità", "Precisione", "Frequenza osservata"],
        strict=True,
    ):
        ax.set(title=title, xlabel=x, ylabel=ylabel, xlim=(-0.02, 1.02), ylim=(-0.02, 1.02))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.89, bottom=0.31, wspace=0.48)
    return fig


# Confronta AUC ROC e average precision a 24 ore con i rispettivi intervalli bootstrap.
def _benchmark(intervals, prevalence):
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.9), sharey=True)
    for ax, key, title, baseline in zip(
        axes,
        ["auc_roc", "auc_pr"],
        ["AUC ROC", "Average precision"],
        [0.5, prevalence],
        strict=True,
    ):
        part = intervals.loc[(intervals.hours == 24) & (intervals.metric == key)].reset_index(
            drop=True
        )
        for row in part.itertuples():
            ax.hlines(row.Index, row.lower, row.upper, color=MODEL_COLORS[row.model], lw=2)
            ax.plot(row.estimate, row.Index, "o", color=MODEL_COLORS[row.model])
        ax.axvline(baseline, ls="--", color="#888", lw=1)
        ax.set(
            yticks=part.index,
            yticklabels=part.model,
            xlim=(0, 1),
            ylim=(-0.5, len(part) - 0.5),
            title=title,
            xlabel="Stima e intervallo al 95%",
        )
    return fig


# Genera il grafico dei contributi SHAP globali e la spiegazione del primo caso.
def _shap_plots(features):
    names, explanation = shap_xgboost(features)
    values = explanation.values
    indices = np.argsort(np.abs(values).mean(axis=0), kind="stable")[-10:]
    fig, (bars, dots) = plt.subplots(1, 2, figsize=(8.2, 3.8), sharey=True)
    bars.barh(range(len(indices)), np.abs(values[:, indices]).mean(axis=0), color="#396b88")
    bars.set(
        yticks=range(len(indices)),
        yticklabels=np.array(names)[indices],
        xlabel="Media del contributo assoluto",
    )
    # Lo scarto verticale separa punti sovrapposti senza cambiare il valore SHAP.
    rng = np.random.default_rng(protocol()["SEED"])
    for rank, index in enumerate(indices):
        dots.scatter(
            values[:, index],
            rank + rng.uniform(-0.18, 0.18, len(values)),
            s=13,
            alpha=0.7,
            color="#396b88",
        )
    dots.axvline(0, color="#777", lw=0.8)
    dots.set_xlabel("Contributi individuali (log-odds)")
    yield "shap_globale", fig

    order = np.argsort(-np.abs(values[0]), kind="stable")
    selected = order[:7]
    contributions = [values[0, order[7:]].sum(), *values[0, selected][::-1]]
    labels = [f"Altri {len(order) - 7} predittori"]
    for i in selected[::-1]:
        flag = "*" if pd.isna(features.iloc[0][names[i]]) else ""
        labels.append(f"{names[i]} = {explanation.data[0, i]:.1f}{flag}")
    base = float(explanation.base_values[0])
    endpoints = np.r_[base, base + np.cumsum(contributions)]
    fig, ax = plt.subplots(figsize=(7.6, 3.45))
    for pos, (start, end) in enumerate(zip(endpoints[:-1], endpoints[1:], strict=True)):
        ax.barh(
            pos, end - start, left=start, height=0.55, color="#b15527" if end > start else "#306790"
        )
        if pos + 1 < len(labels):
            ax.vlines(end, pos + 0.28, pos + 0.72, ls=":", lw=1, color="#888")
    ax.axvline(base, color="#888", ls="--", lw=1)
    ax.set(
        yticks=range(len(labels)),
        yticklabels=labels,
        xlabel="Uscita del modello (log-odds)",
        title=f"Valore di base {base:.2f}    →    Caso individuale {endpoints[-1]:.2f}",
    )
    yield "shap_locale", fig


# Esporta ogni figura in PNG e SVG dallo stesso disegno e restituisce i percorsi dei PNG.
def report_figures(directory, total, cohort, vitals, features, day, oof, intervals):
    if not oof.index.equals(pd.Index(features.subject_id)):
        raise ValueError("Ordine di predizioni e soggetti incoerente")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    with (
        plt.rc_context(plt.rcParamsDefault),
        plt.rc_context(
            {
                "font.size": 9,
                "figure.dpi": 110,
                "svg.fonttype": "none",
                "svg.hashsalt": "icu-course",
            }
        ),
    ):
        for name, fig in [
            ("coorte", _flow(total, features, day)),
            *_quality(cohort, vitals, features),
            (f"curve_{protocol()['EARLY_HOURS']}h", _curves(features, oof)),
            ("benchmark_24h", _benchmark(intervals, day.death_30d.mean())),
            *_shap_plots(features),
        ]:
            if name != f"curve_{protocol()['EARLY_HOURS']}h":
                fig.tight_layout()
            path = directory / f"{name}.png"
            fig.savefig(path, dpi=protocol()["FIGURE_DPI"], bbox_inches="tight", pad_inches=0.1)
            fig.savefig(
                path.with_suffix(".svg"),
                bbox_inches="tight",
                pad_inches=0.1,
                metadata={"Date": None},
            )
            plt.close(fig)
            paths.append(path)
    return paths
