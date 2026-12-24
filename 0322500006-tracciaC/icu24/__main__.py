# Avvia l'analisi da terminale e gestisce il salvataggio dei risultati.

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from .charts import completeness, explain, performance
from .export import archive
from .protocol import DEFAULT_CACHE, PROTOCOL
from .study import run
from .windows import paired_windows


def save_figures(result, folder, case=None):
    # Le figure individuali richiedono un indice esplicito e restano fuori dallo ZIP.
    folder.mkdir(parents=True, exist_ok=True)

    def save(fig, name):
        try:
            fig.savefig(folder / name, dpi=150)
        finally:
            plt.close(fig)

    raw = result.domains.fillna(0).sum(axis=1)
    save(performance(result.y, result.oof, raw), "prestazioni.png")
    save(completeness(result.coverage[PROTOCOL.forward_fill_hours]), "copertura.png")
    if case is not None:
        save(explain(result.shap, case=case), f"shap_caso_{case}.png")


def main(argv=None):
    # Riproduce il benchmark e le analisi facoltative della relazione.
    parser = argparse.ArgumentParser(description="ICU24 · mortalità documentata a 30 giorni")
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE, help="Cache MIMIC-IV Demo")
    parser.add_argument("--export", type=Path, help="Percorso ZIP per i soli aggregati")
    parser.add_argument("--full", action="store_true", help="Includi audit e confronto a 48 ore")
    parser.add_argument("--figures", type=Path, help="Directory delle figure PNG")
    parser.add_argument("--case", type=int, help="Esempio SHAP locale e globale, indice da zero")
    args = parser.parse_args(argv)
    if args.case is not None and (args.figures is None or args.case < 0):
        parser.error("--case richiede --figures e un indice non negativo")
    print("Verifica demo MIMIC-IV 2.2 e validazione 5 × 3…")
    result = run(args.cache)
    if args.case is not None and args.case >= len(result.shap):
        parser.error(f"--case deve essere compreso tra 0 e {len(result.shap) - 1}")
    print("Benchmark a 24 ore", result.scores.round(6), sep="\n")
    print("Varianti SOFA", result.variants.round(6), sep="\n")
    print("Mascheramento nel test", result.masking.round(6), sep="\n")
    if args.full:
        print("Selezione della coorte", result.flow, sep="\n")
        print("Lacune nelle serie orarie", result.missing.round(6), sep="\n")
        print("Differenze di Brier rispetto a SOFA", result.deltas.round(6), sep="\n")
        print("Verifica per sottogruppi", result.groups.to_string(index=False), sep="\n")
        print("TreeSHAP globale, media dei contributi assoluti")
        print(result.shap.drop(columns="base").abs().mean().sort_values(ascending=False))
        (people, events), scores, delta = paired_windows(args.cache)
        print(f"Confronto a 48 ore su {people} persone con {events} eventi")
        print(scores.round(6), delta.round(6), sep="\n")
    if args.figures:
        save_figures(result, args.figures, args.case)
        print("Figure salvate in", args.figures)
    if args.export:
        print("Archivio aggregato", archive(result, args.export))


if __name__ == "__main__":
    main()
