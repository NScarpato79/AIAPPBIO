"""Stato di avanzamento della singola sessione Gradio."""

from contextlib import contextmanager
from dataclasses import dataclass
from html import escape


@dataclass(frozen=True)
class Step:
    percent: int | None
    label: str
    finished: bool = False

    # Mostra l’attività e la percentuale. In coda la barra è indeterminata.
    def html(self) -> str:
        percent = self.percent
        if percent is None and self.finished:
            percent = 0
        value = f' value="{percent}"' if percent is not None else ""
        amount = f"{percent}%" if percent is not None else "In attesa"
        label = escape(self.label)
        return (
            '<div class="icu-progress" role="status" aria-live="polite">'
            f"<div><strong>{amount}</strong> <span>{label}</span></div>"
            f'<progress max="100"{value} aria-label="{label}" '
            f'aria-valuetext="{amount}"></progress></div>'
        )


@dataclass
class SessionProgress:
    initial: Step = Step(None, "Preparazione dell’analisi iniziale")
    manual: Step | None = None

    # Registra il clic prima che il lavoro entri nella coda di calcolo.
    def enqueue(self):
        self.manual = Step(None, "Richiesta ricevuta · attesa del turno di calcolo")

    # Durante l’attesa mostra anche cosa sta facendo l’analisi iniziale di questa sessione.
    def current(self) -> Step:
        if self.manual is None:
            return self.initial
        if self.manual.percent is None and not self.manual.finished and not self.initial.finished:
            return Step(
                self.initial.percent,
                f"Analisi in coda. Preparazione iniziale · {self.initial.label}",
            )
        return self.manual

    # Pubblica ciascuna fase sia per il browser che per i client dell’API Gradio.
    @contextmanager
    def track(self, channel, native):
        # La sostituzione di un intero Step mantiene coerenti valore e testo durante una lettura.
        def update(fraction, desc):
            percent = round(100 * fraction) if fraction > 0 else None
            setattr(self, channel, Step(percent, desc, finished=fraction == 1))
            native(fraction, desc=desc)

        try:
            yield update
        except Exception as exc:
            previous = getattr(self, channel)
            percent = previous.percent if previous else None
            setattr(self, channel, Step(percent, f"Analisi interrotta · {exc}", finished=True))
            raise
