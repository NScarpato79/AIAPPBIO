# Parametri delle finestre temporali, dell'imputazione e della validazione.

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class StudyProtocol:
    # primary_hours e secondary_hours sono misurate dall'ingresso in terapia intensiva.
    # coverage_limits serve a confrontare la copertura. Solo forward_fill_hours
    # determina per quante ore si propaga il valore usato dai modelli.

    seed: int = 3604
    outer_folds: int = 5
    inner_folds: int = 3
    bootstrap_repeats: int = 2000
    forward_fill_hours: int = 2
    primary_hours: int = 24
    secondary_hours: int = 48
    coverage_limits: tuple[int, ...] = (0, 1, 2, 4)


PROTOCOL = StudyProtocol()
DEFAULT_CACHE = Path("/tmp/icu24-demo")
