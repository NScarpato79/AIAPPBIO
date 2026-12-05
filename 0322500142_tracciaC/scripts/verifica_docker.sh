#!/bin/sh
set -eu

# La CLI riusa le tabelle verificate della GUI e scrive i risultati nel container.
mkdir -p /work/cache
python -m icu_course.cli --download

# Ricalcola le metriche dalle predizioni esportate, poi esegue la suite con copertura.
python scripts/verify_results.py
exec python -m pytest -q -p no:cacheprovider --cov=icu_course
