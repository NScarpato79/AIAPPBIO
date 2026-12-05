FROM python:3.11-slim@sha256:b7a9e5f6a93d6d4a31f129bbd4bdee69efccb6ded0fb230d78aafaf37af98377 AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 GRADIO_SERVER_NAME=0.0.0.0 GRADIO_SERVER_PORT=7860 ICU_WORKSPACE=/work HOME=/tmp HF_HOME=/tmp/hf GRADIO_TEMP_DIR=/tmp/gradio MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mpl NUMBA_CACHE_DIR=/tmp/numba
WORKDIR /app
COPY requirements-runtime.txt ./
# Il servizio ricalcola i grafici e le spiegazioni con XGBoost per CPU.
RUN python -m pip install --no-cache-dir --no-compile --only-binary=:all: \
    -c requirements-runtime.txt gradio numpy pandas scikit-learn joblib duckdb shap matplotlib xgboost-cpu==3.2.0 \
    && install -d -o 65534 -g 65534 /work
COPY src/icu_course ./icu_course
USER 65534:65534
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/', timeout=3)"
CMD ["python", "-m", "icu_course.ui"]

# I controlli usano lo stesso runtime della GUI e una copia temporanea dei risultati.
FROM runtime AS verifica
USER root
WORKDIR /verifica
RUN python -m pip install --no-cache-dir --no-compile pytest==9.2.0 pytest-cov==7.1.0 \
    && ln -s /work/cache data \
    && chown 65534:65534 /verifica
COPY pyproject.toml ./
COPY tests ./tests
COPY scripts ./scripts
ENV PYTHONPATH=/app COVERAGE_FILE=/tmp/.coverage
USER 65534:65534
HEALTHCHECK NONE
CMD ["sh", "scripts/verifica_docker.sh"]

# Il normale build di Docker produce l’immagine per la sola applicazione.
FROM runtime AS gui
