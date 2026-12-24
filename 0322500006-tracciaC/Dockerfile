FROM python:3.11-slim@sha256:d53230baf257e695b3d3096b8bfe47bb24ebde171eb74b9d3c5164cf017849cf AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg \
    HOME=/tmp OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt constraints.txt .
RUN pip install --no-cache-dir -c constraints.txt -r requirements.txt && pip check

FROM runtime AS app
COPY icu24 icu24
COPY tests tests
COPY pyproject.toml .
USER 10001:10001
CMD ["python", "-m", "icu24"]
