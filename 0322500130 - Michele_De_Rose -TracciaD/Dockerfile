FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    MONAI_INPUT_PATH=/var/monai/input \
    MONAI_OUTPUT_PATH=/var/monai/output

WORKDIR /opt/monai/app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt pyproject.toml README.md ./
COPY src ./src
COPY tests ./tests

RUN python -m pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt && \
    pip install --no-cache-dir -e . && \
    mkdir -p /var/monai/input /var/monai/output

CMD ["python", "-m", "medimaging", "--output", "/var/monai/output", "--seed", "42"]
