FROM prom/prometheus:v3.15.1 AS monitoring
COPY --chmod=0644 config/prometheus.yml /etc/prometheus/prometheus.yml

FROM grafana/grafana:13.3.2 AS grafana
COPY config/grafana/provisioning/ /etc/grafana/provisioning/
COPY config/grafana/dashboards/ /etc/grafana/dashboards/

FROM python:3.12-slim-bookworm AS base

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
WORKDIR /app

RUN groupadd --gid 10001 app \
    && useradd --uid 10001 --gid app --create-home app \
    && install -d -o app -g app /app/artifacts /tracking /data

COPY requirements-serving.txt ./
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install --only-binary=:all: --no-compile -r requirements-serving.txt \
    && site_packages="$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')" \
    && find "$site_packages/numpy" "$site_packages/pandas" "$site_packages/scipy" "$site_packages/sklearn" \
        -type d -name tests -prune -exec rm -rf {} +

FROM base AS tracking
COPY requirements.txt ./
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install --only-binary=:all: --no-compile -r requirements.txt
USER app

FROM base AS trainer
COPY requirements-trainer.txt ./
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install --only-binary=:all: --no-compile -r requirements-trainer.txt
COPY src/ src/
COPY config/settings.yaml config/settings.yaml
COPY --chown=app:app house-prices-advanced-regression-techniques/train.csv house-prices-advanced-regression-techniques/test.csv /data/
ENV HOUSE_PRICE_DATA_DIR=/data
USER app
CMD ["python", "-m", "src.models.trainer"]

FROM base AS serving
COPY src/ src/
COPY config/settings.yaml config/settings.yaml
USER app
EXPOSE 8000
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--no-access-log"]
