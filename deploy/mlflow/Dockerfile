# MLflow tracking server for local development. Pin the version to the client in uv.lock.
FROM python:3.12-slim
ARG MLFLOW_VERSION=3.18.1
RUN pip install --no-cache-dir "mlflow==${MLFLOW_VERSION}"
WORKDIR /mlflow
