# One image for the api, the poller and the worker (they differ only in the command).
# It holds code and dependencies and nothing else: no .env, no ONNX model, no data/ (rule D3).
# The models and indexes are mounted read-only at run time; secrets come from the environment.
# CPU-only torch comes from the Linux CPU index set in pyproject.toml.

FROM python:3.12-slim-bookworm AS build
COPY --from=ghcr.io/astral-sh/uv:0.13.17 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never UV_PROJECT_ENVIRONMENT=/app/.venv
WORKDIR /app
# dependencies first, so a code change does not reinstall torch
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-default-groups --group nn --no-install-project
COPY src ./src
COPY configs ./configs
RUN uv sync --frozen --no-default-groups --group nn

FROM python:3.12-slim-bookworm
RUN useradd --system --uid 10001 --create-home --shell /usr/sbin/nologin app
COPY --from=build --chown=app:app /app /app
# the model cache directory must exist and belong to `app`, or a fresh named volume mounted there
# is created root-owned and the first model download fails
RUN mkdir -p /home/app/.cache/huggingface && chown -R app:app /home/app/.cache
ENV PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/home/app/.cache/huggingface
WORKDIR /app
USER app
EXPOSE 8000
# Default for the api; the worker and poller override it in Compose with the heartbeat check.
HEALTHCHECK --interval=15s --timeout=5s --start-period=60s --retries=5 \
    CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/ready', timeout=4)"]
CMD ["uvicorn", "--factory", "triage.serve.app:default_app", "--host", "0.0.0.0", "--port", "8000"]
