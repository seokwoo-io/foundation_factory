# State (Arc Institute): State Embedding + State Transition. Build context = repository root.
# arc-state needs Python >=3.11,<3.13; the torch wheel from PyPI bundles its CUDA runtime.
ARG PYTHON_VERSION=3.11
FROM python:${PYTHON_VERSION}-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends git build-essential && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.5.11 /uv /usr/local/bin/uv
COPY models/adaptors/state/requirements.txt /tmp/requirements.txt
RUN uv pip install --system --no-cache -r /tmp/requirements.txt
COPY src/fm_serve /opt/fm_serve/src/fm_serve
COPY models/adaptors/state /opt/fm_serve/adapter
# Weights are mounted read-only and nothing is downloaded at run time.
ENV PYTHONPATH=/opt/fm_serve/src PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
CMD ["python", "-m", "fm_serve.worker"]
