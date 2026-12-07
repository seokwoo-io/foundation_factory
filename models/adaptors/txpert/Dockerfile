ARG PYTHON_VERSION=3.12
FROM python:${PYTHON_VERSION}-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends git build-essential && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.5.11 /uv /usr/local/bin/uv
COPY models/adaptors/txpert/requirements.txt /tmp/requirements.txt
# requirements.txt carries the --find-links for the PyG wheels (torch-scatter, torch 2.6.0 + cu124)
RUN uv pip install --system --no-cache -r /tmp/requirements.txt
COPY src/fm_serve /opt/fm_serve/src/fm_serve
COPY models/adaptors/txpert /opt/fm_serve/adapter
ENV PYTHONPATH=/opt/fm_serve/src PYTHONUNBUFFERED=1
CMD ["python", "-m", "fm_serve.worker"]
