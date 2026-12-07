# Build context: repository root.
#   docker build -f models/adaptors/h_optimus_0/Dockerfile -t fm-serve/h-optimus-0:0.1 .
ARG PYTHON_VERSION=3.11
FROM python:${PYTHON_VERSION}-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends git build-essential \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.5.11 /uv /usr/local/bin/uv
COPY models/adaptors/h_optimus_0/requirements.txt /tmp/requirements.txt
RUN uv pip install --system --no-cache -r /tmp/requirements.txt
COPY src/fm_serve /opt/fm_serve/src/fm_serve
COPY models/adaptors/h_optimus_0 /opt/fm_serve/adapter
ENV PYTHONPATH=/opt/fm_serve/src PYTHONUNBUFFERED=1
CMD ["python", "-m", "fm_serve.worker"]
