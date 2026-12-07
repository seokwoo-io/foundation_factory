# Build context: repository root.
#   docker build -f models/adaptors/esm2/Dockerfile -t fm-serve/esm2:0.1 .
ARG PYTHON_VERSION=3.11
FROM python:${PYTHON_VERSION}-slim-bookworm
COPY --from=ghcr.io/astral-sh/uv:0.5.11 /uv /usr/local/bin/uv
COPY models/adaptors/esm2/requirements.txt /tmp/requirements.txt
RUN uv pip install --system --no-cache -r /tmp/requirements.txt
COPY src/fm_serve /opt/fm_serve/src/fm_serve
COPY models/adaptors/esm2 /opt/fm_serve/adapter
ENV PYTHONPATH=/opt/fm_serve/src PYTHONUNBUFFERED=1
CMD ["python", "-m", "fm_serve.worker"]
