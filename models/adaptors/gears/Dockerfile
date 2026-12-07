# GEARS worker image. Build context is the repository root:
#   docker build -f models/adaptors/gears/Dockerfile -t fm-serve/gears:0.1 .
# Weights are mounted read-only at run time; nothing is downloaded in the image or at load.
ARG PYTHON_VERSION=3.11
FROM python:${PYTHON_VERSION}-slim-bookworm

# git: cell-gears is installed from a pinned GitHub commit. build-essential: fallback for sdists.
RUN apt-get update \
    && apt-get install -y --no-install-recommends git build-essential \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.5.11 /uv /usr/local/bin/uv

COPY models/adaptors/gears/requirements.txt /tmp/requirements.txt
RUN uv pip install --system --no-cache -r /tmp/requirements.txt

COPY src/fm_serve /opt/fm_serve/src/fm_serve
COPY models/adaptors/gears /opt/fm_serve/adapter

# numba (scanpy dependency) and matplotlib need writable cache/config dirs when the
# container runs as a non-root user.
ENV PYTHONPATH=/opt/fm_serve/src \
    PYTHONUNBUFFERED=1 \
    NUMBA_CACHE_DIR=/tmp/numba_cache \
    MPLCONFIGDIR=/tmp/matplotlib
CMD ["python", "-m", "fm_serve.worker"]
