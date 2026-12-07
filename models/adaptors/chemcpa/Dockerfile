# chemCPA sandbox. Build context is the repository root:
#   docker build -f models/adaptors/chemcpa/Dockerfile -t fm-serve/chemcpa:0.1 .
# Weights (checkpoints, sci-Plex h5ad, drug embedding table) are mounted read-only at run time.
ARG PYTHON_VERSION=3.10
FROM python:${PYTHON_VERSION}-slim-bookworm
# git: chemCPA is installed from a pinned commit; build-essential: fallback for sdists;
# libxrender1/libxext6: shared libraries the rdkit wheel links against (rdkit.Chem.Draw)
RUN apt-get update && apt-get install -y --no-install-recommends git build-essential libxrender1 libxext6 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.5.11 /uv /usr/local/bin/uv
COPY models/adaptors/chemcpa/requirements.txt /tmp/requirements.txt
RUN uv pip install --system --no-cache -r /tmp/requirements.txt
COPY src/fm_serve /opt/fm_serve/src/fm_serve
COPY models/adaptors/chemcpa /opt/fm_serve/adapter
ENV PYTHONPATH=/opt/fm_serve/src PYTHONUNBUFFERED=1
CMD ["python", "-m", "fm_serve.worker"]
