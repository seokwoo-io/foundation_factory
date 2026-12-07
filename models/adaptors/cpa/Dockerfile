# CPA (theislab/cpa, PyPI cpa-tools). Build context: repository root.
#   docker build -f models/adaptors/cpa/Dockerfile -t fm-serve/cpa:0.1 .
# The pinned torch 2.0.0+cu118 wheel bundles its CUDA 11.8 runtime; the host only
# needs an NVIDIA driver and the nvidia container runtime.
ARG PYTHON_VERSION=3.10
FROM python:${PYTHON_VERSION}-slim-bookworm

# tk: cpa/_model.py does `from tkinter import N`; the slim image ships _tkinter
#     without libtk8.6, so importing cpa fails without it.
# libxrender1/libxext6: shared libraries rdkit-pypi loads for its drawing code.
# libgomp1: OpenMP runtime for numba / scikit-learn wheels.
RUN apt-get update && apt-get install -y --no-install-recommends \
        git build-essential tk libxrender1 libxext6 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.5.11 /uv /usr/local/bin/uv
COPY models/adaptors/cpa/requirements.txt /tmp/requirements.txt
RUN uv pip install --system --no-cache -r /tmp/requirements.txt

# numba / matplotlib want writable cache dirs; the container may run as any uid.
ENV NUMBA_CACHE_DIR=/tmp/numba_cache MPLCONFIGDIR=/tmp/matplotlib

COPY src/fm_serve /opt/fm_serve/src/fm_serve
COPY models/adaptors/cpa /opt/fm_serve/adapter
ENV PYTHONPATH=/opt/fm_serve/src PYTHONUNBUFFERED=1
CMD ["python", "-m", "fm_serve.worker"]
