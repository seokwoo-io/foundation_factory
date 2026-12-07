"""Cell embeddings -> standard response."""
from __future__ import annotations

from typing import Any

import numpy as np

from fm_serve.adaptors import AdapterError, InferenceRequest, InferenceResult
from fm_serve.adaptors.io import save_matrix


def embeddings_result(embeddings: np.ndarray, obs_names: Any, info: dict, request: InferenceRequest) -> InferenceResult:
    if not np.isfinite(embeddings).all():
        raise AdapterError("model produced non-finite embeddings")
    artifacts = save_matrix(
        request.output_dir, "embeddings", embeddings, rows=list(obs_names),
        description="L2-normalised cell embeddings, one row per cell in input order",
    )
    return InferenceResult(
        outputs={"n_cells": int(embeddings.shape[0]), "embedding_dim": int(embeddings.shape[1])},
        artifacts=artifacts,
        metadata=info,
    )
