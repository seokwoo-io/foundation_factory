"""Tile embeddings -> standard response."""
from __future__ import annotations

import numpy as np

from fm_serve.adaptors import AdapterError, InferenceRequest, InferenceResult
from fm_serve.adaptors.io import save_matrix


def embeddings_result(embeddings: np.ndarray, paths: list[str], info: dict, request: InferenceRequest) -> InferenceResult:
    if not np.isfinite(embeddings).all():
        raise AdapterError("model produced non-finite embeddings")
    artifacts = save_matrix(request.output_dir, "embeddings", embeddings, rows=paths,
                            description="one embedding per tile, rows in request order (image_paths, then image_dir sorted)")
    return InferenceResult(
        outputs={"n_tiles": int(embeddings.shape[0]), "embedding_dim": int(embeddings.shape[1])},
        artifacts=artifacts,
        metadata=info,
    )
