"""Cell embeddings -> standard response."""
from __future__ import annotations

from typing import Any

import numpy as np

from fm_serve.adaptors import AdapterError, InferenceRequest, InferenceResult
from fm_serve.adaptors.io import save_matrix


def embeddings_result(embeddings: np.ndarray, cell_index: np.ndarray, obs_names: list[str], info: dict[str, Any],
                      request: InferenceRequest) -> InferenceResult:
    """``embeddings[i]`` belongs to input cell ``cell_index[i]``; rows are put back in input order."""
    if not np.isfinite(embeddings).all():
        raise AdapterError("model produced non-finite embeddings")
    order = np.argsort(cell_index)
    embeddings, cell_index = embeddings[order], cell_index[order]
    kept = [obs_names[i] for i in cell_index]
    dropped = sorted(set(range(len(obs_names))) - set(cell_index.tolist()))
    artifacts = save_matrix(
        request.output_dir, "embeddings", embeddings, rows=kept,
        description="cell embeddings in input order; cells without vocabulary genes are omitted",
    )
    return InferenceResult(
        outputs={
            "n_cells": int(embeddings.shape[0]),
            "embedding_dim": int(embeddings.shape[1]),
            "n_cells_dropped": len(dropped),
        },
        artifacts=artifacts,
        metadata={**info, "dropped_cells": [obs_names[i] for i in dropped[:100]]},
    )
