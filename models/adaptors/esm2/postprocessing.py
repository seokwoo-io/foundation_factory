"""Pooled / per-residue embeddings -> standard response."""
from __future__ import annotations

from typing import Any

import numpy as np

from fm_serve.adaptors import AdapterError, Artifact, InferenceRequest, InferenceResult
from fm_serve.adaptors.io import save_matrix


def embeddings_result(
    pooled: np.ndarray,
    per_residue: list[np.ndarray] | None,
    pairs: list[tuple[str, str]],
    info: dict[str, Any],
    request: InferenceRequest,
) -> InferenceResult:
    if not np.isfinite(pooled).all():
        raise AdapterError("model produced non-finite embeddings")
    ids = [rid for rid, _ in pairs]
    artifacts = save_matrix(request.output_dir, "embeddings", pooled, rows=ids,
                            description=f"one {info['pooling']}-pooled embedding per sequence, rows in input order")
    if per_residue is not None:
        folder = request.output_dir / "per_residue"
        folder.mkdir(parents=True, exist_ok=True)
        for (rid, seq), mat in zip(pairs, per_residue):
            if mat.shape[0] != len(seq):
                raise AdapterError(f"'{rid}': {mat.shape[0]} residue vectors for {len(seq)} residues")
            safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in rid)
            path = folder / f"{safe}.npy"
            np.save(path, mat.astype(np.float32))
            artifacts.append(Artifact(name=f"per_residue/{rid}", path=str(path), format="npy",
                                      shape=list(mat.shape), description="residue x d, special tokens removed"))
    return InferenceResult(
        outputs={
            "n_sequences": int(pooled.shape[0]),
            "embedding_dim": int(pooled.shape[1]),
            "lengths": {rid: len(seq) for rid, seq in pairs},
        },
        artifacts=artifacts,
        metadata=info,
    )
