"""Helpers shared by adapters for the standard response.

numpy / anndata are imported lazily: they come from the model's sandbox, not
from fm_serve.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from .base import Artifact, InvalidInput


def read_h5ad(path: str | Path, required_obs: Sequence[str] = (), required_var: Sequence[str] = ()):
    """Read an AnnData file, turning the common mistakes into InvalidInput."""
    import anndata as ad

    try:
        adata = ad.read_h5ad(path)
    except Exception as exc:
        raise InvalidInput(f"cannot read h5ad '{path}': {type(exc).__name__}: {exc}") from exc
    if adata.n_obs == 0 or adata.n_vars == 0:
        raise InvalidInput(f"'{path}' is empty: {adata.n_obs} cells x {adata.n_vars} genes")
    for col in required_obs:
        if col not in adata.obs.columns:
            raise InvalidInput(f"'{path}': obs column '{col}' is required; have {list(adata.obs.columns)[:20]}")
    for col in required_var:
        if col not in adata.var.columns:
            raise InvalidInput(f"'{path}': var column '{col}' is required; have {list(adata.var.columns)[:20]}")
    return adata


def looks_like_raw_counts(X, n: int = 200) -> bool:
    """True when the first rows of X are non-negative integers."""
    import numpy as np

    sample = X[: min(n, X.shape[0])]
    sample = sample.toarray() if hasattr(sample, "toarray") else np.asarray(sample)
    return bool(sample.min() >= 0 and np.allclose(sample, np.round(sample)))


def save_matrix(
    output_dir: Path,
    name: str,
    matrix: Any,
    rows: Sequence[str] | None = None,
    cols: Sequence[str] | None = None,
    description: str = "",
) -> list[Artifact]:
    """Write ``<name>.npy`` (float32) plus ``<name>.index.json`` with row/column labels.

    Row i of the matrix belongs to ``rows[i]``. Returns the artifacts to put in
    the InferenceResult.
    """
    import numpy as np

    matrix = np.asarray(matrix, dtype=np.float32)
    if rows is not None and len(rows) != matrix.shape[0]:
        raise ValueError(f"{name}: {len(rows)} row labels for {matrix.shape[0]} rows")
    if cols is not None and len(cols) != matrix.shape[1]:
        raise ValueError(f"{name}: {len(cols)} column labels for {matrix.shape[1]} columns")
    output_dir.mkdir(parents=True, exist_ok=True)
    npy = output_dir / f"{name}.npy"
    np.save(npy, matrix)
    artifacts = [Artifact(name=name, path=str(npy), format="npy", shape=list(matrix.shape), description=description)]
    if rows is not None or cols is not None:
        index = output_dir / f"{name}.index.json"
        index.write_text(json.dumps({
            "rows": None if rows is None else [str(r) for r in rows],
            "cols": None if cols is None else [str(c) for c in cols],
        }))
        artifacts.append(Artifact(name=f"{name}_index", path=str(index), format="json",
                                  description=f"row/column labels of {name}.npy"))
    return artifacts


def top_changes(pred: Any, baseline: Any, genes: Sequence[str], k: int = 20) -> dict[str, list[dict[str, Any]]]:
    """Largest predicted increases/decreases vs a baseline, for inline summaries."""
    import numpy as np

    delta = np.asarray(pred, dtype=np.float64) - np.asarray(baseline, dtype=np.float64)
    order = np.argsort(delta)

    def rows(idx):
        return [{"gene": str(genes[i]), "delta": round(float(delta[i]), 4)} for i in idx]

    return {"up": rows(order[::-1][:k]), "down": rows(order[:k])}
