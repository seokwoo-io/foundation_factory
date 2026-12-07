"""Prediction table -> standard response."""
from __future__ import annotations

import math
from typing import Any

from fm_serve.adaptors import AdapterError, Artifact, InferenceRequest, InferenceResult


def _clean(value: Any) -> Any:
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    if hasattr(value, "item"):  # numpy scalar
        return _clean(value.item())
    return value


def predictions_result(table, smiles: list[str], info: dict[str, Any], request: InferenceRequest) -> InferenceResult:
    """``table``: pandas DataFrame indexed by SMILES, one column per property, rows in input order."""
    if list(table.index) != smiles:
        raise AdapterError("prediction rows do not match the input SMILES order")
    request.output_dir.mkdir(parents=True, exist_ok=True)
    path = request.output_dir / "predictions.csv"
    table.index.name = "smiles"
    table.to_csv(path)
    artifacts = [Artifact(name="predictions", path=str(path), format="csv", shape=[int(table.shape[0]), int(table.shape[1])],
                          description="one row per input SMILES (input order), one column per predicted property")]
    outputs: dict[str, Any] = {
        "n_molecules": int(table.shape[0]),
        "n_properties": int(table.shape[1]),
        "properties": [str(c) for c in table.columns],
    }
    inline_max = int(request.param("inline_max", 20))
    if table.shape[0] <= inline_max:
        outputs["predictions"] = [
            {"smiles": s, **{str(k): _clean(v) for k, v in row.items()}} for s, row in zip(smiles, table.to_dict("records"))
        ]
    return InferenceResult(outputs=outputs, artifacts=artifacts, metadata=info)
