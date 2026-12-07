"""Raw GEARS predictions -> standard response."""
from __future__ import annotations

from typing import Any

from fm_serve.adaptors import InferenceRequest, InferenceResult
from fm_serve.adaptors.io import save_matrix, top_changes

# Inline summaries are kept for at most this many perturbations; the matrix has all of them.
MAX_INLINE_SUMMARIES = 100


def build_result(raw: dict[str, Any], request: InferenceRequest, top_k: int) -> InferenceResult:
    names: list[str] = raw["names"]
    genes: list[str] = raw["genes"]
    pred, control = raw["pred"], raw["control_mean"]

    artifacts = save_matrix(
        request.output_dir, "predicted_expression", pred, rows=names, cols=genes,
        description="predicted mean post-perturbation expression, log1p(normalised counts); "
                    "rows = perturbations, cols = gene symbols",
    )
    artifacts += save_matrix(
        request.output_dir, "control_mean", control.reshape(1, -1), rows=["ctrl"], cols=genes,
        description="mean expression of the sampled control cells the predictions start from "
                    "(same units and columns); predicted_expression - control_mean = predicted effect",
    )

    outputs: dict[str, Any] = {"n_perturbations": len(names), "n_genes": len(genes)}
    if top_k > 0:
        k = min(top_k, len(genes))
        outputs["top_changes"] = {
            name: top_changes(pred[i], control, genes, k=k)
            for i, name in enumerate(names[:MAX_INLINE_SUMMARIES])
        }
        if len(names) > MAX_INLINE_SUMMARIES:
            outputs["top_changes_truncated"] = (
                f"first {MAX_INLINE_SUMMARIES} of {len(names)} perturbations; "
                "compute the rest from predicted_expression.npy - control_mean.npy"
            )
    if raw["novel_genes"]:
        outputs["genes_not_perturbed_in_training_data"] = raw["novel_genes"]

    return InferenceResult(
        outputs=outputs,
        artifacts=artifacts,
        metadata={
            "units": "log1p of library-size-normalised counts",
            "baseline": "mean of the sampled control cells (control_mean artifact)",
            "n_control_cells": raw["n_control_cells"],
            "seed": raw["seed"],
            "training_data": raw["dataset"],
            "cell_types": raw["cell_types"],
        },
    )
