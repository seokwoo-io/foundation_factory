"""Raw CPA output -> standard response."""
from __future__ import annotations

from typing import Any, Sequence

from fm_serve.adaptors import InferenceRequest, InferenceResult
from fm_serve.adaptors.io import save_matrix, top_changes

SCALE_TEXT = {
    "log1p": "mean over basal cells of log1p(predicted NB mean counts), natural log",
    "counts": "mean over basal cells of the predicted NB mean counts (raw-count scale at each basal cell's "
              "library size over the model's 5000 genes; not depth-normalised)",
}


def _with_symbols(changes: dict[str, list[dict[str, Any]]], symbol_of: dict[str, str]) -> dict[str, list[dict[str, Any]]]:
    return {
        side: [{"gene": r["gene"], "symbol": symbol_of.get(r["gene"], ""), "delta": r["delta"]} for r in rows]
        for side, rows in changes.items()
    }


def perturbation_result(raw: dict[str, Any], request: InferenceRequest) -> InferenceResult:
    """``raw``: means (n_pert x n_genes), control (n_genes,), perturbations, genes, symbols, scale, ..."""
    perts = raw["perturbations"]
    genes: Sequence[str] = raw["genes"]
    symbol_of = dict(zip(genes, raw["symbols"]))
    scale = raw["scale"]
    top_k = raw["top_k"]

    import numpy as np

    matrix = np.vstack([raw["means"], raw["control"][None, :]])
    rows = [p.label for p in perts] + ["control"]
    artifacts = save_matrix(
        request.output_dir, "predicted_expression", matrix, rows=rows, cols=genes,
        description=(
            f"{SCALE_TEXT[scale]}. Rows: requested perturbations, then 'control' (the same basal cells "
            f"predicted under vehicle {raw['control_drug']}). Columns: Ensembl gene ids."
        ),
    )

    summaries = []
    for i, p in enumerate(perts):
        summaries.append({
            "label": p.label,
            "drugs": [{"id": d, "name": raw["drug_names"].get(d, ""), "dose": dose} for d, dose in zip(p.drugs, p.doses)],
            # train/valid: combination measured and used for training; ood: measured but held out;
            # unseen_combination: never measured (both drugs known individually or in other pairs)
            "training_status": p.status,
            "dose_in_training_range": p.dose_in_training_range,
            "top_changes_vs_control": _with_symbols(top_changes(raw["means"][i], raw["control"], genes, k=top_k), symbol_of),
        })

    warnings = list(raw.get("warnings", []))
    if any(not p.dose_in_training_range for p in perts):
        warnings.append(
            f"Every treated cell in Combo Sci-Plex carries dose {raw['default_dose']:g} (log_dose), so the dose "
            "response was fitted on a single dose per drug; predictions at other doses are extrapolation."
        )
    if any(p.status == "unseen_combination" for p in perts):
        warnings.append("Some combinations were never measured in Combo Sci-Plex: additive latent-space composition, unvalidated.")

    return InferenceResult(
        outputs={
            "n_perturbations": len(perts),
            "n_genes": len(genes),
            "n_basal_cells": raw["n_basal_cells"],
            "basal_population": raw["basal_population"],
            "scale": scale,
            "delta_definition": f"predicted(perturbation) - predicted(control) on the '{scale}' scale",
            "perturbations": summaries,
        },
        artifacts=artifacts,
        metadata={
            "checkpoint": raw["checkpoint"],
            "cell_type": raw["cell_type"],
            "control_drug": raw["control_drug"],
            "seed": raw["seed"],
            "scale_description": SCALE_TEXT[scale],
            "basal_info": raw.get("basal_info", {}),
            "warnings": warnings,
        },
    )


def embed_result(raw: dict[str, Any], request: InferenceRequest) -> InferenceResult:
    artifacts = save_matrix(
        request.output_dir, "embeddings", raw["latent_basal"], rows=raw["cell_ids"],
        description="CPA basal latent (encoder output; trained adversarially to be perturbation-invariant), n_cells x n_latent",
    )
    outputs = {
        "n_cells": int(raw["latent_basal"].shape[0]),
        "embedding_dim": int(raw["latent_basal"].shape[1]),
        "embeddings": "latent_basal",
    }
    if raw.get("latent_after") is not None:
        artifacts += save_matrix(
            request.output_dir, "latent_after", raw["latent_after"], rows=raw["cell_ids"],
            description="CPA latent after adding the perturbation (obs condition_ID / log_dose) and cell-type embeddings",
        )
        outputs["latent_after"] = "written (perturbations read from obs['condition_ID'])"
    return InferenceResult(
        outputs=outputs,
        artifacts=artifacts,
        metadata={"checkpoint": raw["checkpoint"], "basal_info": raw["basal_info"], "warnings": raw.get("warnings", [])},
    )


def list_result(raw: dict[str, Any], request: InferenceRequest) -> InferenceResult:
    return InferenceResult(outputs=raw, metadata={"checkpoint": raw.pop("checkpoint")})
