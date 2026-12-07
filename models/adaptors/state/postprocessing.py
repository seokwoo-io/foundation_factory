"""Raw State outputs -> standard fm_serve response."""
from __future__ import annotations

from typing import Any

from fm_serve.adaptors import AdapterError, Artifact, InferenceRequest, InferenceResult
from fm_serve.adaptors.io import save_matrix, top_changes


def embed_result(raw: dict[str, Any], request: InferenceRequest, metadata: dict[str, Any]) -> InferenceResult:
    import numpy as np

    emb = np.asarray(raw["embeddings"], dtype=np.float32)
    obs_names = raw["obs_names"]
    if emb.shape[0] != len(obs_names):
        raise AdapterError(f"State returned {emb.shape[0]} embeddings for {len(obs_names)} cells")
    if not np.isfinite(emb).all():
        bad = int((~np.isfinite(emb).all(axis=1)).sum())
        raise AdapterError(f"State returned non-finite embeddings for {bad} of {emb.shape[0]} cells")
    artifacts = save_matrix(
        request.output_dir, "embeddings", emb, rows=obs_names,
        description="State Embedding per cell (first 2048 dims: cell embedding; last 10: dataset embedding); rows = obs_names",
    )
    if raw.get("h5ad_path"):
        artifacts.append(Artifact(
            name="embedded_h5ad", path=str(raw["h5ad_path"]), format="h5ad", shape=[emb.shape[0], raw["n_vars"]],
            description=f"input AnnData + obsm['{raw['embed_key']}']; pass as h5ad_path to predict_perturbation (ST-SE variants)",
        ))
    return InferenceResult(
        outputs={
            "n_cells": int(emb.shape[0]),
            "embedding_dim": int(emb.shape[1]),
            "genes_matched": raw["genes_matched"],
            "n_genes_input": raw["n_vars"],
            "embed_key": raw["embed_key"] if raw.get("h5ad_path") else None,
        },
        artifacts=artifacts,
        metadata={**metadata, "gene_source": raw["gene_source"], "batch_size": raw["batch_size"], "seed": raw["seed"]},
    )


def st_result(raw: dict[str, Any], request: InferenceRequest, metadata: dict[str, Any]) -> InferenceResult:
    """Write predictions as an AnnData whose X is gene space when the checkpoint decodes to genes."""
    import anndata as ad
    import numpy as np
    import pandas as pd

    inp = raw["inputs"]
    preds = raw["preds"]  # [N, output_dim], space of obsm[embed_key]
    genes_pred = raw["gene_preds"]  # [N, G] or None
    gene_names = raw["gene_names"]
    n = len(inp.obs_names)

    obs = inp.adata.obs.iloc[inp.src_idx].copy()
    obs.index = pd.Index(inp.obs_names)
    obs[inp.pert_col] = pd.Categorical(inp.pert_names)
    obs["state_virtual"] = inp.is_virtual
    obs["state_is_control"] = inp.pert_names == inp.control_pert

    if genes_pred is not None:
        X, x_space = genes_pred, "gene"
    else:
        X, x_space = preds, ("gene" if raw["preds_are_genes"] else "embedding")
    if x_space == "gene" and gene_names is not None and len(gene_names) == X.shape[1]:
        var = pd.DataFrame(index=pd.Index([str(g) for g in gene_names], name="gene"))
    else:
        var = pd.DataFrame(index=pd.Index([f"dim_{i}" for i in range(X.shape[1])]))
    out = ad.AnnData(X=X, obs=obs, var=var)
    out.obsm[inp.embed_key] = preds  # same place the State CLI writes to
    out.uns["state"] = {
        "model": str(metadata.get("variant")),
        "X": f"predicted {'log1p expression (clipped to [0, 14])' if x_space == 'gene' else 'state'}; "
             f"obsm['{inp.embed_key}'] = predicted {inp.embed_key}",
        "pert_col": inp.pert_col,
        "control_pert": inp.control_pert,
        "seed": int(inp.seed),
    }
    request.output_dir.mkdir(parents=True, exist_ok=True)
    path = request.output_dir / "predicted.h5ad"
    out.write_h5ad(path)

    # inline summary: mean shift of each perturbation vs the predicted controls of the same cell type
    top_k = int(request.param("top_k", 10))
    max_perts = int(request.param("max_summary_perts", 20))
    labels = var.index.to_numpy()
    counts = pd.Series(inp.pert_names).value_counts()
    summary: list[dict[str, Any]] = []
    truncated = False
    for g in sorted(set(inp.group_labels)):
        in_group = inp.group_labels == g
        ctl = in_group & (inp.pert_names == inp.control_pert)
        if not ctl.any():
            continue
        baseline = X[ctl].mean(axis=0)
        for p in sorted(set(inp.pert_names[in_group]) - {inp.control_pert}):
            if len(summary) >= max_perts:
                truncated = True
                break
            rows = in_group & (inp.pert_names == p)
            mean = X[rows].mean(axis=0)
            entry: dict[str, Any] = {
                "perturbation": p, "n_cells": int(rows.sum()), "virtual": bool(inp.is_virtual[rows].all()),
                "mean_abs_delta": round(float(np.abs(mean - baseline).mean()), 5),
            }
            if g != "__all__":
                entry["cell_type"] = g
            if x_space == "gene":
                entry.update(top_changes(mean, baseline, labels, k=top_k))
                if p in var.index:
                    entry["target_gene_delta"] = round(float(mean[var.index.get_loc(p)] - baseline[var.index.get_loc(p)]), 4)
            summary.append(entry)

    return InferenceResult(
        outputs={
            "n_cells": n,
            "n_input_cells": int(inp.adata.n_obs),
            "n_control_cells": int((inp.pert_names == inp.control_pert).sum()),
            "n_virtual_cells": int(inp.is_virtual.sum()),
            "n_perturbations": int((counts.index != inp.control_pert).sum()),
            "prediction_space": x_space,
            "prediction_shape": [int(X.shape[0]), int(X.shape[1])],
            "delta_vs_predicted_control": summary,
            "summary_truncated": truncated,
        },
        artifacts=[Artifact(
            name="predicted_h5ad", path=str(path), format="h5ad", shape=[int(X.shape[0]), int(X.shape[1])],
            description=(
                f"X = predicted {'log1p expression of the checkpoint HVGs (var_names = genes)' if x_space == 'gene' else 'state'}; "
                f"obsm['{inp.embed_key}'] = predicted {inp.embed_key}; obs = input obs + state_virtual, state_is_control"
            ),
        )],
        metadata={**metadata, "pert_col": inp.pert_col, "control_pert": inp.control_pert, "embed_key": inp.embed_key,
                  "cell_set_len": inp.cell_set_len, "seed": inp.seed, **inp.notes},
    )
