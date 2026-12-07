"""Request -> model inputs for State (SE: embed, ST: predict_perturbation).

Everything that can be wrong with a request is turned into InvalidInput here,
before the model is touched.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from fm_serve.adaptors import InferenceRequest, InvalidInput
from fm_serve.adaptors.io import looks_like_raw_counts, read_h5ad


# -- small param helpers (CLI params may arrive as strings) -------------------
def as_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


def as_int(value: Any, name: str, default: int | None = None, minimum: int = 1) -> int | None:
    if value is None:
        return default
    try:
        out = int(value)
    except (TypeError, ValueError):
        raise InvalidInput(f"params.{name} must be an integer, got {value!r}") from None
    if out < minimum:
        raise InvalidInput(f"params.{name} must be >= {minimum}, got {out}")
    return out


def as_list(value: Any, name: str) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [v.strip() for v in value.split(",") if v.strip()]
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value]
    raise InvalidInput(f"params.{name} must be a list of strings or a comma-separated string")


def h5ad_path(request: InferenceRequest) -> Path:
    path = Path(str(request.require_input("h5ad_path")))
    if not path.is_absolute():
        raise InvalidInput(f"inputs.h5ad_path must be an absolute path, got '{path}'")
    if not path.is_file():
        raise InvalidInput(f"inputs.h5ad_path '{path}' does not exist (or is not visible inside the sandbox)")
    return path


# -- State Embedding ----------------------------------------------------------
def prepare_embed(request: InferenceRequest, protein_genes: set[str]) -> dict[str, Any]:
    """Cheap checks on the file (backed read); the State API reads it itself."""
    import anndata as ad
    import h5py

    path = h5ad_path(request)
    try:
        with h5py.File(path, "r") as h5f:
            has_x = "X" in h5f
        adata = ad.read_h5ad(path, backed="r")
    except Exception as exc:
        raise InvalidInput(f"cannot read h5ad '{path}': {type(exc).__name__}: {exc}") from exc
    try:
        if not has_x:
            raise InvalidInput(f"'{path}' has no .X; State Embedding reads expression (counts or log1p) from .X")
        if adata.n_obs == 0 or adata.n_vars == 0:
            raise InvalidInput(f"'{path}' is empty: {adata.n_obs} cells x {adata.n_vars} genes")
        obs_names = [str(x) for x in adata.obs_names]
        # same rule as state's Inference._auto_detect_gene_column, used here only to fail early
        best, best_col = len(protein_genes.intersection(map(str, adata.var_names))), "var index"
        for col in adata.var.columns:
            n = len(protein_genes.intersection(adata.var[col].dropna().astype(str)))
            if n > best:
                best, best_col = n, f"var['{col}']"
        n_vars = int(adata.n_vars)
        example = [str(x) for x in adata.var_names[:5]]
    finally:
        if getattr(adata, "file", None) is not None:
            adata.file.close()
    if best < min(200, max(1, n_vars // 2)):
        raise InvalidInput(
            f"'{path}': only {best} of {n_vars} genes match the model's gene symbols (best source: {best_col}; "
            f"var index looks like {example}). State Embedding needs human gene symbols (e.g. 'GAPDH') in the var "
            "index or in a var column."
        )
    embed_key = str(request.param("embed_key", "X_state"))
    return {
        "path": str(path),
        "obs_names": obs_names,
        "n_vars": n_vars,
        "genes_matched": best,
        "gene_source": best_col,
        "batch_size": as_int(request.param("batch_size"), "batch_size", 32),
        "write_h5ad": as_bool(request.param("write_h5ad"), False),
        "embed_key": embed_key,
        "seed": as_int(request.param("seed"), "seed", 0, minimum=0),
    }


# -- State Transition ---------------------------------------------------------
@dataclass
class STInputs:
    adata: Any  # the input AnnData (not expanded)
    features: Any  # [n_input_cells, input_dim] float32
    src_idx: Any  # [N] row of `adata` each simulated cell takes obs/batch from
    obs_names: list[str]
    pert_names: Any  # [N] str
    is_virtual: Any  # [N] bool
    group_labels: Any  # [N] str
    batch_indices: Any | None  # [N] int64
    ctrl_pools: dict[str, Any]  # group -> rows of `adata` usable as controls
    pert_col: str
    control_pert: str
    embed_key: str
    cell_set_len: int
    seed: int
    notes: dict[str, Any] = field(default_factory=dict)


def _hvg_from_x(adata, gene_names: Sequence[str], path: Path):
    """obsm['X_hvg'] for ST-HVG checkpoints: log1p(10k-normalised) expression in training gene order."""
    import numpy as np
    import scipy.sparse as sp

    lookup = {str(g): i for i, g in enumerate(adata.var_names)}
    cols = [lookup.get(str(g), -1) for g in gene_names]
    present = sum(c >= 0 for c in cols)
    if present < 0.8 * len(cols):
        missing = [str(g) for g, c in zip(gene_names, cols) if c < 0][:8]
        raise InvalidInput(
            f"'{path}': obsm['X_hvg'] is missing and it cannot be built from .X: only {present} of the "
            f"checkpoint's {len(cols)} HVGs are in var_names (missing e.g. {missing}). Provide obsm['X_hvg'] "
            "(log1p of 10k-normalised counts, genes in the checkpoint's order) or an .X with gene-symbol var_names."
        )
    X = adata.X
    raw = looks_like_raw_counts(X)
    X = sp.csr_matrix(X, dtype=np.float32) if sp.issparse(X) else np.asarray(X, dtype=np.float32)
    if raw:
        totals = np.asarray(X.sum(axis=1)).ravel()
        scale = (1e4 / np.where(totals > 0, totals, 1.0)).astype(np.float32)
        X = sp.diags(scale) @ X if sp.issparse(X) else X * scale[:, None]
    idx = np.array([c for c in cols if c >= 0])
    sub = X[:, idx]
    sub = sub.toarray() if sp.issparse(sub) else np.asarray(sub)
    if raw:
        sub = np.log1p(sub)
    out = np.zeros((adata.n_obs, len(cols)), dtype=np.float32)
    out[:, np.array([j for j, c in enumerate(cols) if c >= 0])] = sub
    return out, {
        "x_hvg_source": "built from .X: " + ("normalize_total(1e4) + log1p" if raw else ".X taken as already log1p-normalised"),
        "x_hvg_genes_found": present,
    }


def prepare_st(request: InferenceRequest, st: Any) -> STInputs:
    """`st` is adapter.STAssets (config defaults, maps, dims)."""
    import numpy as np

    path = h5ad_path(request)
    pert_col = str(request.param("pert_col", st.pert_col))
    control_pert = str(request.param("control_pert", st.control_pert))
    embed_key = str(request.param("embed_key", st.embed_key))
    seed = as_int(request.param("seed"), "seed", 42, minimum=0)
    cell_set_len = as_int(request.param("max_set_len"), "max_set_len", st.cell_set_len)
    notes: dict[str, Any] = {}

    adata = read_h5ad(path)
    if pert_col not in adata.obs.columns:
        raise InvalidInput(
            f"'{path}': obs column '{pert_col}' (perturbation label per cell) is required; have "
            f"{list(adata.obs.columns)[:20]}. Rename your column or pass params.pert_col."
        )
    perts_in = adata.obs[pert_col].astype(str).to_numpy()
    ctl_mask_in = perts_in == control_pert
    if not ctl_mask_in.any():
        top = [str(k) for k in adata.obs[pert_col].astype(str).value_counts().index[:8]]
        raise InvalidInput(
            f"'{path}': no control cells: obs['{pert_col}'] never equals '{control_pert}' (labels seen: {top}). "
            "State Transition predicts from control cells; include them, or pass params.control_pert."
        )

    # model inputs
    if embed_key in adata.obsm:
        features = np.asarray(adata.obsm[embed_key], dtype=np.float32)
    elif embed_key == "X_hvg" and st.gene_names is not None and len(st.gene_names) == st.input_dim:
        features, info = _hvg_from_x(adata, st.gene_names, path)
        notes.update(info)
    elif embed_key == "X_state":
        raise InvalidInput(
            f"'{path}': obsm['X_state'] is required by this variant (State Transition on State Embeddings). "
            "First run task 'embed' on the default variant (se-600m) with params.write_h5ad=true and pass the "
            "returned 'embedded_h5ad' artifact as h5ad_path."
        )
    else:
        raise InvalidInput(f"'{path}': obsm['{embed_key}'] not found; have obsm keys {list(adata.obsm.keys())}")
    if features.ndim != 2 or features.shape[1] != st.input_dim:
        raise InvalidInput(
            f"'{path}': obsm['{embed_key}'] has shape {list(features.shape)} but the checkpoint expects "
            f"{st.input_dim} features per cell"
            + (" (SE-600M embeddings: 2048 + 10 dataset dims)." if embed_key == "X_state" else ".")
        )
    if not np.isfinite(features).all():
        raise InvalidInput(f"'{path}': obsm['{embed_key}'] contains NaN/inf")

    # batch covariate
    batch_col = request.param("batch_col", st.batch_col)
    batch_idx_in = None
    if st.uses_batch_encoder:
        if batch_col is None or batch_col not in adata.obs.columns:
            raise InvalidInput(
                f"'{path}': obs column '{batch_col}' (batch covariate of the checkpoint) is required; have "
                f"{list(adata.obs.columns)[:20]}. Pass params.batch_col, or add the column "
                f"(known labels e.g. {st.batch_examples}; unknown labels fall back to the first training batch)."
            )
        labels = adata.obs[batch_col].astype(str).to_numpy()
        batch_idx_in = np.array([st.batch_to_idx.get(lab, -1) for lab in labels], dtype=np.int64)
        unknown = int((batch_idx_in < 0).sum())
        if unknown:
            notes["unknown_batch_labels"] = {
                "cells": unknown,
                "examples": sorted({str(l) for l in labels[batch_idx_in < 0]})[:5],
                "action": "mapped to batch index 0 (as the State CLI does)",
            }
            batch_idx_in[batch_idx_in < 0] = 0

    # cell-type grouping (controls are sampled within a group)
    celltype_col = request.param("celltype_col", st.celltype_col)
    if celltype_col is not None and celltype_col in adata.obs.columns:
        groups_in = adata.obs[celltype_col].astype(str).to_numpy()
    else:
        if request.params.get("celltype_col") is not None:
            raise InvalidInput(f"'{path}': params.celltype_col='{celltype_col}' is not an obs column; have {list(adata.obs.columns)[:20]}")
        groups_in = np.array(["__all__"] * adata.n_obs)
        notes["celltype_grouping"] = f"obs['{celltype_col}'] not found; all cells treated as one cell type"

    # virtual cells: clone controls for perturbations that are not in the data
    wanted = as_list(request.param("perturbations"), "perturbations")
    if as_bool(request.param("all_perts"), False):
        wanted = wanted + [p for p in st.pert_names if p not in set(wanted)]
    n_virtual = as_int(request.param("virtual_cells_per_pert"), "virtual_cells_per_pert", 64)
    src_idx = [np.arange(adata.n_obs)]
    pert_names = [perts_in]
    obs_names = [str(x) for x in adata.obs_names]
    observed = set(perts_in)
    virtual_perts = [p for p in dict.fromkeys(wanted) if p not in observed and p != control_pert]
    if virtual_perts:
        rng = np.random.RandomState(seed)
        ctl_rows = np.where(ctl_mask_in)[0]
        template = np.sort(rng.choice(ctl_rows, size=n_virtual, replace=False)) if len(ctl_rows) > n_virtual else ctl_rows
        for p in virtual_perts:
            src_idx.append(template)
            pert_names.append(np.array([p] * len(template), dtype=object))
            obs_names.extend(f"{adata.obs_names[i]}__virt_{p}" for i in template)
        notes["virtual"] = {"perturbations": len(virtual_perts), "cells_per_perturbation": int(len(template))}
    src_idx = np.concatenate(src_idx)
    pert_names = np.concatenate(pert_names).astype(str)
    is_virtual = np.arange(len(src_idx)) >= adata.n_obs

    unknown_perts = sorted({str(p) for p in pert_names} - set(st.pert_to_key))
    if unknown_perts:
        if not as_bool(request.param("allow_unknown_perts"), False):
            raise InvalidInput(
                f"{len(unknown_perts)} perturbation label(s) are unknown to this checkpoint: {unknown_perts[:10]}"
                f"{' ...' if len(unknown_perts) > 10 else ''}. It knows {len(st.pert_names)} perturbations "
                f"(e.g. {st.pert_names[:5]}; control '{st.control_pert}'). Fix obs['{pert_col}'] / params.perturbations, "
                "drop those cells, or pass params.allow_unknown_perts=true to simulate them with the control vector."
            )
        notes["unknown_perturbations"] = {"n": len(unknown_perts), "examples": unknown_perts[:10],
                                          "action": "simulated with the control perturbation vector"}

    ctrl_pools: dict[str, Any] = {}
    all_ctl = np.where(ctl_mask_in)[0]
    for g in np.unique(groups_in):
        pool = np.where((groups_in == g) & ctl_mask_in)[0]
        if len(pool) == 0:
            notes.setdefault("groups_without_controls", []).append(str(g))
            pool = all_ctl  # CLI behaviour: fall back to controls of all groups
        ctrl_pools[str(g)] = pool

    return STInputs(
        adata=adata,
        features=features,
        src_idx=src_idx,
        obs_names=obs_names,
        pert_names=pert_names,
        is_virtual=is_virtual,
        group_labels=groups_in[src_idx],
        batch_indices=None if batch_idx_in is None else batch_idx_in[src_idx],
        ctrl_pools=ctrl_pools,
        pert_col=pert_col,
        control_pert=control_pert,
        embed_key=embed_key,
        cell_set_len=cell_set_len,
        seed=seed,
        notes=notes,
    )


def offline_env() -> None:
    """Nothing is fetched at load time; make libraries fail fast instead of phoning home."""
    for key, value in {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "WANDB_MODE": "disabled"}.items():
        os.environ.setdefault(key, value)
