"""Request -> AnnData restricted to genes in the Tahoe-x1 vocabulary."""
from __future__ import annotations

from typing import Any

from fm_serve.adaptors import InferenceRequest, InvalidInput
from fm_serve.adaptors.io import looks_like_raw_counts, read_h5ad


def prepare_adata(request: InferenceRequest, vocab: Any):
    """Return (adata, info). ``adata.var['id_in_vocab']`` holds vocabulary ids.

    Tahoe-x1 is keyed by Ensembl gene id and bins raw counts itself, so the
    input must be unnormalised counts.
    """
    adata = read_h5ad(request.require_input("h5ad_path"))
    column = request.param("gene_id_column", "ensembl_id")
    if column in adata.var.columns:
        gene_ids = adata.var[column].astype(str)
    elif adata.var_names.str.startswith("ENS").mean() > 0.5:
        gene_ids = adata.var_names.to_series().astype(str)
        column = "<var index>"
    else:
        raise InvalidInput(
            f"Tahoe-x1 needs Ensembl gene ids: var column '{column}' not found and the var index does not look "
            f"like Ensembl ids (e.g. {list(adata.var_names[:3])}). Set params.gene_id_column."
        )
    gene_ids = gene_ids.str.replace(r"\.\d+$", "", regex=True)  # drop version suffix
    adata.var["id_in_vocab"] = [vocab[g] if g in vocab else -1 for g in gene_ids]
    keep = (adata.var["id_in_vocab"] >= 0).to_numpy()
    if keep.sum() == 0:
        raise InvalidInput(f"none of the {adata.n_vars} genes in '{column}' are in the Tahoe-x1 vocabulary")
    n_total = adata.n_vars
    adata = adata[:, keep].copy()

    if not request.param("skip_counts_check", False) and not looks_like_raw_counts(adata.X):
        raise InvalidInput(
            "adata.X does not look like raw counts (non-integer or negative values). Tahoe-x1 bins raw counts; "
            "pass unnormalised counts, or set params.skip_counts_check=true to override."
        )
    return adata, {"gene_id_column": column, "n_genes_input": n_total, "n_genes_in_vocab": int(keep.sum())}
