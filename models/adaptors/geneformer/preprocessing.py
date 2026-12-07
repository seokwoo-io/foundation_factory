"""Request -> rank-value encoded (tokenized) cells."""
from __future__ import annotations

import shutil
from typing import Any

import numpy as np

from fm_serve.adaptors import InferenceRequest, InvalidInput
from fm_serve.adaptors.io import looks_like_raw_counts, read_h5ad

# obs column that carries each cell's input position through tokenization,
# which drops cells with no detected vocabulary genes and may reorder
ORDER_KEY = "fm_cell_index"


def tokenize(request: InferenceRequest, tokenizer: Any):
    """Return (datasets.Dataset, obs_names, info).

    Geneformer needs raw counts, Ensembl gene ids in ``var['ensembl_id']`` and
    total counts per cell in ``obs['n_counts']``.
    """
    from datasets import load_from_disk

    adata = read_h5ad(request.require_input("h5ad_path"))
    column = request.param("gene_id_column", "ensembl_id")
    if column in adata.var.columns:
        adata.var["ensembl_id"] = adata.var[column].astype(str)
    elif adata.var_names.str.startswith("ENS").mean() > 0.5:
        adata.var["ensembl_id"] = adata.var_names.astype(str)
        column = "<var index>"
    else:
        raise InvalidInput(
            f"Geneformer needs Ensembl gene ids: var column '{column}' not found and the var index does not "
            f"look like Ensembl ids (e.g. {list(adata.var_names[:3])}). Set params.gene_id_column."
        )
    adata.var["ensembl_id"] = adata.var["ensembl_id"].str.replace(r"\.\d+$", "", regex=True)
    if not request.param("skip_counts_check", False) and not looks_like_raw_counts(adata.X):
        raise InvalidInput(
            "adata.X does not look like raw counts (non-integer or negative values). Geneformer ranks genes "
            "from raw counts; pass unnormalised counts, or set params.skip_counts_check=true to override."
        )
    computed_n_counts = "n_counts" not in adata.obs.columns
    if computed_n_counts:
        adata.obs["n_counts"] = np.asarray(adata.X.sum(axis=1)).ravel()
    adata.obs[ORDER_KEY] = np.arange(adata.n_obs)
    obs_names = list(adata.obs_names)

    work = request.output_dir / "_tokenize"
    shutil.rmtree(work, ignore_errors=True)
    (work / "in").mkdir(parents=True)
    try:
        # the tokenizer reads a directory of files
        adata.write_h5ad(work / "in" / "cells.h5ad")
        tokenizer.tokenize_data(work / "in", work, "cells", file_format="h5ad")
        dataset = load_from_disk(str(work / "cells.dataset")).with_format(None)
        dataset = dataset.map(lambda x: x, keep_in_memory=True)  # detach from the files we delete below
    finally:
        shutil.rmtree(work, ignore_errors=True)
    if len(dataset) == 0:
        raise InvalidInput("no cell has genes in the Geneformer vocabulary; check the Ensembl ids")
    return dataset, obs_names, {
        "gene_id_column": column,
        "n_counts_computed_from_X": computed_n_counts,
        "n_cells_input": len(obs_names),
        "n_cells_tokenized": len(dataset),
    }
