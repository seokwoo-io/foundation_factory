"""TxPert request parsing and the reference data derived from the bundled K562 dataset."""
from __future__ import annotations

import difflib
import json
from pathlib import Path
from typing import Any

from fm_serve.adaptors import AdapterError, InvalidInput

CONTROL_LABEL = "ctrl"  # gspp.constants.CONTROL_LABEL
REFERENCE_VERSION = 1


def find_one(root: Path, pattern: str) -> Path:
    """Locate a file inside an extracted weight directory (archives add their own top folder)."""
    root = Path(root)
    if root.is_file():
        return root
    hits = sorted(root.rglob(pattern))
    if not hits:
        raise AdapterError(f"'{pattern}' not found under {root}; run `fm-serve download txpert`")
    return hits[0]


def parse_perturbations(inputs: dict[str, Any], pert2id: dict[str, int], max_perturbations: int) -> list[dict[str, Any]]:
    """``inputs.perturbations`` -> [{label, genes, pert_idxs}].

    Each item is a gene symbol, "A+B", or a list of symbols. A single gene is sent to the
    model as [gene, ctrl], exactly like the "GENE+ctrl" conditions it was trained on.
    """
    raw = inputs.get("perturbations")
    if raw is None:
        raise InvalidInput("inputs.perturbations is required: a list of gene symbols, e.g. [\"SMG5\", \"RPL3\"]")
    if isinstance(raw, str):
        raw = [p for p in raw.replace(";", ",").split(",") if p.strip()]
    if not isinstance(raw, (list, tuple)) or not raw:
        raise InvalidInput("inputs.perturbations must be a non-empty list of gene symbols (or lists of symbols for combinations)")
    if len(raw) > max_perturbations:
        raise InvalidInput(f"{len(raw)} perturbations requested; at most {max_perturbations} per request")

    lower = None
    parsed, unknown = [], []
    for item in raw:
        if isinstance(item, str):
            genes = [g.strip() for g in item.split("+")]
        elif isinstance(item, (list, tuple)) and item and all(isinstance(g, str) for g in item):
            genes = [g.strip() for g in item]
        else:
            raise InvalidInput(f"perturbation {item!r} must be a gene symbol or a non-empty list of gene symbols")
        genes = [g for g in genes if g and g != CONTROL_LABEL]
        if not genes:
            raise InvalidInput(f"perturbation {item!r} names no gene ('ctrl' alone is the control state, not a perturbation)")
        if len(set(genes)) != len(genes):
            raise InvalidInput(f"perturbation {item!r} repeats a gene")
        for g in genes:
            if g not in pert2id and g not in unknown:
                unknown.append(g)
        if not unknown:
            idxs = [pert2id[g] for g in genes]
            if len(genes) == 1:
                idxs.append(pert2id[CONTROL_LABEL])
            parsed.append({"label": "+".join(genes), "genes": genes, "pert_idxs": idxs})

    if unknown:
        if lower is None:
            lower = {k.lower(): k for k in pert2id if k != CONTROL_LABEL}
        hints = []
        for g in unknown[:20]:
            close = [lower[g.lower()]] if g.lower() in lower else difflib.get_close_matches(g, list(lower.values()), n=3, cutoff=0.8)
            hints.append(f"{g}" + (f" (did you mean {', '.join(close)}?)" if close else ""))
        more = f" and {len(unknown) - 20} more" if len(unknown) > 20 else ""
        raise InvalidInput(
            f"{len(unknown)} gene(s) are not in TxPert's perturbation vocabulary ({len(pert2id) - 1} HGNC symbols, "
            f"case-sensitive): {'; '.join(hints)}{more}. Use task 'list_perturbations' for the valid set."
        )
    return parsed


def load_reference(h5ad_path: Path, splits_path: Path, pert2id: dict[str, int], work_dir: Path) -> dict[str, Any]:
    """Compact reference derived from the 2.8 GB ``de_adata_test.h5ad``; cached in ``work_dir``.

    genes            gene symbols, in model output order
    batches          experimental batches (gem groups) with K562 control cells
    control_batch    n_batches x n_genes: mean control profile per batch. These are the model
                     inputs upstream uses (datamodule match_cntr=true, avg_cntr=true).
    measured         genes whose knockdown was measured in the dataset
    observed_delta   n_measured x n_genes: mean over perturbed cells of (cell - mean control of its batch)
    split            gene -> train | val | test (released unseen-perturbation split)
    """
    import numpy as np

    stat = h5ad_path.stat()
    stamp = {"version": REFERENCE_VERSION, "h5ad": str(h5ad_path), "size": stat.st_size, "mtime": int(stat.st_mtime)}
    npz, meta = work_dir / "reference.npz", work_dir / "reference.json"
    if npz.is_file() and meta.is_file():
        try:
            info = json.loads(meta.read_text())
            if info.get("stamp") == stamp:
                arrays = np.load(npz)
                return {**info, "control_batch": arrays["control_batch"], "observed_delta": arrays["observed_delta"],
                        "cached": True}
        except Exception:  # unreadable cache: rebuild
            pass

    import anndata as ad
    import joblib
    import scipy.sparse as sp

    adata = ad.read_h5ad(h5ad_path)
    obs = adata.obs
    X = sp.csr_matrix(adata.X)
    is_control = obs["control"].astype(int).to_numpy() == 1
    batch = obs["batch"].astype(str).to_numpy()
    batches = sorted(set(batch[is_control]), key=lambda b: (len(b), b))
    batch_pos = {b: i for i, b in enumerate(batches)}

    def group_mean(rows, codes, n_groups):
        m = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (codes, rows)), shape=(n_groups, X.shape[0]))
        counts = np.asarray(m.sum(1)).ravel()
        return np.asarray((m @ X).todense(), dtype=np.float64) / np.maximum(counts, 1)[:, None], counts

    ctrl_rows = np.flatnonzero(is_control)
    control_batch, _ = group_mean(ctrl_rows, np.array([batch_pos[b] for b in batch[ctrl_rows]]), len(batches))

    # perturbed cells: "GENE+ctrl" conditions whose gene is in the vocabulary and whose batch has controls
    cond = obs["condition"].astype(str).to_numpy()
    gene_of = {c: [g for g in c.split("+") if g != CONTROL_LABEL] for c in set(cond[~is_control])}
    measured = sorted(g[0] for g in gene_of.values() if len(g) == 1 and g[0] in pert2id)
    gene_pos = {g: i for i, g in enumerate(measured)}
    rows, codes = [], []
    for r in np.flatnonzero(~is_control):
        g = gene_of[cond[r]]
        if len(g) == 1 and g[0] in gene_pos and batch[r] in batch_pos:
            rows.append(r)
            codes.append(gene_pos[g[0]])
    rows, codes = np.array(rows), np.array(codes)
    pert_mean, n_cells = group_mean(rows, codes, len(measured))
    # matched control: average of the batch control means, weighted by the condition's cells per batch
    w = sp.csr_matrix((np.ones(len(rows)), (codes, [batch_pos[b] for b in batch[rows]])),
                      shape=(len(measured), len(batches))).toarray()
    matched = (w / np.maximum(w.sum(1, keepdims=True), 1)) @ control_batch
    observed_delta = (pert_mean - matched).astype(np.float32)

    split = {}
    for name, conditions in joblib.load(splits_path).items():
        for c in conditions:
            g = [x for x in str(c).split("+") if x != CONTROL_LABEL]
            if len(g) == 1:
                split[g[0]] = str(name)

    info = {
        "stamp": stamp,
        "genes": [str(g) for g in adata.var_names],
        "batches": batches,
        "measured": measured,
        "n_cells": {g: int(n) for g, n in zip(measured, n_cells)},
        "n_control_cells": int(is_control.sum()),
        "split": split,
    }
    control_batch = control_batch.astype(np.float32)
    work_dir.mkdir(parents=True, exist_ok=True)
    tmp = work_dir / "reference.tmp.npz"
    np.savez(tmp, control_batch=control_batch, observed_delta=observed_delta)
    tmp.replace(npz)
    meta.write_text(json.dumps(info))
    return {**info, "control_batch": control_batch, "observed_delta": observed_delta, "cached": False}
