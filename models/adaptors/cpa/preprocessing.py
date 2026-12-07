"""Request -> CPA model inputs.

CPA (Combo Sci-Plex checkpoint) identifies a perturbation as up to two drugs, each with a
dose on the dataset's ``log_dose`` scale. Everything a request names is resolved here
against the vocabulary the checkpoint was trained with; anything unknown is InvalidInput.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from fm_serve.adaptors import InvalidInput
from fm_serve.adaptors.io import looks_like_raw_counts, read_h5ad

PAD = "<PAD>"


@dataclass
class Vocabulary:
    """What the checkpoint and its training dataset know about."""

    pert_encoder: dict[str, int]  # drug id -> embedding index ("<PAD>" = 0)
    control: str  # control drug id (CHEMBL504, vehicle)
    control_dose: float  # dose value control cells carry in the dataset (1.0)
    default_dose: float  # the single dose every treated cell carries (3.0)
    max_comb_len: int
    drug_names: dict[str, str] = field(default_factory=dict)  # drug id -> human name
    # canonical condition (sorted drug ids joined by '+') -> {"condition_ID", "split", "n_cells", ...}
    conditions: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def drugs(self) -> list[str]:
        return [d for d in self.pert_encoder if d != PAD]

    def alias_map(self) -> dict[str, str]:
        out = {d.lower(): d for d in self.drugs}
        for drug, name in self.drug_names.items():
            out.setdefault(name.lower(), drug)
            # "Panobinostat (LBH589)" also answers to "panobinostat" and "lbh589"
            head = name.split("(")[0].strip().lower()
            if head:
                out.setdefault(head, drug)
            if "(" in name and name.rstrip().endswith(")"):
                out.setdefault(name[name.index("(") + 1:].rstrip(") ").lower(), drug)
        out.setdefault("control", self.control)
        out.setdefault("vehicle", self.control)
        return out

    def describe_drugs(self) -> str:
        return ", ".join(
            f"{d} ({self.drug_names[d]})" if self.drug_names.get(d) else d for d in self.drugs
        )


@dataclass
class Perturbation:
    label: str  # row label in the output matrix
    drugs: list[str]  # canonical drug ids, sorted by embedding index
    doses: list[float]  # paired with ``drugs``
    pert_idx: list[int]  # padded to max_comb_len
    pert_doses: list[float]  # padded to max_comb_len
    status: str  # train | valid | ood | unseen_combination | control
    dose_in_training_range: bool = True


def canonical(drugs: Sequence[str]) -> str:
    return "+".join(sorted(drugs))


def _split_plus(value: Any, what: str, i: int) -> list[str]:
    if isinstance(value, (list, tuple)):
        return [str(v).strip() for v in value]
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return [str(value)]
    if isinstance(value, str):
        return [p.strip() for p in value.split("+")]
    raise InvalidInput(f"inputs.perturbations[{i}].{what} must be a list or a '+'-joined string, got {value!r}")


def parse_perturbations(raw: Any, vocab: Vocabulary) -> list[Perturbation]:
    """Accepted item forms (mixable in one list):

    - ``{"drugs": ["CHEMBL483254", "CHEMBL383824"], "doses": [3.0, 3.0]}`` (doses optional)
    - ``{"condition_ID": "CHEMBL483254+CHEMBL383824", "log_dose": "3.0+3.0"}`` (dataset strings)
    - ``"CHEMBL483254+CHEMBL383824"`` or a single drug; drug names are accepted for ids.
    """
    if isinstance(raw, (str, dict)):
        raw = [raw]
    if not isinstance(raw, list) or not raw:
        raise InvalidInput(
            "inputs.perturbations must be a non-empty list, e.g. "
            '[{"drugs": ["CHEMBL483254", "CHEMBL383824"], "doses": [3.0, 3.0]}] or ["CHEMBL483254+CHEMBL383824"]'
        )
    aliases = vocab.alias_map()
    out: list[Perturbation] = []
    seen_labels: set[str] = set()
    for i, item in enumerate(raw):
        if isinstance(item, str):
            names, doses_raw = _split_plus(item, "drugs", i), None
        elif isinstance(item, dict):
            unknown_keys = set(item) - {"drugs", "doses", "condition_ID", "log_dose", "label"}
            if unknown_keys:
                raise InvalidInput(
                    f"inputs.perturbations[{i}] has unknown keys {sorted(unknown_keys)}; "
                    "use 'drugs' + optional 'doses' (or 'condition_ID' + optional 'log_dose'), optional 'label'"
                )
            drugs_raw = item.get("drugs", item.get("condition_ID"))
            if drugs_raw is None:
                raise InvalidInput(f"inputs.perturbations[{i}] needs 'drugs' (list of drug ids) or 'condition_ID'")
            names = _split_plus(drugs_raw, "drugs", i)
            doses_raw = item.get("doses", item.get("log_dose"))
        else:
            raise InvalidInput(f"inputs.perturbations[{i}] must be a string or an object, got {type(item).__name__}")

        names = [n for n in names if n]
        if not names:
            raise InvalidInput(f"inputs.perturbations[{i}] names no drug")
        resolved, unknown = [], []
        for n in names:
            drug = aliases.get(n.lower())
            (resolved if drug else unknown).append(drug or n)
        if unknown:
            raise InvalidInput(
                f"inputs.perturbations[{i}]: unknown drug(s) {unknown}. This checkpoint only knows the "
                f"{len(vocab.drugs) - 1} Combo Sci-Plex drugs and the vehicle control: {vocab.describe_drugs()}. "
                "Run task 'list_perturbations' for the measured combinations."
            )
        if len(set(resolved)) != len(resolved):
            raise InvalidInput(f"inputs.perturbations[{i}]: drug listed twice: {names}")
        if len(resolved) > vocab.max_comb_len:
            raise InvalidInput(
                f"inputs.perturbations[{i}]: {len(resolved)} drugs, but the model combines at most {vocab.max_comb_len}"
            )
        if vocab.control in resolved and len(resolved) > 1:
            raise InvalidInput(
                f"inputs.perturbations[{i}]: the control {vocab.control} cannot be combined with another drug; "
                "name the drug alone for a single-drug prediction"
            )

        if doses_raw is None:
            doses = [vocab.control_dose if d == vocab.control else vocab.default_dose for d in resolved]
        else:
            parts = _split_plus(doses_raw, "doses", i)
            try:
                doses = [float(p) for p in parts]
            except ValueError:
                raise InvalidInput(f"inputs.perturbations[{i}].doses must be numbers, got {doses_raw!r}") from None
            if len(doses) == 1 and len(resolved) > 1:
                doses = doses * len(resolved)
            if len(doses) != len(resolved):
                raise InvalidInput(
                    f"inputs.perturbations[{i}]: {len(resolved)} drugs but {len(doses)} doses; give one dose per drug"
                )
            if any(not (d == d) or d < 0 or d == float("inf") for d in doses):
                raise InvalidInput(f"inputs.perturbations[{i}].doses must be finite and >= 0, got {doses}")

        # setup_anndata orders a combination by embedding index; the model sums over drugs,
        # so order only matters for keeping each dose with its drug.
        pairs = sorted(zip(resolved, doses), key=lambda p: vocab.pert_encoder[p[0]])
        drugs = [p[0] for p in pairs]
        doses = [p[1] for p in pairs]
        pad = vocab.max_comb_len - len(drugs)
        in_range = all(
            d == (vocab.control_dose if drug == vocab.control else vocab.default_dose) for drug, d in pairs
        )
        if drugs == [vocab.control]:
            status = "control"
        else:
            status = vocab.conditions.get(canonical(drugs), {}).get("split", "unseen_combination")

        label = item.get("label") if isinstance(item, dict) else None
        if label is None:
            label = "+".join(drugs)
            if not in_range:
                label += "@" + "+".join(f"{d:g}" for d in doses)
        label = str(label)
        if label in seen_labels:
            raise InvalidInput(f"inputs.perturbations[{i}] duplicates '{label}'; remove it or give it a 'label'")
        seen_labels.add(label)
        out.append(Perturbation(
            label=label,
            drugs=drugs,
            doses=doses,
            pert_idx=[vocab.pert_encoder[d] for d in drugs] + [vocab.pert_encoder[PAD]] * pad,
            pert_doses=doses + [0.0] * pad,
            status=status,
            dose_in_training_range=in_range,
        ))
    return out


def int_param(request, name: str, default: int, minimum: int = 0, maximum: int | None = None) -> int:
    value = request.param(name, default)
    try:
        if isinstance(value, bool) or int(value) != float(value):
            raise ValueError
        value = int(value)
    except (TypeError, ValueError):
        raise InvalidInput(f"params.{name} must be an integer, got {value!r}") from None
    if value < minimum or (maximum is not None and value > maximum):
        raise InvalidInput(
            f"params.{name} must be >= {minimum}" + (f" and <= {maximum}" if maximum is not None else "")
            + f", got {value}"
        )
    return value


def load_user_counts(path: str, genes: Sequence[str], symbols: Sequence[str], max_missing_frac: float = 0.05):
    """Read the caller's cells and align them to the model's 5000 genes.

    Returns (csr counts n_cells x n_genes in model gene order, obs DataFrame, info dict).
    Raw counts are required: the NB model encodes log1p(counts) and decodes at each
    cell's library size. They are taken from ``layers['counts']`` when present, else ``X``.
    """
    import numpy as np
    import scipy.sparse as sp

    adata = read_h5ad(path)
    X = adata.layers["counts"] if "counts" in adata.layers else adata.X
    source = "layers['counts']" if "counts" in adata.layers else "X"
    if not looks_like_raw_counts(X):
        raise InvalidInput(
            f"'{path}': {source} is not raw counts (non-negative integers). CPA's NB model needs raw counts "
            "in layers['counts'] or X."
        )

    def lookup(names) -> dict[str, int]:
        out: dict[str, int] = {}
        for j, n in enumerate(names):
            n = str(n)
            out.setdefault(n.split(".")[0] if n.startswith("ENSG") else n, j)  # drop Ensembl version suffix
        return out

    by_name = lookup(adata.var_names)
    idx_id = np.array([by_name.get(g, -1) for g in genes])
    idx_sym = np.array([by_name.get(s, -1) for s in symbols])
    idx, matched_on = (idx_id, "ensembl_id") if (idx_id >= 0).sum() >= (idx_sym >= 0).sum() else (idx_sym, "symbol")
    n_missing = int((idx < 0).sum())
    if n_missing > max_missing_frac * len(genes):
        raise InvalidInput(
            f"'{path}': only {len(genes) - n_missing} of the model's {len(genes)} genes are in var_names "
            f"(matched on {matched_on}). var_names must be Ensembl gene ids (e.g. {genes[0]}) or symbols "
            f"(e.g. {symbols[0]}) covering at least {100 * (1 - max_missing_frac):.0f}% of the model genes."
        )
    Xc = sp.csc_matrix(X).astype(np.float32)
    if n_missing:  # missing genes read from an all-zero column
        Xc = sp.hstack([Xc, sp.csc_matrix((Xc.shape[0], 1), dtype=np.float32)]).tocsc()
        idx = np.where(idx < 0, Xc.shape[1] - 1, idx)
    aligned = Xc[:, idx].tocsr()
    lib = np.asarray(aligned.sum(axis=1)).ravel()
    if (lib <= 0).any():
        keep = lib > 0
        if not keep.any():
            raise InvalidInput(f"'{path}': no cell has counts in the model's genes")
        aligned = aligned[keep]
        obs = adata.obs.iloc[np.where(keep)[0]].copy()
    else:
        keep = None
        obs = adata.obs.copy()
    info = {
        "h5ad_path": str(path),
        "counts_from": source,
        "genes_matched_on": matched_on,
        "n_model_genes_missing": n_missing,
        "n_cells_dropped_zero_counts": 0 if keep is None else int((~keep).sum()),
    }
    return aligned, obs, info
