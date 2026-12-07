"""chemCPA request -> model inputs.

Three pieces:

* ``SciplexReference``  - what is kept in memory from the bundled sci-Plex h5ad:
  control cells (the basal population), the drug catalogue, and per-condition
  observed means / DEG lists used to score predictions when the condition was measured.
* ``RDKit2DFeaturizer`` - drug -> 194-d feature vector. Rows of the shipped embedding
  table are used verbatim; an unseen SMILES is featurised with descriptastorus RDKit2D
  and standardised with statistics recovered from that same table (see class docstring).
* ``parse_perturbations`` - validates ``inputs.perturbations`` and resolves every drug.
"""
from __future__ import annotations

import difflib
import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from fm_serve.adaptors import InvalidInput

DOSE_UNIT = "nM"
CONTROL_NAMES = {"control", "dmso", "vehicle"}
MAX_PERTURBATIONS = 2000


def canonicalize_smiles(smiles: str) -> str | None:
    """Same canonicalisation as chemCPA.helper.canonicalize_smiles (Chem.CanonSmiles); None if unparsable."""
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    try:
        return Chem.CanonSmiles(smiles)
    except Exception:
        return None


# --------------------------------------------------------------------------- dataset
@dataclass
class SciplexReference:
    genes: list[str]
    cell_lines: list[str]  # order == one-hot order used in training (sorted unique)
    drug_names_sorted: list[str]  # order == drug index used in training (includes 'control')
    drug_smiles: dict[str, str]  # drug name -> canonical SMILES
    drug_info: dict[str, dict[str, Any]]  # drug name -> {pathway, split}
    doses: list[float]  # treated doses present in the data (nM)
    control_x: np.ndarray  # n_ctrl x G float32
    control_cell_line: np.ndarray  # n_ctrl, str
    control_split: np.ndarray  # n_ctrl, str
    cond_index: dict[tuple[str, str, float], int]  # (cell_line, drug, dose) -> row of cond_mean
    cond_mean: np.ndarray  # n_cond x G float32, observed mean of treated cells
    cond_n: np.ndarray
    cond_split: list[str]
    cond_degs: list[np.ndarray]  # gene indices of the dataset's DEG list per condition
    degs_key: str
    split_key: str
    _lower_names: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._lower_names = {n.lower(): n for n in self.drug_names_sorted if n.lower() not in CONTROL_NAMES}

    @property
    def treatable_drugs(self) -> list[str]:
        return [n for n in self.drug_names_sorted if n.lower() not in CONTROL_NAMES]

    def match_name(self, text: str) -> str | None:
        return self._lower_names.get(text.strip().lower())

    def suggest(self, text: str, n: int = 5) -> list[str]:
        hits = difflib.get_close_matches(text.strip().lower(), list(self._lower_names), n=n, cutoff=0.6)
        return [self._lower_names[h] for h in hits]


def load_sciplex(h5ad_path: Path, data_params: dict[str, Any]) -> SciplexReference:
    """Read only what inference needs from the h5ad (X, obs, var names, the DEG dict)."""
    import h5py
    import pandas as pd
    import scipy.sparse as sp
    from anndata.experimental import read_elem

    pert_key = data_params["perturbation_key"]
    dose_key = data_params["dose_key"]
    cov_key = data_params["covariate_keys"]
    cov_key = cov_key[0] if isinstance(cov_key, (list, tuple)) else cov_key
    smiles_key = data_params["smiles_key"]
    split_key = data_params["split_key"]
    degs_key = data_params["degs_key"]
    cat_key = data_params["pert_category"]

    with h5py.File(h5ad_path, "r") as f:
        X = read_elem(f["X"])
        obs = read_elem(f["obs"])
        var = read_elem(f["var"])
        degs = read_elem(f["uns"][degs_key])
    X = sp.csr_matrix(X, dtype=np.float32)
    genes = [str(g) for g in var.index]
    gene_pos = {g: i for i, g in enumerate(genes)}

    drug = obs[pert_key].astype(str).to_numpy()
    cell = obs[cov_key].astype(str).to_numpy()
    dose = obs[dose_key].astype(float).to_numpy()
    split = obs[split_key].astype(str).to_numpy()
    is_ctrl = obs["control"].to_numpy().astype(int) == 1

    # identical to chemCPA.data.Dataset: drug index = position in the sorted unique names,
    # covariate one-hot = position in np.unique (sorted)
    drug_names_sorted = sorted(set(drug))
    cell_lines = [str(c) for c in np.unique(cell)]
    pairs = obs[[pert_key, smiles_key]].astype(str).drop_duplicates()
    drug_smiles: dict[str, str] = {}
    for name, smi in zip(pairs[pert_key], pairs[smiles_key]):
        canon = canonicalize_smiles(smi)
        if canon is None:
            raise RuntimeError(f"dataset SMILES of '{name}' cannot be parsed: {smi}")
        if drug_smiles.setdefault(name, canon) != canon:
            raise RuntimeError(f"drug '{name}' has more than one SMILES in the dataset")

    path_col = "pathway_level_1" if "pathway_level_1" in obs.columns else None
    drug_info: dict[str, dict[str, Any]] = {}
    frame = pd.DataFrame({"drug": drug, "split": split})
    if path_col:
        frame["pathway"] = obs[path_col].astype(str).to_numpy()
    for name, sub in frame.groupby("drug"):
        splits = sorted(set(sub["split"]))
        drug_info[str(name)] = {
            "pathway": sub["pathway"].iloc[0] if path_col else None,
            # 'ood' = at least one condition of this drug was held out from fine-tuning
            "splits": splits,
        }

    # observed mean per measured (cell line, drug, dose)
    treated = np.flatnonzero(~is_ctrl)
    keys = pd.DataFrame({"c": cell[treated], "d": drug[treated], "x": dose[treated]})
    codes, uniques = pd.factorize(pd.MultiIndex.from_frame(keys))
    n_cond = len(uniques)
    indicator = sp.csr_matrix((np.ones(len(treated), np.float32), (codes, np.arange(len(treated)))),
                              shape=(n_cond, len(treated)))
    counts = np.asarray(indicator.sum(1)).ravel()
    cond_mean = np.asarray((indicator @ X[treated]).todense(), dtype=np.float32) / counts[:, None]
    cats = obs[cat_key].astype(str).to_numpy()[treated]
    first = np.full(n_cond, -1)
    first[codes[::-1]] = np.arange(len(treated))[::-1]
    split_t = split[treated]
    cond_split, cond_degs = [], []
    split_frame = pd.DataFrame({"code": codes, "split": split_t}).groupby("code")["split"].agg(
        lambda s: s.value_counts().index[0])
    for i in range(n_cond):
        cond_split.append(str(split_frame.loc[i]))
        names = degs.get(cats[first[i]], [])
        cond_degs.append(np.array(sorted({gene_pos[g] for g in map(str, names) if g in gene_pos}), dtype=int))
    cond_index = {(str(c), str(d), float(x)): i for i, (c, d, x) in enumerate(uniques)}

    ctrl = np.flatnonzero(is_ctrl)
    return SciplexReference(
        genes=genes,
        cell_lines=cell_lines,
        drug_names_sorted=drug_names_sorted,
        drug_smiles=drug_smiles,
        drug_info=drug_info,
        doses=sorted({float(x) for x in dose[treated]}),
        control_x=np.asarray(X[ctrl].todense(), dtype=np.float32),
        control_cell_line=cell[ctrl],
        control_split=split[ctrl],
        cond_index=cond_index,
        cond_mean=cond_mean,
        cond_n=counts.astype(int),
        cond_split=cond_split,
        cond_degs=cond_degs,
        degs_key=degs_key,
        split_key=split_key,
    )


# --------------------------------------------------------------------------- drug features
class RDKit2DFeaturizer:
    """Drug features for the RDKit checkpoints.

    The checkpoints were trained on ``rdkit2D_embedding_lincs_trapnell.parquet``: descriptastorus
    ``RDKit2D`` (200 descriptors), NaN/inf -> 0, six constant columns dropped, then z-scored with
    the mean/std over the 17,869 LINCS + sci-Plex compounds (embeddings/rdkit/embedding_rdkit.py).
    The mean/std were not released, so they are recovered here: raw descriptors are recomputed for
    a few hundred table compounds that span every column's range and a per-column affine map
    raw -> table value is fitted. The fit residual is kept in ``self.calibration`` and reported;
    if it is not ~0 the installed rdkit/descriptastorus no longer reproduces the table and
    unseen SMILES are refused instead of being featurised differently from training.
    """

    MAX_RESIDUAL = 1e-3  # table units (z-scores)
    MIN_EXACT_FRACTION = 0.99

    def __init__(self, parquet_path: Path, cache_dir: Path, n_random: int = 96, log=print) -> None:
        import pandas as pd

        self.table = pd.read_parquet(parquet_path)
        if not self.table.index.is_unique:
            raise RuntimeError("drug embedding table has duplicate SMILES")
        self.columns = [int(c.split("_")[1]) for c in self.table.columns]  # 1-based descriptor ids kept
        self._row = {s: i for i, s in enumerate(self.table.index)}
        self._values = self.table.to_numpy(dtype=np.float32)
        self._generator = None
        self.scale: np.ndarray | None = None
        self.offset: np.ndarray | None = None
        self.calibration: dict[str, Any] = {"status": "not_run"}
        self._calibrate(Path(parquet_path), cache_dir, n_random, log)

    # -- table ---------------------------------------------------------------
    @property
    def dim(self) -> int:
        return self._values.shape[1]

    def __contains__(self, canon_smiles: str) -> bool:
        return canon_smiles in self._row

    def lookup(self, canon_smiles: str) -> np.ndarray:
        return self._values[self._row[canon_smiles]]

    # -- descriptors ---------------------------------------------------------
    def _raw(self, smiles: str) -> np.ndarray | None:
        """Raw descriptastorus RDKit2D vector restricted to the table's columns (float64)."""
        if self._generator is None:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                from descriptastorus.descriptors.DescriptorGenerator import MakeGenerator

                self._generator = MakeGenerator(("RDKit2D",))
                names = [c[0] for c in self._generator.GetColumns()]
            if len(names) != 201:
                raise RuntimeError(f"descriptastorus RDKit2D returned {len(names)} columns, expected 201")
            self.descriptor_names = [names[i] for i in self.columns]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = self._generator.process(smiles)
        if out is None or not out[0]:
            return None
        raw = np.array([float(out[i]) for i in self.columns], dtype=np.float64)
        raw[~np.isfinite(raw)] = 0.0  # as in embedding_rdkit.py
        return raw

    @property
    def can_featurize(self) -> bool:
        return self.calibration.get("status") == "ok"

    def featurize(self, canon_smiles: str) -> np.ndarray | None:
        """Standardised features of an unseen SMILES; None if descriptors cannot be computed."""
        if not self.can_featurize:
            raise RuntimeError("featuriser is not calibrated")
        raw = self._raw(canon_smiles)
        if raw is None:
            return None
        return (raw * self.scale + self.offset).astype(np.float32)

    # -- calibration ---------------------------------------------------------
    def _calibrate(self, parquet_path: Path, cache_dir: Path, n_random: int, log) -> None:
        import importlib.metadata

        import rdkit

        stamp = {
            "table": [parquet_path.name, parquet_path.stat().st_size, list(self._values.shape)],
            "rdkit": rdkit.__version__,
            "descriptastorus": importlib.metadata.version("descriptastorus"),
            "n_random": n_random,
            "fit": "pairwise-median-v2",
        }
        cache = cache_dir / "rdkit2d_calibration.json"
        if cache.is_file():
            try:
                saved = json.loads(cache.read_text())
                if saved.get("stamp") == stamp:
                    self.scale = np.array(saved["scale"], dtype=np.float64)
                    self.offset = np.array(saved["offset"], dtype=np.float64)
                    self.calibration = saved["calibration"]
                    return
            except (json.JSONDecodeError, KeyError):
                pass

        # compounds holding each column's 3 lowest / 3 highest values (so every column has spread) + a random set
        rng = np.random.default_rng(0)
        order = np.argsort(self._values, axis=0, kind="stable")
        fit_rows = set(order[:3].ravel().tolist()) | set(order[-3:].ravel().tolist())
        fit_rows |= set(rng.choice(len(self._values), size=n_random, replace=False).tolist())
        rest = np.setdiff1d(np.arange(len(self._values)), np.fromiter(fit_rows, int))
        check_rows = rng.choice(rest, size=n_random, replace=False).tolist()
        fit_rows = sorted(fit_rows)
        log(f"[chemcpa] calibrating RDKit2D standardisation on {len(fit_rows)} table compounds "
            f"(+{len(check_rows)} held out); cached in {cache}")

        def raw_matrix(rows):
            keep, mats = [], []
            for r in rows:
                raw = self._raw(self.table.index[r])
                if raw is not None:
                    keep.append(r)
                    mats.append(raw)
            return np.array(keep), np.array(mats)

        rows, raw = raw_matrix(fit_rows)
        target = self._values[rows].astype(np.float64)
        scale = np.zeros(self.dim)
        offset = np.zeros(self.dim)
        unfit = []
        # Robust per-column line (median of pairwise slopes): a compound whose descriptor differs
        # from the table (seen for FpDensityMorgan*) must not bend the fit.
        perms = np.stack([rng.permutation(len(rows)) for _ in range(16)])
        for j in range(self.dim):
            x, y = raw[:, j], target[:, j]
            dx, dy = (x[None, :] - x[perms]).ravel(), (y[None, :] - y[perms]).ravel()
            ok = np.abs(dx) > 0
            if ok.sum() < 8:
                unfit.append(j)
                continue
            ok &= np.abs(dx) >= np.median(np.abs(dx[ok]))  # widest pairs: least float32 rounding
            a = float(np.median(dy[ok] / dx[ok]))
            scale[j], offset[j] = a, float(np.median(y - a * x))

        crow, craw = raw_matrix(check_rows)
        cres = np.abs(craw * scale + offset - self._values[crow].astype(np.float64))
        fres = np.abs(raw * scale + offset - target)
        self.scale, self.offset = scale, offset
        exact = float((cres.max(1) <= self.MAX_RESIDUAL).mean())
        self.calibration = {
            "status": "ok" if not unfit and exact >= self.MIN_EXACT_FRACTION else "failed",
            "n_fit_compounds": int(len(rows)),
            "n_heldout_compounds": int(len(crow)),
            "heldout_max_abs_residual": float(cres.max()),
            "heldout_median_abs_residual": float(np.median(cres)),
            "heldout_fraction_compounds_within_1e-3": exact,
            "fit_fraction_entries_within_1e-3": float((fres <= self.MAX_RESIDUAL).mean()),
            "unfit_columns": [self.descriptor_names[j] for j in unfit],
            "rdkit": stamp["rdkit"],
            "descriptastorus": stamp["descriptastorus"],
        }
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps({"stamp": stamp, "scale": scale.tolist(), "offset": offset.tolist(),
                                         "calibration": self.calibration}))
        except OSError:
            pass


# --------------------------------------------------------------------------- request
@dataclass
class Perturbation:
    label: str
    drug: str  # sci-Plex name if known, else canonical SMILES
    smiles: str
    dose: float
    cell_line: str
    feature_source: str  # sciplex_table | embedding_table | computed_rdkit2d
    features: np.ndarray
    condition: int | None  # row of SciplexReference.cond_mean when this exact condition was measured


def _help(ref: SciplexReference) -> str:
    return ("Run task 'list_perturbations' for the valid drug names, cell lines and doses; "
            f"e.g. {{\"drug\": \"{ref.treatable_drugs[0]}\", \"dose\": 10000, \"cell_line\": \"{ref.cell_lines[0]}\"}}.")


def resolve_drug(text: Any, ref: SciplexReference, feats: RDKit2DFeaturizer, where: str):
    if not isinstance(text, str) or not text.strip():
        raise InvalidInput(f"{where}.drug must be a drug name or a SMILES string. {_help(ref)}")
    text = text.strip()
    if text.lower() in CONTROL_NAMES:
        raise InvalidInput(f"{where}.drug '{text}' is the vehicle control, not a perturbation; "
                           "the control mean is returned with every prediction.")
    name = ref.match_name(text)
    if name is not None:
        smiles = ref.drug_smiles[name]
        return name, smiles, "sciplex_table", feats.lookup(smiles)
    canon = canonicalize_smiles(text)
    if canon is None:
        near = ref.suggest(text)
        raise InvalidInput(
            f"{where}.drug '{text}' is neither one of the {len(ref.treatable_drugs)} sci-Plex drug names nor a "
            f"SMILES string RDKit can parse." + (f" Did you mean: {near}?" if near else "") + f" {_help(ref)}")
    for known, smi in ref.drug_smiles.items():  # a SMILES of a sci-Plex drug: report it by name
        if smi == canon and known.lower() not in CONTROL_NAMES:
            return known, canon, "sciplex_table", feats.lookup(canon)
    if canon in feats:
        return canon, canon, "embedding_table", feats.lookup(canon)
    if not feats.can_featurize:
        raise InvalidInput(
            f"{where}.drug '{text}' is not in the shipped embedding table and the RDKit2D featurisation could not "
            f"be reproduced in this environment ({feats.calibration}); only table compounds are served. {_help(ref)}")
    vec = feats.featurize(canon)
    if vec is None:
        raise InvalidInput(f"{where}.drug '{text}': RDKit2D descriptors could not be computed for this SMILES.")
    return canon, canon, "computed_rdkit2d", vec


def parse_perturbations(inputs: dict[str, Any], ref: SciplexReference, feats: RDKit2DFeaturizer) -> list[Perturbation]:
    items = inputs.get("perturbations")
    if isinstance(items, dict):
        items = [items]
    if not isinstance(items, list) or not items:
        raise InvalidInput("inputs.perturbations must be a non-empty list of "
                           '{"drug": <name or SMILES>, "dose": <nM>, "cell_line": <name>}. ' + _help(ref))
    if len(items) > MAX_PERTURBATIONS:
        raise InvalidInput(f"at most {MAX_PERTURBATIONS} perturbations per request; got {len(items)}")
    out: list[Perturbation] = []
    seen: set[str] = set()
    lines = {c.lower(): c for c in ref.cell_lines}
    for i, item in enumerate(items):
        where = f"inputs.perturbations[{i}]"
        if not isinstance(item, dict):
            raise InvalidInput(f"{where} must be an object with keys drug, dose, cell_line")
        unknown = set(item) - {"drug", "dose", "cell_line"}
        if unknown:
            raise InvalidInput(f"{where}: unknown keys {sorted(unknown)}; allowed: drug, dose, cell_line")
        cell = item.get("cell_line")
        if not isinstance(cell, str) or cell.strip().lower() not in lines:
            raise InvalidInput(f"{where}.cell_line must be one of {ref.cell_lines} (the model has one embedding per "
                               f"sci-Plex cell line and cannot extrapolate to others); got {cell!r}")
        cell = lines[cell.strip().lower()]
        dose = item.get("dose")
        if isinstance(dose, bool) or not isinstance(dose, (int, float)) or not np.isfinite(dose) or dose <= 0:
            raise InvalidInput(f"{where}.dose must be a positive number in {DOSE_UNIT}; the model was trained on "
                               f"{[int(d) for d in ref.doses]} {DOSE_UNIT}; got {dose!r}")
        dose = float(dose)
        name, smiles, source, vec = resolve_drug(item.get("drug"), ref, feats, where)
        label = f"{cell}_{name}_{dose:g}{DOSE_UNIT}"
        if label in seen:
            raise InvalidInput(f"{where} duplicates an earlier perturbation ({label})")
        seen.add(label)
        out.append(Perturbation(label=label, drug=name, smiles=smiles, dose=dose, cell_line=cell,
                                feature_source=source, features=np.asarray(vec, dtype=np.float32),
                                condition=ref.cond_index.get((cell, name, dose))))
    return out


def int_param(request, name: str, default: int, low: int, high: int) -> int:
    value = request.param(name, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or int(value) != value:
        raise InvalidInput(f"params.{name} must be an integer; got {value!r}")
    value = int(value)
    if not low <= value <= high:
        raise InvalidInput(f"params.{name} must be between {low} and {high}; got {value}")
    return value
