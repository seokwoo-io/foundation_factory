"""Request -> Boltz input YAML (written under request.output_dir) + CLI flags."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from fm_serve.adaptors import InferenceRequest, InvalidInput

POLYMER_TYPES = ("protein", "dna", "rna")
ENTITY_TYPES = POLYMER_TYPES + ("ligand",)
MSA_MODES = ("empty", "server", "provided")
MAX_BINDER_ATOMS = 128       # hard limit of the affinity head
RECOMMENDED_BINDER_ATOMS = 56
AA = set("ACDEFGHIKLMNPQRSTVWYXBUZO")
NT = {"dna": set("ACGTN"), "rna": set("ACGUN")}


def _ids(entity: dict[str, Any], i: int) -> list[str]:
    raw = entity.get("id")
    if raw is None:
        raise InvalidInput(f"entities[{i}].id is required (a chain id such as 'A', or a list for identical copies)")
    ids = raw if isinstance(raw, list) else [raw]
    if not ids or not all(isinstance(x, str) and x for x in ids):
        raise InvalidInput(f"entities[{i}].id must be a non-empty string or list of strings")
    return [str(x) for x in ids]


def build_yaml(request: InferenceRequest) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return (boltz_yaml_dict, info). ``info`` carries facts for the response metadata."""
    msa_mode = str(request.param("msa_mode", "empty"))
    if msa_mode not in MSA_MODES:
        raise InvalidInput(f"params.msa_mode must be one of {MSA_MODES}")
    affinity = request.task == "predict_affinity"

    yaml_path = request.inputs.get("yaml_path")
    entities = request.inputs.get("entities")
    if (yaml_path is None) == (entities is None):
        raise InvalidInput("provide exactly one of inputs.entities or inputs.yaml_path")

    if yaml_path is not None:
        path = Path(str(yaml_path))
        if not path.is_file():
            raise InvalidInput(f"inputs.yaml_path '{yaml_path}' does not exist")
        try:
            doc = yaml.safe_load(path.read_text())
        except Exception as exc:
            raise InvalidInput(f"cannot parse YAML '{yaml_path}': {exc}") from exc
        if not isinstance(doc, dict) or "sequences" not in doc:
            raise InvalidInput(f"'{yaml_path}' is not a Boltz input (needs a top-level 'sequences' list)")
        if affinity and not any("affinity" in p for p in doc.get("properties") or []):
            raise InvalidInput("predict_affinity with inputs.yaml_path needs a properties: [- affinity: {binder: ...}] block in the YAML")
        if msa_mode == "empty":
            for entry in doc["sequences"]:
                if "protein" in entry and "msa" not in entry["protein"]:
                    entry["protein"]["msa"] = "empty"
        return doc, {"source": "yaml_path", "msa_mode": msa_mode}

    if not isinstance(entities, list) or not entities:
        raise InvalidInput("inputs.entities must be a non-empty list")
    seen: set[str] = set()
    sequences: list[dict[str, Any]] = []
    ligand_atoms: dict[str, int | None] = {}
    n_protein = 0
    for i, ent in enumerate(entities):
        if not isinstance(ent, dict):
            raise InvalidInput(f"entities[{i}] must be an object")
        etype = str(ent.get("type", "")).lower()
        if etype not in ENTITY_TYPES:
            raise InvalidInput(f"entities[{i}].type must be one of {ENTITY_TYPES}")
        ids = _ids(ent, i)
        dup = seen & set(ids)
        if dup:
            raise InvalidInput(f"chain id(s) used twice: {sorted(dup)}")
        seen |= set(ids)
        entry: dict[str, Any] = {"id": ids if len(ids) > 1 else ids[0]}
        if etype in POLYMER_TYPES:
            seq = str(ent.get("sequence") or "").strip().upper()
            if not seq:
                raise InvalidInput(f"entities[{i}] ({etype}) needs a 'sequence'")
            alphabet = AA if etype == "protein" else NT[etype]
            bad = sorted(set(seq) - alphabet)
            if bad:
                raise InvalidInput(f"entities[{i}] ({etype}) has invalid characters {bad}")
            entry["sequence"] = seq
            if etype == "protein":
                n_protein += 1
                if ent.get("msa"):
                    msa = Path(str(ent["msa"]))
                    if not msa.is_file():
                        raise InvalidInput(f"entities[{i}].msa '{ent['msa']}' does not exist")
                    entry["msa"] = str(msa)
                elif msa_mode == "provided":
                    raise InvalidInput(f"params.msa_mode=provided but entities[{i}] has no 'msa' (.a3m path)")
                elif msa_mode == "empty":
                    entry["msa"] = "empty"
                # msa_mode=server: leave msa unset, the CLI fills it from the MSA server
            elif affinity:
                raise InvalidInput("predict_affinity supports protein targets only; remove DNA/RNA chains or use predict_structure")
            for key in ("modifications", "cyclic"):
                if key in ent:
                    entry[key] = ent[key]
        else:
            smiles, ccd = ent.get("smiles"), ent.get("ccd")
            if bool(smiles) == bool(ccd):
                raise InvalidInput(f"entities[{i}] (ligand) needs exactly one of 'smiles' or 'ccd'")
            if smiles:
                entry["smiles"] = str(smiles)
                ligand_atoms.update({cid: _heavy_atoms(str(smiles), i) for cid in ids})
            else:
                entry["ccd"] = str(ccd)
                ligand_atoms.update({cid: None for cid in ids})
        sequences.append({etype: entry})

    doc: dict[str, Any] = {"version": 1, "sequences": sequences}
    info: dict[str, Any] = {"source": "entities", "msa_mode": msa_mode, "n_chains": len(seen)}
    if affinity:
        binder = request.inputs.get("binder")
        if not binder:
            raise InvalidInput("inputs.binder (ligand chain id) is required for predict_affinity")
        binder = str(binder)
        if binder not in ligand_atoms:
            raise InvalidInput(f"inputs.binder '{binder}' is not a ligand chain; ligands: {sorted(ligand_atoms)}")
        if n_protein == 0:
            raise InvalidInput("predict_affinity needs at least one protein chain as the target")
        atoms = ligand_atoms[binder]
        if atoms is not None and atoms > MAX_BINDER_ATOMS:
            raise InvalidInput(f"binder '{binder}' has {atoms} heavy atoms; the affinity model accepts at most {MAX_BINDER_ATOMS}")
        doc["properties"] = [{"affinity": {"binder": binder}}]
        info["binder"] = binder
        info["binder_heavy_atoms"] = atoms
        if atoms is not None and atoms > RECOMMENDED_BINDER_ATOMS:
            info["warning"] = f"binder has {atoms} heavy atoms; the authors recommend at most {RECOMMENDED_BINDER_ATOMS}"
    return doc, info


def _heavy_atoms(smiles: str, i: int) -> int:
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise InvalidInput(f"entities[{i}].smiles cannot be parsed by RDKit: {smiles!r}")
    return int(mol.GetNumHeavyAtoms())


def cli_flags(request: InferenceRequest, defaults: dict[str, Any], device: str) -> list[str]:
    msa_mode = str(request.param("msa_mode", "empty"))
    out_format = str(request.param("output_format", "mmcif"))
    if out_format not in ("mmcif", "pdb"):
        raise InvalidInput("params.output_format must be 'mmcif' or 'pdb'")
    flags = [
        "--model", "boltz2",
        "--devices", "1",
        "--accelerator", "gpu" if device == "cuda" else "cpu",
        "--recycling_steps", str(int(request.param("recycling_steps", defaults.get("recycling_steps", 3)))),
        "--sampling_steps", str(int(request.param("sampling_steps", defaults.get("sampling_steps", 200)))),
        "--diffusion_samples", str(int(request.param("diffusion_samples", defaults.get("diffusion_samples", 1)))),
        "--output_format", out_format,
        "--override",
    ]
    if msa_mode == "server":
        flags += ["--use_msa_server", "--msa_server_url", str(request.param("msa_server_url", defaults.get("msa_server_url", "https://api.colabfold.com")))]
    if request.param("seed") is not None:
        flags += ["--seed", str(int(request.param("seed")))]
    if bool(request.param("use_potentials", False)):
        flags.append("--use_potentials")
    if request.task == "predict_affinity" and bool(request.param("affinity_mw_correction", False)):
        flags.append("--affinity_mw_correction")
    if device != "cuda":
        flags.append("--no_kernels")
    return flags
