"""Boltz output directory -> standard response."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from fm_serve.adaptors import AdapterError, Artifact, InferenceRequest, InferenceResult

INLINE_CONFIDENCE = ("confidence_score", "ptm", "iptm", "ligand_iptm", "protein_iptm", "complex_plddt", "complex_iplddt")
INLINE_AFFINITY = ("affinity_pred_value", "affinity_probability_binary")


def _model_index(path: Path) -> int:
    m = re.search(r"_model_(\d+)\.", path.name)
    return int(m.group(1)) if m else 0


def collect_results(pred_dir: Path, name: str, info: dict[str, Any], request: InferenceRequest) -> InferenceResult:
    if not pred_dir.is_dir():
        raise AdapterError(f"Boltz produced no predictions directory at {pred_dir}")
    structures = sorted([p for p in pred_dir.iterdir() if p.suffix in (".cif", ".pdb") and "_model_" in p.name], key=_model_index)
    if not structures:
        raise AdapterError(f"no structure files in {pred_dir}: {sorted(p.name for p in pred_dir.iterdir())}")
    artifacts: list[Artifact] = []
    confidences: list[dict[str, Any]] = []
    for s in structures:
        k = _model_index(s)
        artifacts.append(Artifact(name=f"structure_model_{k}", path=str(s), format=s.suffix.lstrip("."),
                                  description="predicted complex; model_0 is ranked best by confidence"))
        conf = pred_dir / f"confidence_{name}_model_{k}.json"
        if conf.is_file():
            data = json.loads(conf.read_text())
            confidences.append({"model": k, **data})
            artifacts.append(Artifact(name=f"confidence_model_{k}", path=str(conf), format="json"))
    for extra in sorted(pred_dir.glob("*.npz")):
        artifacts.append(Artifact(name=extra.stem, path=str(extra), format="npz"))

    outputs: dict[str, Any] = {"n_models": len(structures), "best_model": _model_index(structures[0])}
    if confidences:
        best = confidences[0]
        outputs.update({k: best.get(k) for k in INLINE_CONFIDENCE if k in best})
        outputs["chains_ptm"] = best.get("chains_ptm")
        outputs["per_model_confidence"] = [{"model": c["model"], "confidence_score": c.get("confidence_score"), "iptm": c.get("iptm")} for c in confidences]

    if request.task == "predict_affinity":
        aff = pred_dir / f"affinity_{name}.json"
        if not aff.is_file():
            raise AdapterError(f"affinity output missing: {aff}")
        data = json.loads(aff.read_text())
        artifacts.append(Artifact(name="affinity", path=str(aff), format="json"))
        outputs.update({k: data.get(k) for k in INLINE_AFFINITY})
        outputs["affinity_ensemble"] = {k: v for k, v in data.items() if k not in INLINE_AFFINITY}
        y = data.get("affinity_pred_value")
        if isinstance(y, (int, float)):
            outputs["affinity_ic50_um"] = round(10 ** y, 4)
            outputs["affinity_kcal_per_mol_approx"] = round((6 - y) * 1.364, 3)
    return InferenceResult(outputs=outputs, artifacts=artifacts, metadata=info)
