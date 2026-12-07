"""chemCPA raw predictions -> standard response."""
from __future__ import annotations

from typing import Any

import numpy as np

from fm_serve.adaptors import Artifact, InferenceRequest, InferenceResult
from fm_serve.adaptors.io import save_matrix, top_changes

from preprocessing import DOSE_UNIT, RDKit2DFeaturizer, SciplexReference


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float | None:
    """sklearn.metrics.r2_score (what chemCPA's compute_r2 / torchmetrics R2Score computes)."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    ss_tot = float(((y_true - y_true.mean()) ** 2).sum())
    if len(y_true) < 2 or ss_tot == 0:
        return None
    return round(1.0 - float(((y_true - y_pred) ** 2).sum()) / ss_tot, 4)


def observed_scores(ref: SciplexReference, cond: int, pred: np.ndarray, control: np.ndarray) -> dict[str, Any]:
    """Prediction vs the measured mean of this exact condition, next to the control-mean baseline."""
    obs = ref.cond_mean[cond]
    degs = ref.cond_degs[cond]
    out = {
        "n_cells": int(ref.cond_n[cond]),
        "split": ref.cond_split[cond],  # train / test / ood in the checkpoint's fine-tuning split
        "r2_all_genes": r2_score(obs, pred),
        "r2_all_genes_control_baseline": r2_score(obs, control),
        "n_degs": int(len(degs)),
        "r2_degs": None,
        "r2_degs_control_baseline": None,
    }
    if len(degs) >= 2:
        out["r2_degs"] = r2_score(obs[degs], pred[degs])
        out["r2_degs_control_baseline"] = r2_score(obs[degs], control[degs])
    return out


def build_prediction_result(raw: dict[str, Any], request: InferenceRequest, ref: SciplexReference,
                            top_k: int, model_info: dict[str, Any]) -> InferenceResult:
    perts = raw["perturbations"]
    labels = [p.label for p in perts]
    mean, var, control = raw["mean"], raw["variance"], raw["control_mean"]

    artifacts: list[Artifact] = []
    artifacts += save_matrix(
        request.output_dir, "predicted_mean", mean, rows=labels, cols=ref.genes,
        description="predicted post-treatment expression (log1p-normalised, the scale of the sci-Plex training "
                    "data), mean over the control cells used as basal population")
    artifacts += save_matrix(
        request.output_dir, "predicted_variance", var, rows=labels, cols=ref.genes,
        description="model's predicted per-cell variance (softplus head of the Gaussian likelihood), "
                    "mean over the control cells")
    artifacts += save_matrix(
        request.output_dir, "control_mean", control, rows=labels, cols=ref.genes,
        description="observed mean expression of the control (DMSO) cells that were fed to the model")

    summaries = []
    for i, p in enumerate(perts):
        item: dict[str, Any] = {
            "label": p.label,
            "drug": p.drug,
            "smiles": p.smiles,
            "dose": p.dose,
            "dose_unit": DOSE_UNIT,
            "cell_line": p.cell_line,
            "drug_feature_source": p.feature_source,
            "dose_in_training_set": p.dose in ref.doses,
            "n_control_cells": raw["n_control_cells"][i],
            "mean_abs_delta_vs_control": round(float(np.abs(mean[i] - control[i]).mean()), 5),
            "top_changes_vs_control": top_changes(mean[i], control[i], ref.genes, k=top_k),
            "observed": observed_scores(ref, p.condition, mean[i], control[i]) if p.condition is not None else None,
        }
        if p.feature_source == "computed_rdkit2d":
            # z-scores w.r.t. the 17,869 training-table compounds; large values = far from anything seen
            item["drug_feature_max_abs_z"] = round(float(np.abs(p.features).max()), 2)
        summaries.append(item)

    warnings = []
    if any(p.feature_source == "computed_rdkit2d" for p in perts):
        warnings.append("drugs with drug_feature_source=computed_rdkit2d are outside the 17,869-compound embedding "
                        "table: features were computed on the fly; the prediction is an extrapolation of the "
                        "molecule encoder and has no measured counterpart here.")
    if any(s.get("drug_feature_max_abs_z", 0) > 10 for s in summaries):
        warnings.append("a computed drug has descriptor z-scores > 10 (drug_feature_max_abs_z): the molecule is far "
                        "outside the training compounds (note: the Ipc descriptor of very large molecules is not "
                        "reproduced exactly).")
    if any(not s["dose_in_training_set"] for s in summaries):
        warnings.append(f"some doses are not among the trained doses {[int(d) for d in ref.doses]} {DOSE_UNIT}; "
                        "the dose encoder interpolates/extrapolates.")
    return InferenceResult(
        outputs={
            "n_perturbations": len(perts),
            "n_genes": len(ref.genes),
            "perturbations": summaries,
            "warnings": warnings,
        },
        artifacts=artifacts,
        metadata={**model_info, "control_pool": raw["control_pool"], "control_split": raw["control_split"],
                  "seed": raw["seed"], "expression_scale": "log1p of size-factor-normalised counts (sci-Plex h5ad .X)"},
    )


def build_catalog_result(request: InferenceRequest, ref: SciplexReference, feats: RDKit2DFeaturizer,
                         model_info: dict[str, Any], include_table: bool) -> InferenceResult:
    import json

    drugs = []
    for name in ref.treatable_drugs:
        info = ref.drug_info.get(name, {})
        drugs.append({"name": name, "smiles": ref.drug_smiles[name], "pathway": info.get("pathway"),
                      "held_out_from_finetuning": "ood" in info.get("splits", [])})
    catalog = {
        "cell_lines": ref.cell_lines,
        "dose_unit": DOSE_UNIT,
        "doses_trained": ref.doses,
        "drugs": drugs,
        "measured_conditions": [
            {"cell_line": c, "drug": d, "dose": x, "n_cells": int(ref.cond_n[i]), "split": ref.cond_split[i]}
            for (c, d, x), i in ref.cond_index.items()
        ],
    }
    if include_table:
        catalog["embedding_table_smiles"] = [str(s) for s in feats.table.index]
    path = request.output_dir / "perturbation_catalog.json"
    path.write_text(json.dumps(catalog))
    return InferenceResult(
        outputs={
            "cell_lines": ref.cell_lines,
            "dose_unit": DOSE_UNIT,
            "doses_trained": ref.doses,
            "n_drugs": len(drugs),
            "drugs": [d["name"] for d in drugs],
            "held_out_drugs": [d["name"] for d in drugs if d["held_out_from_finetuning"]],
            "n_measured_conditions": len(ref.cond_index),
            "smiles_support": {
                "embedding_table_compounds": int(len(feats.table)),
                "arbitrary_smiles": feats.can_featurize,
                "featurisation_check": feats.calibration,
                "note": "A drug may be given as a sci-Plex name, or as a SMILES. SMILES found in the shipped "
                        "embedding table (LINCS + sci-Plex compounds) use the exact training features; other "
                        "SMILES are featurised on the fly (descriptastorus RDKit2D, standardised with statistics "
                        "recovered from the table) when arbitrary_smiles is true.",
            },
        },
        artifacts=[Artifact(name="perturbation_catalog", path=str(path), format="json",
                            description="drugs (name, SMILES, pathway, held-out flag), cell lines, doses, and every "
                                        "measured (cell line, drug, dose) condition with its split"
                                        + ("; plus all SMILES of the embedding table" if include_table else ""))],
        metadata=model_info,
    )
