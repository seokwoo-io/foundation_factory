"""ADMET-AI v2 (swansonk14/admet_ai): Chemprop v2 multitask ensembles for ADMET endpoints.

The trained ensembles ship inside the pinned ``admet-ai`` wheel, so this adapter
has no weights of its own. Two ensembles (classification, regression) of five
models each are loaded once; ``predict_admet`` averages them per endpoint.
"""
from __future__ import annotations

from typing import Any

from fm_serve.adaptors import AdapterError, InferenceRequest, InferenceResult, InvalidInput, ModelAdapter
from postprocessing import predictions_result
from preprocessing import check_smiles, collect_smiles

CLASSIFICATION_MEANING = "probability (0-1) that the molecule is positive for the endpoint"
REGRESSION_MEANING = "predicted value in the stated units"


class AdmetAiAdapter(ModelAdapter):
    tasks = ("predict_admet", "list_endpoints")

    def load(self) -> None:
        import torch
        from admet_ai import ADMETModel
        from admet_ai.admet_info import get_admet_info
        from admet_ai.physchem import PHYSCHEM_PROPERTY_TO_FUNCTION

        if self.ctx.device == "cuda" and not torch.cuda.is_available():
            raise AdapterError("device is cuda but torch sees no GPU")
        # include_physchem / DrugBank percentiles are decided per request: load the
        # full model (DrugBank reference set included) and slice the output.
        self.model = ADMETModel(include_physchem=True, num_workers=0)
        self.info = get_admet_info()
        self.physchem_names = list(PHYSCHEM_PROPERTY_TO_FUNCTION)
        self.endpoint_ids = [t for tasks in self.model.task_lists for t in tasks]
        if not self.endpoint_ids:
            raise AdapterError("no Chemprop ensembles found inside the admet_ai package")
        self.torch = torch

    # -- tasks -------------------------------------------------------------
    def preprocess(self, request: InferenceRequest) -> Any:
        if request.task == "list_endpoints":
            return None
        smiles = collect_smiles(request)
        check_smiles(smiles)
        return smiles

    def infer(self, model_inputs: Any, request: InferenceRequest) -> Any:
        if request.task == "list_endpoints":
            return self._endpoints()
        smiles: list[str] = model_inputs
        import pandas as pd

        batch_size = max(1, int(request.param("batch_size", self.ctx.params.get("batch_size", 256))))
        frames = []
        for start in range(0, len(smiles), batch_size):
            chunk = smiles[start:start + batch_size]
            frame = self.model.predict(chunk)
            if not isinstance(frame, pd.DataFrame):
                raise AdapterError("ADMETModel.predict returned an unexpected type")
            frames.append(frame)
        table = pd.concat(frames)
        # The model keeps rows in input order (invalid SMILES were rejected in preprocess),
        # but duplicates collapse in a SMILES index: re-index explicitly.
        table = table.loc[~table.index.duplicated()].reindex(smiles)
        if table.isna().all(axis=1).any():
            missing = table.index[table.isna().all(axis=1)].tolist()[:5]
            raise AdapterError(f"no prediction returned for {missing}")
        keep = [c for c in table.columns if not c.endswith("_drugbank_approved_percentile")]
        if not bool(request.param("include_physchem", True)):
            keep = [c for c in keep if c not in self.physchem_names]
        if bool(request.param("drugbank_percentiles", False)):
            keep += [f"{c}_drugbank_approved_percentile" for c in keep if f"{c}_drugbank_approved_percentile" in table.columns]
        return table[keep], smiles

    def postprocess(self, raw: Any, request: InferenceRequest) -> InferenceResult:
        if request.task == "list_endpoints":
            return InferenceResult(outputs=raw, metadata={"version": "admet-ai 2.0.1 (Chemprop v2, retrained; differs from v1 paper)"})
        table, smiles = raw
        info = {
            "version": "admet-ai 2.0.1",
            "ensembles": int(self.model.num_ensembles),
            "classification_columns": CLASSIFICATION_MEANING,
            "regression_columns": REGRESSION_MEANING,
            "see": "task list_endpoints for per-column task type and units",
        }
        return predictions_result(table, smiles, info, request)

    # -- helpers -----------------------------------------------------------
    def _endpoints(self) -> dict[str, Any]:
        rows = self.info.set_index("id")
        endpoints = []
        for eid in self.endpoint_ids:
            if eid not in rows.index:
                endpoints.append({"name": eid, "task": None, "category": None, "units": None,
                                  "description": "no metadata in admet_ai resources"})
                continue
            r = rows.loc[eid]
            task = str(r["task_type"])
            endpoints.append({
                "name": eid,
                "display_name": str(r["name"]),
                "task": task,
                "category": str(r["category"]),
                "units": None if str(r["units"]) in ("-", "nan") else str(r["units"]),
                "species": None if str(r["species"]) in ("-", "nan") else str(r["species"]),
                "training_set_size": None if str(r["size"]) == "nan" else int(float(r["size"])),
                "dataset": f"TDC {eid}",
                "description": CLASSIFICATION_MEANING if task == "classification" else REGRESSION_MEANING,
                "reported_metrics": {k: (None if str(r[k]) == "nan" else float(r[k])) for k in ("AUPRC", "AUROC", "R^2", "MAE") if k in r.index},
            })
        physchem = [{"name": p, "units": None if str(rows.loc[p, "units"]) == "-" else str(rows.loc[p, "units"]),
                     "display_name": str(rows.loc[p, "name"])} if p in rows.index else {"name": p} for p in self.physchem_names]
        return {"endpoints": endpoints, "physchem": physchem, "n_endpoints": len(endpoints)}
