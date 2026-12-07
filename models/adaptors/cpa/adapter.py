"""CPA (Compositional Perturbation Autoencoder) trained on Combo Sci-Plex (A549, 31 drug conditions).

The checkpoint is a ``cpa.CPA.save`` directory produced by ``train_combosciplex.py`` (no
pretrained Combo Sci-Plex model is public). The dataset is loaded once and kept in memory:
its control cells are the basal population for counterfactual predictions.

Inference calls ``model.module.get_expression`` (the function ``CPA.predict`` /
``CPA.custom_predict`` loop over) on tensors built here, instead of ``CPA.predict(adata)``:
the AnnData route needs ``setup_anndata`` re-run on every new AnnData, which rebuilds dense
n_cells x 5000 DEG masks and mutates class-level registry state. Both routes give the same
numbers (checked against ``CPA.predict`` on the dataset).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fm_serve.adaptors import AdapterError, InferenceRequest, InferenceResult, InvalidInput, ModelAdapter

import postprocessing
import preprocessing
from preprocessing import Perturbation, Vocabulary

MAX_PERTURBATIONS = 256
SETUP_CELLS_PER_CONDITION = 4


class CPAAdapter(ModelAdapter):
    tasks = ("predict_perturbation", "list_perturbations", "embed")

    # -- lifecycle ---------------------------------------------------------
    def load(self) -> None:
        import anndata as ad
        import numpy as np
        import scipy.sparse as sp
        import torch

        ckpt = Path(self.ctx.weight("main"))
        missing = [f for f in ("model.pt", "CPA_info.json") if not (ckpt / f).is_file()]
        if missing:
            raise AdapterError(
                f"CPA checkpoint at {ckpt} is incomplete (missing {missing}). No pretrained Combo Sci-Plex "
                "checkpoint is public: produce it with models/adaptors/cpa/train_combosciplex.py."
            )
        data_path = Path(self.ctx.weight("dataset"))
        if data_path.is_dir():
            files = sorted(data_path.glob("*.h5ad"))
            if not files:
                raise AdapterError(f"no .h5ad under {data_path}")
            data_path = files[0]

        p = self.ctx.params
        pert_key, dose_key = p.get("perturbation_key", "condition_ID"), p.get("dosage_key", "log_dose")
        split_key, name_key = p.get("split_key", "split_1ct_MEC"), p.get("name_key", "condition")

        adata = ad.read_h5ad(data_path)
        counts = sp.csr_matrix(adata.layers["counts"]).astype(np.float32)
        obs = adata.obs
        self.genes = [str(g) for g in adata.var_names]
        sym_col = next((c for c in ("symbol-0", "symbol-1", "symbol") if c in adata.var.columns), None)
        self.symbols = (
            [str(s) if isinstance(s, str) and s else g for s, g in zip(adata.var[sym_col], self.genes)]
            if sym_col else list(self.genes)
        )

        # cpa.CPA.load re-runs setup_anndata (with the saved arguments) on the AnnData it is
        # given; a few cells per condition are enough to restore the module.
        conds = obs[pert_key].astype(str).to_numpy()
        take = np.sort(np.concatenate([np.where(conds == c)[0][:SETUP_CELLS_PER_CONDITION] for c in np.unique(conds)]))
        small = adata[take].copy()
        small.X = counts[take].copy()

        import cpa  # heavy import (scvi-tools, ray, jax); keep it after cheap failures
        from cpa._utils import CPA_REGISTRY_KEYS

        use_gpu = self.ctx.device == "cuda" and torch.cuda.is_available()
        model = cpa.CPA.load(dir_path=str(ckpt), adata=small, use_gpu=use_gpu)
        model.module.eval()
        self.model = model
        self.module = model.module
        self.keys = CPA_REGISTRY_KEYS
        self.torch_device = next(self.module.parameters()).device
        if self.module.n_genes != len(self.genes):
            raise AdapterError(f"checkpoint has {self.module.n_genes} genes, dataset has {len(self.genes)}")

        setup_args = model.adata_manager.registry.get("setup_args", {})
        control = setup_args.get("control_group", p.get("control_group", "CHEMBL504"))
        self.covars = {k: dict(v) for k, v in model.covars_encoder.items()}  # e.g. {"cell_type": {"A549": 0}}
        if any(len(v) != 1 for v in self.covars.values()):
            raise AdapterError(f"adapter assumes one value per covariate (A549 only), checkpoint has {self.covars}")

        # drug id -> name, from the paired condition_ID / condition strings
        drug_names: dict[str, str] = {}
        if name_key in obs.columns:
            for ids, names in obs[[pert_key, name_key]].astype(str).drop_duplicates().itertuples(index=False):
                ids, names = ids.split("+"), names.split("+")
                if len(ids) == len(names):
                    for d, n in zip(ids, names):
                        drug_names.setdefault(d, n)

        conditions: dict[str, dict[str, Any]] = {}
        table = obs[[pert_key, dose_key, split_key]].astype(str)
        for cond, grp in table.groupby(pert_key, sort=True):
            if cond == control:
                continue
            splits = grp[split_key].value_counts().to_dict()
            ids = cond.split("+")
            conditions[preprocessing.canonical(ids)] = {
                "condition_ID": cond,
                "names": "+".join(drug_names.get(d, d) for d in ids),
                "log_dose": grp[dose_key].iloc[0],
                # 'ood' conditions were held out of training entirely
                "split": "ood" if splits.get("ood") else "train",
                "n_cells": int(len(grp)),
            }
        treated_doses = sorted({float(x) for s in table.loc[table[pert_key] != control, dose_key].unique() for x in s.split("+")})
        control_doses = sorted({float(s) for s in table.loc[table[pert_key] == control, dose_key].unique()})
        self.treated_doses = treated_doses
        self.vocab = Vocabulary(
            pert_encoder=dict(model.pert_encoder),
            control=control,
            control_dose=control_doses[0] if control_doses else 1.0,
            default_dose=treated_doses[-1] if treated_doses else 1.0,
            max_comb_len=int(setup_args.get("max_comb_len", 2)),
            drug_names=drug_names,
            conditions=conditions,
        )
        self.control_pert = preprocessing.parse_perturbations([control], self.vocab)[0]

        self.counts = counts
        self.obs_names = np.asarray(adata.obs_names.astype(str))
        self.control_idx = np.where(conds == control)[0]
        self.cell_type = next(iter(next(iter(self.covars.values())))) if self.covars else ""
        summary = ckpt / "train_summary.json"
        self.checkpoint_info = {"path": str(ckpt), "dataset": data_path.name}
        if summary.is_file():
            s = json.loads(summary.read_text())
            self.checkpoint_info.update({k: s.get(k) for k in ("last_epoch", "seed", "cpa_tools")})
        del adata, small

    # -- model call --------------------------------------------------------
    def _forward(self, X, pert_idx, pert_doses) -> dict[str, Any]:
        """One batch through CPAModule.get_expression. X: dense counts tensor on the model device."""
        import torch

        n = X.shape[0]
        k = self.keys
        tensors = {
            k.X_KEY: X,
            k.PERTURBATIONS: pert_idx,
            k.PERTURBATIONS_DOSAGES: pert_doses,
            # only shuffled by mixup_data (alpha=0), never used for the prediction
            k.PERTURBATION_KEY: torch.zeros((n, 1), device=X.device),
        }
        for covar in self.covars:  # single category per covariate -> index 0
            tensors[covar] = torch.zeros((n, 1), device=X.device)
        return self.module.get_expression(tensors, n_samples=1)

    def _batches(self, counts, batch_size: int):
        import torch

        for start in range(0, counts.shape[0], batch_size):
            yield start, torch.from_numpy(counts[start:start + batch_size].toarray()).to(self.torch_device)

    def _predict_means(self, counts, perts: list[Perturbation], batch_size: int, scale: str):
        """Mean predicted expression per perturbation over the basal cells in ``counts`` (csr)."""
        import torch

        sums = torch.zeros((len(perts), counts.shape[1]), dtype=torch.float64, device=self.torch_device)
        with torch.inference_mode():
            for _, X in self._batches(counts, batch_size):
                n = X.shape[0]
                for i, p in enumerate(perts):
                    idx = torch.tensor(p.pert_idx, device=X.device).repeat(n, 1)
                    doses = torch.tensor(p.pert_doses, dtype=torch.float32, device=X.device).repeat(n, 1)
                    px = self._forward(X, idx, doses)["px"].double()
                    sums[i] += (torch.log1p(px) if scale == "log1p" else px).sum(0)
        means = (sums / counts.shape[0]).cpu().numpy()
        import numpy as np

        if not np.isfinite(means).all():
            raise AdapterError("CPA produced non-finite predictions")
        return means

    # -- request -----------------------------------------------------------
    def preprocess(self, request: InferenceRequest) -> dict[str, Any]:
        import numpy as np

        if request.task == "list_perturbations":
            return {}

        batch_size = preprocessing.int_param(request, "batch_size", 1024, minimum=1, maximum=16384)
        h5ad_path = request.inputs.get("h5ad_path")

        if request.task == "embed":
            if not h5ad_path:
                raise InvalidInput("inputs.h5ad_path is required for task 'embed'")
            counts, obs, info = preprocessing.load_user_counts(h5ad_path, self.genes, self.symbols)
            pert_key = str(request.param("perturbation_key", "condition_ID"))
            dose_key = str(request.param("dosage_key", "log_dose"))
            cell_perts = None
            if pert_key in obs.columns:
                conds = obs[pert_key].astype(str).to_numpy()
                doses = obs[dose_key].astype(str).to_numpy() if dose_key in obs.columns else np.array([""] * len(conds))
                uniq = sorted(set(zip(conds, doses)))
                parsed = preprocessing.parse_perturbations(
                    [{"condition_ID": c, **({"log_dose": d} if d else {}), "label": f"{c}@{d}"} for c, d in uniq],
                    self.vocab,
                )
                lookup = {u: p for u, p in zip(uniq, parsed)}
                cell_perts = [lookup[(c, d)] for c, d in zip(conds, doses)]
            return {"counts": counts, "cell_ids": [str(i) for i in obs.index], "info": info,
                    "cell_perts": cell_perts, "batch_size": batch_size}

        # predict_perturbation
        perts = preprocessing.parse_perturbations(request.require_input("perturbations"), self.vocab)
        if len(perts) > MAX_PERTURBATIONS:
            raise InvalidInput(f"at most {MAX_PERTURBATIONS} perturbations per request, got {len(perts)}")
        scale = str(request.param("scale", "log1p"))
        if scale not in postprocessing.SCALE_TEXT:
            raise InvalidInput(f"params.scale must be one of {sorted(postprocessing.SCALE_TEXT)}, got '{scale}'")
        n_cells = preprocessing.int_param(request, "n_control_cells", 1000, minimum=0)
        seed = preprocessing.int_param(request, "seed", 0, minimum=0, maximum=2**32 - 1)
        top_k = preprocessing.int_param(request, "top_k", 20, minimum=1, maximum=200)
        warnings: list[str] = []

        if h5ad_path:
            counts, _, info = preprocessing.load_user_counts(h5ad_path, self.genes, self.symbols)
            population = f"{counts.shape[0]} cells from the caller's h5ad"
            warnings.append(
                f"The checkpoint was trained on {self.cell_type} cells only; the {self.cell_type} covariate embedding "
                "is applied to the supplied cells and other cell types are out of distribution."
            )
        else:
            counts, info = self.counts[self.control_idx], {}
            population = f"Combo Sci-Plex {self.cell_type} control cells ({self.vocab.control}); {len(self.control_idx)} available"
        if n_cells and n_cells < counts.shape[0]:
            pick = np.sort(np.random.default_rng(seed).choice(counts.shape[0], size=n_cells, replace=False))
            counts = counts[pick]
        return {"perts": perts, "counts": counts, "scale": scale, "seed": seed, "top_k": top_k,
                "batch_size": batch_size, "population": population, "info": info, "warnings": warnings}

    def infer(self, model_inputs: dict[str, Any], request: InferenceRequest) -> dict[str, Any]:
        v = self.vocab
        if request.task == "list_perturbations":
            return {
                "cell_type": self.cell_type,
                "control": {"id": v.control, "name": v.drug_names.get(v.control, "control"), "dose": v.control_dose},
                "drugs": [{"id": d, "name": v.drug_names.get(d, "")} for d in v.drugs if d != v.control],
                "doses_in_training_data": self.treated_doses,
                "dose_key": "log_dose (dataset units; every treated cell has the same value)",
                "max_drugs_per_combination": v.max_comb_len,
                "measured_conditions": sorted(v.conditions.values(), key=lambda c: (c["split"], c["condition_ID"])),
                "n_control_cells": int(len(self.control_idx)),
                "n_genes": len(self.genes),
                "checkpoint": self.checkpoint_info,
            }

        counts, batch_size = model_inputs["counts"], model_inputs["batch_size"]
        if request.task == "embed":
            import numpy as np
            import torch

            basal, after = [], []
            cell_perts = model_inputs["cell_perts"]
            with torch.inference_mode():
                for start, X in self._batches(counts, batch_size):
                    ps = cell_perts[start:start + X.shape[0]] if cell_perts else [self.control_pert] * X.shape[0]
                    idx = torch.tensor([p.pert_idx for p in ps], device=X.device)
                    doses = torch.tensor([p.pert_doses for p in ps], dtype=torch.float32, device=X.device)
                    out = self._forward(X, idx, doses)
                    basal.append(out["z_basal"].float().cpu().numpy())
                    if cell_perts:
                        after.append(out["z"].float().cpu().numpy())
            return {
                "latent_basal": np.concatenate(basal),
                "latent_after": np.concatenate(after) if after else None,
                "cell_ids": model_inputs["cell_ids"],
                "basal_info": model_inputs["info"],
                "checkpoint": self.checkpoint_info,
            }

        perts = model_inputs["perts"]
        means = self._predict_means(counts, perts + [self.control_pert], batch_size, model_inputs["scale"])
        return {
            "means": means[:-1],
            "control": means[-1],
            "perturbations": perts,
            "genes": self.genes,
            "symbols": self.symbols,
            "scale": model_inputs["scale"],
            "top_k": model_inputs["top_k"],
            "seed": model_inputs["seed"],
            "n_basal_cells": int(counts.shape[0]),
            "basal_population": model_inputs["population"],
            "basal_info": model_inputs["info"],
            "warnings": model_inputs["warnings"],
            "drug_names": v.drug_names,
            "control_drug": v.control,
            "default_dose": v.default_dose,
            "cell_type": self.cell_type,
            "checkpoint": self.checkpoint_info,
        }

    def postprocess(self, raw: dict[str, Any], request: InferenceRequest) -> InferenceResult:
        if request.task == "list_perturbations":
            return postprocessing.list_result(raw, request)
        if request.task == "embed":
            return postprocessing.embed_result(raw, request)
        return postprocessing.perturbation_result(raw, request)
