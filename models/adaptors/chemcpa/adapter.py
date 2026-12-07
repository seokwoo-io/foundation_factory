"""chemCPA (Hetzel et al., NeurIPS 2022) adapter.

Serves the released RDKit-feature checkpoints fine-tuned on sci-Plex3. The network is the
upstream ``chemCPA.model.ComPert`` (pinned commit in requirements.txt), built from the
checkpoint's own ``init_args``; the state dict is loaded strictly. Prediction calls the
upstream ``ComPert.predict`` on control cells of the bundled sci-Plex dataset.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from fm_serve.adaptors import AdapterError, InferenceRequest, InferenceResult, InvalidInput, ModelAdapter

from postprocessing import build_catalog_result, build_prediction_result
from preprocessing import (
    RDKit2DFeaturizer,
    load_sciplex,
    int_param,
    parse_perturbations,
)


def _find_one(root: Path, pattern: str) -> Path:
    if root.is_file():
        return root
    hits = sorted(p for p in root.rglob(pattern) if "__MACOSX" not in p.parts)
    if len(hits) != 1:
        raise AdapterError(f"expected exactly one '{pattern}' under {root}, found {[str(h) for h in hits]}")
    return hits[0]


class ChemCPAAdapter(ModelAdapter):
    tasks = ("predict_perturbation", "list_perturbations")

    # -- lifecycle -----------------------------------------------------------
    def load(self) -> None:
        import torch
        from chemCPA.model import ComPert

        t0 = time.monotonic()
        ctx = self.ctx
        config_hash = ctx.params["config_hash"]
        self.device = ctx.device if (ctx.device != "cuda" or torch.cuda.is_available()) else "cpu"

        # training config of this checkpoint: which obs columns / split / DEG lists it used
        configs = json.loads(_find_one(ctx.weight("configs"), "*.json").read_text())
        matches = [c for c in configs if c.get("config_hash") == config_hash]
        if len(matches) != 1:
            raise AdapterError(f"config_hash {config_hash} not found in finetuning_num_genes.json")
        config = matches[0]["config"]
        data_params = config["dataset"]["data_params"]
        if config["model"]["embedding"]["model"] != "rdkit":
            raise AdapterError("this adapter serves the RDKit-feature checkpoints only")
        if not data_params["use_drugs_idx"] or config["model"]["additional_params"]["doser_type"] != "amortized":
            raise AdapterError("unsupported checkpoint: expects index-coded drugs and the amortized doser")

        # reference data + drug features (before the model: validates the checkpoint against them)
        h5ad = _find_one(ctx.weight("data"), "*.h5ad")
        expected = Path(data_params["dataset_path"]).name
        if h5ad.name != expected:
            raise AdapterError(f"checkpoint {config_hash} was trained on {expected}, but weight 'data' is {h5ad.name}")
        self.ref = load_sciplex(h5ad, data_params)
        t_data = time.monotonic()
        self.feats = RDKit2DFeaturizer(_find_one(ctx.weight("drug_embeddings"), "*.parquet"), ctx.work_dir)
        t_feat = time.monotonic()

        # checkpoint: (state_dict, cov_adv_state_dicts, cov_emb_state_dicts, init_args, history).
        # init_args['hparams'] is a sacred ReadOnlyDict, hence weights_only=False (file is sha256-pinned).
        ckpt = _find_one(ctx.weight("main"), f"{config_hash}.pt")
        dumped = torch.load(ckpt, map_location="cpu", weights_only=False)
        if len(dumped) != 5:
            raise AdapterError(f"{ckpt.name}: expected a 5-tuple checkpoint, got {len(dumped)} items")
        state_dict, _cov_adv, cov_emb_state_dicts, init_args, _history = dumped
        init_args = dict(init_args)
        init_args["hparams"] = dict(init_args["hparams"])

        ref = self.ref
        if init_args["num_drugs"] != len(ref.drug_names_sorted) or init_args["num_covariates"] != [len(ref.cell_lines)]:
            raise AdapterError("checkpoint and dataset disagree on the number of drugs / cell lines")
        # The checkpoint stores the (frozen) drug feature matrix it was trained with, ordered by sorted
        # drug name. It must equal the shipped table rows: this ties table, dataset and checkpoint together.
        table_rows = np.stack([self.feats.lookup(ref.drug_smiles[n]) for n in ref.drug_names_sorted])
        trained = state_dict["drug_embeddings.weight"].numpy()
        if trained.shape != table_rows.shape or not np.allclose(trained, table_rows, atol=1e-5):
            raise AdapterError("drug features stored in the checkpoint differ from the shipped embedding table")

        # the extended-gene checkpoints carry an extra first/last layer (append_linear)
        append = state_dict.get("encoder.network.append_linear.weight")
        append_width = int(append.shape[1]) if append is not None else None
        n_genes = append_width or init_args["num_genes"]
        if n_genes != len(ref.genes):
            raise AdapterError(f"checkpoint expects {n_genes} genes, dataset has {len(ref.genes)}")

        model = ComPert(
            **init_args,
            device=self.device,
            drug_embeddings=torch.nn.Embedding.from_pretrained(torch.from_numpy(table_rows.copy()), freeze=True),
            append_layer_width=append_width,
        )
        model.load_state_dict(state_dict, strict=True)  # a code/checkpoint mismatch must fail here
        if len(cov_emb_state_dicts) != len(model.covariates_embeddings):
            raise AdapterError("checkpoint covariate embeddings do not match the model")
        for emb, sd in zip(model.covariates_embeddings, cov_emb_state_dicts):
            emb.load_state_dict(sd, strict=True)
            emb.to(self.device)  # plain python list in ComPert: not moved by model.to()
        model.to(self.device)
        self.model = model.eval()
        self.torch = torch

        self.model_info = {
            "config_hash": config_hash,
            "checkpoint": ckpt.name,
            "n_genes": len(ref.genes),
            "drug_features": "RDKit2D (descriptastorus), 194-d",
            "device": self.device,
            "split_key": ref.split_key,
            "degs_key": ref.degs_key,
        }
        print(f"[chemcpa] {config_hash}: {len(ref.genes)} genes, {len(ref.treatable_drugs)} drugs, "
              f"{len(ref.control_x)} control cells, {len(ref.cond_index)} measured conditions; "
              f"data {t_data - t0:.1f}s, features {t_feat - t_data:.1f}s ({self.feats.calibration.get('status')}), "
              f"model {time.monotonic() - t_feat:.1f}s", flush=True)

    # -- inference -----------------------------------------------------------
    def preprocess(self, request: InferenceRequest) -> dict[str, Any]:
        if request.task == "list_perturbations":
            return {}
        perts = parse_perturbations(request.inputs, self.ref, self.feats)
        pool = request.param("control_pool", "cell_line")
        if pool not in ("cell_line", "all"):
            raise InvalidInput("params.control_pool must be 'cell_line' (controls of the requested cell line) or "
                               "'all' (controls of all three cell lines, as in the paper's evaluation)")
        split = request.param("control_split", "test")
        if split not in ("test", "all"):
            raise InvalidInput("params.control_split must be 'test' (held-out control cells, as in the paper's "
                               "evaluation) or 'all'")
        return {
            "perturbations": perts,
            "control_pool": pool,
            "control_split": split,
            "n_control_cells": int_param(request, "n_control_cells", 500, 1, 20000),
            "seed": int_param(request, "seed", 0, 0, 2**31 - 1),
            "top_k": int_param(request, "top_k", 20, 1, 200),
        }

    def _control_cells(self, cell_line: str, pool: str, split: str, n: int, seed: int) -> np.ndarray:
        ref = self.ref
        mask = np.ones(len(ref.control_x), bool)
        if pool == "cell_line":
            mask &= ref.control_cell_line == cell_line
        if split == "test":
            mask &= ref.control_split == "test"
        idx = np.flatnonzero(mask)
        if len(idx) == 0:
            raise AdapterError(f"no control cells for {cell_line} (pool={pool}, split={split})")
        if n < len(idx):
            idx = np.sort(np.random.default_rng(seed).choice(idx, size=n, replace=False))
        return ref.control_x[idx]

    def infer(self, model_inputs: dict[str, Any], request: InferenceRequest) -> dict[str, Any]:
        if request.task == "list_perturbations":
            return {}
        torch = self.torch
        model, ref = self.model, self.ref
        perts = model_inputs["perturbations"]
        n_genes = len(ref.genes)
        mean = np.zeros((len(perts), n_genes), np.float32)
        var = np.zeros_like(mean)
        control = np.zeros_like(mean)
        n_used = []

        # ComPert looks drugs up by index in model.drug_embeddings; give it the request's feature rows.
        # (The worker serialises requests, so swapping the frozen table is safe.)
        trained_table = model.drug_embeddings
        request_table = torch.nn.Embedding.from_pretrained(
            torch.from_numpy(np.stack([p.features for p in perts])), freeze=True).to(self.device)
        cache: dict[str, np.ndarray] = {}
        try:
            model.drug_embeddings = request_table
            with torch.no_grad():
                for i, p in enumerate(perts):
                    if p.cell_line not in cache:
                        cache[p.cell_line] = self._control_cells(
                            p.cell_line, model_inputs["control_pool"], model_inputs["control_split"],
                            model_inputs["n_control_cells"], model_inputs["seed"])
                    genes_np = cache[p.cell_line]
                    control[i] = genes_np.mean(0)
                    n_used.append(int(len(genes_np)))
                    one_hot = torch.zeros(len(ref.cell_lines))
                    one_hot[ref.cell_lines.index(p.cell_line)] = 1.0
                    sums = torch.zeros(2 * n_genes, dtype=torch.float64, device=self.device)
                    for start in range(0, len(genes_np), 4096):
                        genes = torch.from_numpy(genes_np[start:start + 4096])
                        n = len(genes)
                        out, _ = model.predict(
                            genes=genes,
                            drugs_idx=torch.full((n,), i, dtype=torch.long),
                            dosages=torch.full((n,), p.dose, dtype=torch.float32),
                            covariates=[one_hot.repeat(n, 1)],
                        )
                        sums += out.double().sum(0)
                    avg = (sums / len(genes_np)).float().cpu().numpy()
                    mean[i], var[i] = avg[:n_genes], avg[n_genes:]
        finally:
            model.drug_embeddings = trained_table
        if not np.isfinite(mean).all() or not np.isfinite(var).all():
            raise AdapterError("model returned non-finite values")
        return {**model_inputs, "mean": mean, "variance": var, "control_mean": control, "n_control_cells": n_used}

    def postprocess(self, raw: dict[str, Any], request: InferenceRequest) -> InferenceResult:
        if request.task == "list_perturbations":
            include = request.param("include_embedding_table", False)
            if not isinstance(include, bool):
                raise InvalidInput("params.include_embedding_table must be true or false")
            return build_catalog_result(request, self.ref, self.feats, self.model_info, include)
        return build_prediction_result(raw, request, self.ref, raw["top_k"], self.model_info)
