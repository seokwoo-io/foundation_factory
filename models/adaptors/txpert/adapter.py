"""TxPert (Valence Labs / Recursion): K562 genetic perturbation response.

The released code only runs `python main.py` over its bundled test split. This adapter
builds the same objects main.py builds (GSPGraph, PertPredictor.load_from_checkpoint) and
calls the model's forward directly, so any gene in the model's perturbation vocabulary can
be queried. Nothing is downloaded here: code, checkpoints and data are manifest weights.
"""
from __future__ import annotations

import copy
import sys
import time
from typing import Any

from fm_serve.adaptors import AdapterError, InferenceRequest, InferenceResult, InvalidInput, ModelAdapter

from postprocessing import build_listing_result, build_prediction_result
from preprocessing import CONTROL_LABEL, find_one, load_reference, parse_perturbations

MAX_PERTURBATIONS = 10000  # the whole vocabulary fits in one request


def _move_plain_tensors(module: Any, device: str) -> None:
    """gspp keeps graph tensors and a ``device`` string as plain attributes, which ``.to()`` skips."""
    import torch

    for sub in module.modules():
        for name, value in list(vars(sub).items()):
            if isinstance(value, torch.Tensor):
                setattr(sub, name, value.to(device))
            elif name == "device" and isinstance(value, str):
                sub.device = device


class TxPertAdapter(ModelAdapter):
    tasks = ("predict_perturbation", "list_perturbations")

    def load(self) -> None:
        import pandas as pd
        import torch
        import yaml

        t0 = time.time()
        repo = find_one(self.ctx.weight("code"), "gspp/predictor.py").parent.parent
        if str(repo) not in sys.path:
            sys.path.insert(0, str(repo))
        import gspp.constants as cs
        from gspp.data.graphmodule import GSPGraph
        from gspp.predictor import PertPredictor

        cfg = yaml.safe_load((repo / "configs" / f"{self.ctx.params['config_name']}.yaml").read_text())
        if cfg["datamodule"]["task_type"] != "K562_single_cell_line" or cfg["datamodule"]["obsm_key"] != "raw":
            raise AdapterError(f"config {self.ctx.params['config_name']} is not a K562 single-cell-line config")
        checkpoint = find_one(self.ctx.weight("checkpoints"), self.ctx.params.get("checkpoint_name") or cfg["checkpoint_name"])

        # Vocabularies, as PertDataModule._initialize_gene_sets builds them (embed_cntr=true adds ctrl=-1).
        id2pert = pd.read_csv(cs.DATA_DIR / "gears_gene_set.csv", index_col=0).to_dict()["0"]
        id2pert[-1] = CONTROL_LABEL
        self.pert2id = {str(v): int(k) for k, v in id2pert.items()}
        master = pd.read_csv(cs.DATA_DIR / "master_gene_set_sorted.csv")
        gene2id = dict(zip(master["gene_name"], master["gene_id"]))

        # Control profiles, gene order, measured responses (cached in work_dir after the first load).
        data_dir = self.ctx.weight("data")
        ref = load_reference(find_one(data_dir, "de_adata_test.h5ad"), find_one(data_dir, "train_test_split.pkl"),
                             self.pert2id, self.ctx.work_dir)
        self.genes = ref["genes"]
        self.batches = ref["batches"]
        self.split = ref["split"]
        self.n_cells = ref["n_cells"]
        self.observed = dict(zip(ref["measured"], ref["observed_delta"]))
        train = [i for i, g in enumerate(ref["measured"]) if self.split.get(g) == "train"]
        self.mean_train_delta = ref["observed_delta"][train].mean(0)

        graph = GSPGraph(pert2id=self.pert2id, gene2id=gene2id, **copy.deepcopy(cfg["graph"]))
        n_nodes = len(self.pert2id)
        degree = torch.zeros(n_nodes, dtype=torch.long)
        for edge_index, _, _ in graph.graph_dict.values():
            degree += torch.bincount(edge_index[1].long(), minlength=n_nodes)
        self.graph_neighbors = degree.tolist()  # incoming knowledge-graph edges per perturbation node

        n_genes = len(self.genes)
        model_args = copy.deepcopy(cfg["model"])
        # Built on CPU, then moved: upstream fills its edge-type table one element at a time,
        # which takes minutes on a CUDA tensor (multi-graph Exphormer) and seconds on CPU.
        self.model = PertPredictor.load_from_checkpoint(
            checkpoint,
            map_location="cpu",
            input_dim=n_genes,
            output_dim=n_genes,
            adata_output_dim=n_genes,
            graph=graph,
            model_args=model_args,
            device="cpu",
        )
        if self.model.model.pert_model_type not in ("gnn", "exphormer"):
            raise AdapterError(f"unsupported pert_model type {self.model.model.pert_model_type}")
        self.model.to(self.ctx.device)
        _move_plain_tensors(self.model, self.ctx.device)
        self.model.eval()
        if self.model.basal_mode != "construct_control":
            raise AdapterError(f"unsupported basal_mode {self.model.basal_mode}")
        self.control_batch = torch.from_numpy(ref["control_batch"]).to(self.ctx.device)
        self.info = {
            "variant": self.ctx.variant,
            "checkpoint": checkpoint.name,
            "config": self.ctx.params["config_name"],
            "graphs": [g["graph_type"] for g in cfg["graph"]["graph_cfg"].values()],
            "cell_line": "K562",
            "expression_units": "log1p of counts normalised to 4000 per cell (Replogle 2022 K562 essential, GEARS preprocessing, 5000 HVGs)",
            "control": f"prediction averaged over the mean control profile of each of {len(self.batches)} experimental batches "
                       f"({ref['n_control_cells']} non-targeting control cells)",
            "reference_cached": ref["cached"],
            "load_s": round(time.time() - t0, 2),
        }

    # -- requests ----------------------------------------------------------
    def _split_of(self, genes: list[str]) -> str:
        if len(genes) > 1:
            return "combination_not_in_training"
        return self.split.get(genes[0], "not_in_dataset")

    def preprocess(self, request: InferenceRequest) -> Any:
        if request.task == "list_perturbations":
            return None
        for name, low in (("top_k", 0), ("batch_size", 1)):
            value = request.param(name, 1)
            if not isinstance(value, int) or isinstance(value, bool) or value < low:
                raise InvalidInput(f"params.{name} must be an integer >= {low}")
        perts = parse_perturbations(request.inputs, self.pert2id, MAX_PERTURBATIONS)
        for p in perts:
            p["split"] = self._split_of(p["genes"])
            p["graph_neighbors"] = [self.graph_neighbors[i] for i in p["pert_idxs"][: len(p["genes"])]]
            p["n_cells"] = self.n_cells.get(p["label"])
        return perts

    def infer(self, model_inputs: Any, request: InferenceRequest) -> Any:
        if request.task == "list_perturbations":
            return [
                {"gene": g, "split": self.split.get(g, "not_in_dataset"), "measured": g in self.observed,
                 "graph_neighbors": self.graph_neighbors[i]}
                for g, i in self.pert2id.items() if g != CONTROL_LABEL
            ]
        import numpy as np
        import torch

        perts = model_inputs
        n_batches = self.control_batch.shape[0]
        per_step = max(1, int(request.param("batch_size", 256)) // n_batches)  # perturbations per forward pass
        out = np.empty((len(perts), len(self.genes)), dtype=np.float32)
        t0 = time.time()
        with torch.inference_mode():
            for start in range(0, len(perts), per_step):
                chunk = perts[start:start + per_step]
                # rows: every perturbation of the chunk x every batch control profile
                control = self.control_batch.repeat(len(chunk), 1)
                pert_idxs = [p["pert_idxs"] for p in chunk for _ in range(n_batches)]
                p_emb = torch.zeros(control.shape[0], 2, device=control.device)  # unused by the model, as in the dataset
                prediction = self.model.sample_inference(control, pert_idxs, p_emb, None)
                out[start:start + len(chunk)] = prediction.view(len(chunk), n_batches, -1).mean(1).float().cpu().numpy()
        return {
            "perturbations": perts,
            "predicted": out,
            "control": self.control_batch.mean(0).cpu().numpy(),
            "genes": self.genes,
            "observed": {p["label"]: self.observed[p["label"]] for p in perts if p["label"] in self.observed},
            "mean_train_delta": self.mean_train_delta,
            "metadata": {**self.info, "inference_s": round(time.time() - t0, 3)},
        }

    def postprocess(self, raw: Any, request: InferenceRequest) -> InferenceResult:
        if request.task == "list_perturbations":
            return build_listing_result(raw, request.output_dir, self.info)
        return build_prediction_result(raw, request.output_dir, int(request.param("top_k", 20)))
