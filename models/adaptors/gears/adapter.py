"""GEARS (Roohani et al., Nat Biotechnol 2023): predicted expression after single / two-gene perturbation.

The official checkpoint ships its GO and co-expression graphs inside config.pkl,
so inference needs only: the checkpoint, the gene -> GO map and default
perturbation gene list (they define the 9,853-gene perturbation index), and the
training AnnData (gene order + the control cells predictions start from).

``PertData.load()`` is deliberately not called: it unpickles a 3.7 GB list of
per-cell training graphs that prediction never touches, and writes next to the
data. The few attributes it would set are set here instead.
"""
from __future__ import annotations

import os
import pickle
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from fm_serve.adaptors import AdapterError, InferenceRequest, InferenceResult, ModelAdapter

from postprocessing import build_result
from preprocessing import int_param, parse_perturbations, perturbation_name

BATCH_CELLS = 300  # control cells per forward pass (GEARS.predict uses one batch of 300)


def _link(src: Path, dst: Path) -> None:
    """Idempotent symlink dst -> src."""
    if not src.exists():
        raise AdapterError(f"expected weight file is missing: {src}; run: fm-serve download gears")
    if dst.is_symlink() or dst.exists():
        if dst.is_symlink() and os.readlink(dst) == str(src):
            return
        dst.unlink()
    dst.symlink_to(src)


class GearsAdapter(ModelAdapter):
    tasks = ("predict_perturbation",)

    def load(self) -> None:
        import numpy as np
        import scanpy as sc
        import torch
        from gears import GEARS, PertData
        from gears.utils import filter_pert_in_go

        params = self.ctx.params
        dataset = params.get("dataset", "norman_umi_go")
        ckpt_dir = self.ctx.weight("main") / params.get("checkpoint_dir", "model_ckpt")
        dataset_dir = self.ctx.weight("data") / dataset
        h5ad = dataset_dir / "perturb_processed.h5ad"
        for path in (ckpt_dir / "config.pkl", ckpt_dir / "model.pt", h5ad):
            if not path.is_file():
                raise AdapterError(f"expected weight file is missing: {path}; run: fm-serve download gears")

        # PertData looks for these two files in its data_path and downloads them when
        # absent; link the declared weights into the (writable) work dir so it never does.
        root = self.ctx.work_dir / "gears_data"
        root.mkdir(parents=True, exist_ok=True)
        _link(self.ctx.weight("gene2go") / "gene2go_all.pkl", root / "gene2go_all.pkl")
        _link(self.ctx.weight("pert_genes") / "essential_all_data_pert_genes.pkl",
              root / "essential_all_data_pert_genes.pkl")

        with (ckpt_dir / "config.pkl").open("rb") as fh:
            config = pickle.load(fh)
        if config.get("G_go") is None or config.get("G_coexpress") is None:
            # GEARS would rebuild them, downloading go_essential_all.tar.gz.
            raise AdapterError(f"{ckpt_dir}/config.pkl has no GO / co-expression graph; this adapter needs both")

        pert_data = PertData(str(root), default_pert_graph=bool(params.get("default_pert_graph", True)))
        adata = sc.read_h5ad(h5ad)
        adata.layers.clear()  # raw counts are not used for prediction
        pert_data.adata = adata
        pert_data.dataset_name = dataset
        pert_data.dataset_path = str(dataset_dir)
        pert_data.set_pert_genes()
        # as PertData.load(): drop cells whose perturbation is not in the GO graph
        in_go = adata.obs["condition"].apply(lambda c: filter_pert_in_go(c, pert_data.pert_names)).to_numpy()
        pert_data.adata = adata = adata[in_go].copy()
        pert_data.gene_names = adata.var["gene_name"]
        pert_data.node_map = {g: i for i, g in enumerate(adata.var["gene_name"])}
        pert_data.dataloader = None  # training only
        pert_data.set2conditions = None

        if len(pert_data.pert_names) != config["num_perts"] or adata.n_vars != config["num_genes"]:
            raise AdapterError(
                f"checkpoint expects {config['num_perts']} perturbation genes x {config['num_genes']} genes, "
                f"data gives {len(pert_data.pert_names)} x {adata.n_vars}"
            )

        device = self.ctx.device if torch.cuda.is_available() else "cpu"
        if config.get("uncertainty") or config.get("cell_fitness_pred"):
            raise AdapterError("checkpoints trained with uncertainty / cell-fitness heads are not supported")
        gears = GEARS(pert_data, device=device)
        # GEARS.load_pretrained(), except for the state-dict filter below.
        gears.model_initialize(**{k: v for k, v in config.items() if k not in ("device", "num_genes", "num_perts")})
        state = torch.load(ckpt_dir / "model.pt", map_location="cpu")
        state = {k.removeprefix("module."): v for k, v in state.items()}
        # The official checkpoint was saved by a GEARS version that always built a
        # cell-fitness head; it is unused (cell_fitness_pred=False) and no longer exists
        # in the model class, so strict loading rejects it. Everything else must match.
        state = {k: v for k, v in state.items() if not k.startswith("cell_fitness_mlp.")}
        gears.model.load_state_dict(state, strict=True)
        gears.best_model = gears.model

        self.model = gears.best_model.eval()
        self.device = device
        self.dataset = dataset
        self.genes = [str(g) for g in gears.gene_list]
        self.pert_index = {str(p): i for i, p in enumerate(gears.pert_list)}
        conditions = adata.obs["condition"].astype(str)
        self.cell_types = sorted(adata.obs["cell_type"].astype(str).unique()) if "cell_type" in adata.obs else []
        self.trained_genes = {g for c in conditions.unique() for g in c.split("+") if g != "ctrl"}
        # all control cells, dense, on the device: 7,353 x 5,054 float32 = 142 MB
        ctrl = adata.X[(conditions == "ctrl").to_numpy()]
        ctrl = ctrl.toarray() if hasattr(ctrl, "toarray") else np.asarray(ctrl)
        self.ctrl = torch.tensor(ctrl, dtype=torch.float32, device=device)
        self.n_ctrl = int(self.ctrl.shape[0])
        self.batch_index = torch.arange(BATCH_CELLS, device=device).repeat_interleave(len(self.genes))

    def preprocess(self, request: InferenceRequest) -> dict[str, Any]:
        return {
            "perturbations": parse_perturbations(request, self.pert_index),
            "top_k": int_param(request, "top_k", 20, 0, 500),
            "seed": int_param(request, "seed", 0, 0, 2**32 - 1),
            "n_control_cells": int_param(request, "n_control_cells", 300, 1, self.n_ctrl),
        }

    def infer(self, model_inputs: dict[str, Any], request: InferenceRequest) -> dict[str, Any]:
        import numpy as np
        import torch

        perturbations = model_inputs["perturbations"]
        n, n_genes = model_inputs["n_control_cells"], len(self.genes)
        # Same draw as `np.random.seed(seed); GEARS.predict([p])`. Every perturbation in the
        # request starts from the same control cells, so rows are comparable with each other
        # and a prediction does not depend on what else was requested.
        cells = np.random.RandomState(model_inputs["seed"]).randint(0, self.n_ctrl, n)
        x = self.ctrl[torch.as_tensor(cells, device=self.device)]

        pred = np.empty((len(perturbations), n_genes), dtype=np.float32)
        with torch.no_grad():
            for row, genes in enumerate(perturbations):
                idx = [self.pert_index[g] for g in genes]
                total = torch.zeros(n_genes, dtype=torch.float64, device=self.device)
                for start in range(0, n, BATCH_CELLS):
                    xb = x[start:start + BATCH_CELLS]
                    b = xb.shape[0]
                    batch = SimpleNamespace(x=xb.reshape(-1, 1), pert_idx=[idx] * b,
                                            batch=self.batch_index[: b * n_genes])
                    total += self.model(batch).sum(dim=0, dtype=torch.float64)
                pred[row] = (total / n).float().cpu().numpy()

        return {
            "names": [perturbation_name(g) for g in perturbations],
            "genes": self.genes,
            "pred": pred,
            "control_mean": x.mean(dim=0, dtype=torch.float64).float().cpu().numpy(),
            "novel_genes": sorted({g for genes in perturbations for g in genes if g not in self.trained_genes}),
            "n_control_cells": n,
            "seed": model_inputs["seed"],
            "dataset": self.dataset,
            "cell_types": self.cell_types,
            "top_k": model_inputs["top_k"],
        }

    def postprocess(self, raw: dict[str, Any], request: InferenceRequest) -> InferenceResult:
        return build_result(raw, request, top_k=raw["top_k"])
