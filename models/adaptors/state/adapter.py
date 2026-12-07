"""Arc Institute State: State Embedding (SE) and State Transition (ST).

One manifest, several variants. ``params.kind`` (set per variant) decides what is
loaded and which task the instance serves:

    kind=se  -> task ``embed``                 state.emb.inference.Inference (Python API)
    kind=st  -> task ``predict_perturbation``  StateTransitionPerturbationModel

Both models are loaded once and stay on the GPU between requests. The ST loop is
the one from ``state tx infer`` (state/_cli/_tx/_infer.py), which only exists as
a CLI function that reloads the checkpoint on every call; it is re-implemented
here against the already-loaded model, with the same control sampling (same RNG
stream for the same seed) and the same clipping.
"""
from __future__ import annotations

import os
import pickle
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fm_serve.adaptors import AdapterError, InferenceRequest, InferenceResult, InvalidInput, ModelAdapter

from postprocessing import embed_result, st_result
from preprocessing import STInputs, offline_env, prepare_embed, prepare_st

TASK_OF_KIND = {"se": "embed", "st": "predict_perturbation"}


@contextmanager
def _reuse_checkpoint(path: Path, checkpoint: dict[str, Any]):
    """Within the block, ``torch.load`` of `path` returns the already-loaded `checkpoint`."""
    import torch

    original = torch.load
    target = os.path.realpath(path)

    def load(f, *args, **kwargs):
        name = f if isinstance(f, (str, os.PathLike)) else getattr(f, "name", None)
        if isinstance(name, (str, os.PathLike)) and os.path.realpath(name) == target:
            return checkpoint
        return original(f, *args, **kwargs)

    torch.load = load
    try:
        yield
    finally:
        torch.load = original


@dataclass
class STAssets:
    """What `state tx infer` reads from the run directory."""

    run_dir: Path
    pert_col: str
    control_pert: str
    celltype_col: str | None
    batch_col: str | None
    embed_key: str
    output_space: str
    input_dim: int
    cell_set_len: int
    uses_batch_encoder: bool
    pert_onehot_map: dict[Any, Any]
    pert_to_key: dict[str, Any]
    pert_names: list[str]
    batch_to_idx: dict[str, int]
    batch_examples: list[str]
    gene_names: list[str] | None


class StateAdapter(ModelAdapter):
    tasks = ("embed", "predict_perturbation")

    # -- lifecycle ---------------------------------------------------------
    def load(self) -> None:
        offline_env()
        self.kind = str(self.ctx.params.get("kind", "se"))
        if self.kind not in TASK_OF_KIND:
            raise AdapterError(f"params.kind must be 'se' or 'st', got '{self.kind}'")
        if self.kind == "se":
            self._load_se()
        else:
            self._load_st()

    def _load_se(self) -> None:
        import torch
        from omegaconf import OmegaConf
        from state.emb.inference import Inference

        folder = self.ctx.weight("se")
        ckpt_path = folder / str(self.ctx.params.get("checkpoint", "se600m_epoch16.ckpt"))
        pe_path = folder / "protein_embeddings.pt"
        for p in (ckpt_path, pe_path):
            if not p.is_file():
                raise AdapterError(f"missing weight file {p}; run `fm-serve download {self.ctx.model_id}`")
        protein_embeds = torch.load(pe_path, weights_only=False, map_location="cpu")

        # `state emb transform` uses the config embedded in the checkpoint, and Inference.load_model
        # would deserialise the 11.5 GB file twice (config, then weights + optimizer state). Read it
        # once through a memory map and hand that same object to Lightning's loader.
        cfg, head = None, None
        try:
            head = torch.load(ckpt_path, map_location="cpu", weights_only=False, mmap=True)
            hp = head.get("hyper_parameters") or {}
            if "cfg_yaml" in head:
                cfg = OmegaConf.create(head["cfg_yaml"])
            elif "cfg_yaml" in hp:
                cfg = OmegaConf.create(hp["cfg_yaml"])
            elif hp.get("cfg") is not None:
                cfg = OmegaConf.create(hp["cfg"])
            for key in ("optimizer_states", "lr_schedulers"):  # never used for inference
                head.pop(key, None)
        except Exception:
            cfg, head = None, None  # fall back to State's own (slower) path

        self.inference = Inference(cfg=cfg, protein_embeds=protein_embeds)
        self.load_path = "single mmap read" if cfg is not None and head is not None else "state default"
        if cfg is not None and head is not None:
            with _reuse_checkpoint(ckpt_path, head):
                self.inference.load_model(str(ckpt_path))
        else:
            self.inference.load_model(str(ckpt_path))
        del head
        if self.ctx.device == "cuda" and torch.cuda.is_available():
            self.inference.model.to("cuda")
        self.inference.model.eval()
        self.protein_genes = set(protein_embeds.keys())
        self.checkpoint_name = ckpt_path.name

    def _load_st(self) -> None:
        import torch
        import yaml
        from state.tx.models.state_transition import StateTransitionPerturbationModel

        weight_names = [n for n in self.ctx.weights if n.startswith("st")]
        if len(weight_names) != 1:
            raise AdapterError(f"expected exactly one 'st*' weight for an ST variant, have {sorted(self.ctx.weights)}")
        run_dir = self.ctx.weight(weight_names[0]) / str(self.ctx.params.get("run_dir", "."))
        ckpt_path = run_dir / str(self.ctx.params.get("checkpoint", "checkpoints/final.ckpt"))
        for p in (run_dir / "config.yaml", run_dir / "var_dims.pkl", run_dir / "pert_onehot_map.pt", ckpt_path):
            if not p.is_file():
                raise AdapterError(f"missing weight file {p}; run `fm-serve download {self.ctx.model_id} --variant {self.ctx.variant}`")

        cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
        data_kwargs = (cfg.get("data") or {}).get("kwargs") or {}
        with open(run_dir / "var_dims.pkl", "rb") as fh:
            var_dims = pickle.load(fh)
        pert_onehot_map = torch.load(run_dir / "pert_onehot_map.pt", weights_only=False, map_location="cpu")
        batch_map = self._load_map(run_dir, "batch_onehot_map")

        device = "cuda" if self.ctx.device == "cuda" and torch.cuda.is_available() else "cpu"
        model = StateTransitionPerturbationModel.load_from_checkpoint(str(ckpt_path), map_location=device)
        model.to(device).eval()
        self.model = model

        batch_to_idx: dict[str, int] = {}
        for key, value in (batch_map or {}).items():
            if torch.is_tensor(value) and value.ndim == 1:
                batch_to_idx[str(key)] = int(torch.argmax(value).item())
            elif hasattr(value, "argmax") and getattr(value, "ndim", 0) == 1:
                batch_to_idx[str(key)] = int(value.argmax())
            elif isinstance(value, int):
                batch_to_idx[str(key)] = value
        gene_names = var_dims.get("gene_names")
        embed_key = str(self.ctx.params.get("embed_key") or data_kwargs.get("embed_key") or "X_state")
        self.st = STAssets(
            run_dir=run_dir,
            pert_col=str(data_kwargs.get("pert_col", "gene")),
            control_pert=str(data_kwargs.get("control_pert", "non-targeting")),
            celltype_col=data_kwargs.get("cell_type_key"),
            batch_col=data_kwargs.get("batch_col"),
            embed_key=embed_key,
            output_space=str(getattr(model, "output_space", data_kwargs.get("output_space", "gene"))),
            input_dim=int(var_dims["input_dim"]),
            cell_set_len=int(getattr(model, "cell_sentence_len", 256)),
            uses_batch_encoder=getattr(model, "batch_encoder", None) is not None and bool(batch_to_idx),
            pert_onehot_map=pert_onehot_map,
            pert_to_key={str(k): k for k in pert_onehot_map},
            pert_names=[str(k) for k in pert_onehot_map],
            batch_to_idx=batch_to_idx,
            batch_examples=list(batch_to_idx)[:5],
            gene_names=None if gene_names is None else [str(g) for g in gene_names],
        )
        self.pert_dim = int(var_dims["pert_dim"])
        self.checkpoint_name = f"{self.ctx.params.get('run_dir', '.')}/{self.ctx.params.get('checkpoint')}"

    @staticmethod
    def _load_map(run_dir: Path, basename: str) -> dict[Any, Any] | None:
        import torch

        for suffix in (".torch", ".pt", ".pkl"):
            path = run_dir / f"{basename}{suffix}"
            if not path.is_file():
                continue
            if suffix == ".pkl":
                with open(path, "rb") as fh:
                    return pickle.load(fh)
            return torch.load(path, map_location="cpu", weights_only=False)
        return None

    # -- inference ---------------------------------------------------------
    def preprocess(self, request: InferenceRequest) -> Any:
        served = TASK_OF_KIND[self.kind]
        if request.task != served:
            hint = (
                "use an ST variant, e.g. variant 'st-se-replogle-k562' (input: the 'embedded_h5ad' from "
                "`embed` with write_h5ad=true) or 'st-hvg-replogle-k562'"
                if request.task == "predict_perturbation"
                else "use the default variant 'se-600m'"
            )
            raise InvalidInput(
                f"variant '{self.ctx.variant}' of {self.ctx.model_id} is a State "
                f"{'Embedding' if self.kind == 'se' else 'Transition'} checkpoint and serves task '{served}' only; "
                f"for task '{request.task}' {hint}."
            )
        if self.kind == "se":
            return prepare_embed(request, self.protein_genes)
        return prepare_st(request, self.st)

    def infer(self, model_inputs: Any, request: InferenceRequest) -> Any:
        self._t0 = time.time()
        if self.kind == "se":
            return self._infer_se(model_inputs, request)
        return self._infer_st(model_inputs)

    def _infer_se(self, inp: dict[str, Any], request: InferenceRequest) -> dict[str, Any]:
        import torch

        out_path = None
        if inp["write_h5ad"]:
            request.output_dir.mkdir(parents=True, exist_ok=True)
            out_path = str(request.output_dir / "embedded.h5ad")
        # gene sampling inside State's collator is random; seed it so a request is reproducible
        torch.manual_seed(inp["seed"])
        embeddings = self.inference.encode_adata(
            input_adata_path=inp["path"],
            output_adata_path=out_path,
            emb_key=inp["embed_key"],
            batch_size=inp["batch_size"],
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return {**inp, "embeddings": embeddings, "h5ad_path": out_path}

    def _infer_st(self, inp: STInputs) -> dict[str, Any]:
        import numpy as np
        import torch

        st, model = self.st, self.model
        device = next(model.parameters()).device
        rng = np.random.RandomState(inp.seed)
        n = len(inp.src_idx)
        gene_space = st.output_space in {"gene", "all"}
        # `state tx infer` keeps decoded expression only when the inputs are embeddings
        want_decoded = gene_space and inp.embed_key != "X_hvg"

        control_key = st.pert_to_key.get(inp.control_pert)
        if control_key is not None:
            default_vec = st.pert_onehot_map[control_key].float()
        else:
            default_vec = torch.zeros(self.pert_dim, dtype=torch.float32)
            default_vec[0] = 1.0

        preds_all: Any = None
        genes_all: Any = None
        with torch.no_grad():
            for g in np.unique(inp.group_labels):
                grp_idx = np.where(inp.group_labels == g)[0]
                pool = inp.ctrl_pools[str(g)]
                grp_perts = inp.pert_names[grp_idx]
                for p in np.unique(grp_perts):
                    idxs = grp_idx[grp_perts == p]
                    key = st.pert_to_key.get(str(p))
                    vec = st.pert_onehot_map[key].float() if key is not None else default_vec
                    for start in range(0, len(idxs), inp.cell_set_len):
                        window = idxs[start:start + inp.cell_set_len]
                        sampled = rng.choice(pool, size=len(window), replace=True)
                        batch = {
                            "ctrl_cell_emb": torch.tensor(inp.features[sampled, :], dtype=torch.float32, device=device),
                            "pert_emb": vec.unsqueeze(0).repeat(len(window), 1).to(device),
                            "pert_name": [str(p)] * len(window),
                        }
                        if st.uses_batch_encoder and inp.batch_indices is not None:
                            batch["batch"] = torch.tensor(inp.batch_indices[window], dtype=torch.long, device=device)
                        out = model.predict_step(batch, batch_idx=0, padded=False)
                        preds = out["preds"].detach().float().cpu().numpy().reshape(len(window), -1)
                        if preds_all is None:
                            preds_all = np.zeros((n, preds.shape[1]), dtype=np.float32)
                        preds_all[window] = preds
                        decoded = out.get("pert_cell_counts_preds") if want_decoded else None
                        if decoded is not None:
                            decoded = decoded.detach().float().cpu().numpy().reshape(len(window), -1)
                            if genes_all is None:
                                genes_all = np.zeros((n, decoded.shape[1]), dtype=np.float32)
                            genes_all[window] = decoded
        if preds_all is None:
            raise AdapterError("no cells were simulated")
        preds_are_genes = gene_space and inp.embed_key == "X_hvg"
        if preds_are_genes:
            np.clip(preds_all, 0.0, 14.0, out=preds_all)
        if genes_all is not None:
            np.clip(genes_all, 0.0, 14.0, out=genes_all)
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return {"inputs": inp, "preds": preds_all, "gene_preds": genes_all, "preds_are_genes": preds_are_genes,
                "gene_names": st.gene_names}

    def postprocess(self, raw: Any, request: InferenceRequest) -> InferenceResult:
        metadata = {
            "model": self.ctx.model_id,
            "variant": self.ctx.variant,
            "checkpoint": self.checkpoint_name,
            "infer_s": round(time.time() - self._t0, 2),
        }
        if self.kind == "se":
            metadata["checkpoint_load"] = self.load_path
            return embed_result(raw, request, metadata)
        return st_result(raw, request, metadata)
