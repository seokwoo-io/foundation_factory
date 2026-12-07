"""Tahoe-x1 (tahoebio/Tahoe-x1): single-cell foundation model, cell embeddings."""
from __future__ import annotations

from typing import Any

from fm_serve.adaptors import AdapterError, InferenceRequest, InferenceResult, ModelAdapter
from postprocessing import embeddings_result
from preprocessing import prepare_adata


class TahoeX1Adapter(ModelAdapter):
    # `embed` is the original task and its behaviour is unchanged. The latent
    # tasks were added for layer-wise intervention work; the gradient loop has
    # to run in this process because a gradient cannot cross the sandbox
    # boundary back to the caller. See latent.py.
    tasks = ("embed", "hidden_states", "layer_report", "optimize_intervention")

    def load(self) -> None:
        import torch
        from omegaconf import OmegaConf as om
        from safetensors.torch import load_file
        from tahoe_x1.model import ComposerTX
        from tahoe_x1.tokenizer import GeneVocab

        if self.ctx.device != "cuda" or not torch.cuda.is_available():
            raise AdapterError("Tahoe-x1 needs a CUDA GPU (flash-attention only)")
        size = self.ctx.params["model_size"]
        folder = self.ctx.weight("main") / f"{size}-model"

        # Same steps as ComposerTX.from_hf, reading from the local weights
        # directory instead of the Hub.
        self.vocab = GeneVocab.from_file(folder / "vocab.json")
        collator_cfg = om.load(folder / "collator_config.yml")
        model_cfg = om.load(folder / "model_config.yml")
        if model_cfg["attn_config"]["attn_impl"] == "triton":
            model_cfg["attn_config"]["attn_impl"] = "flash"
            model_cfg["attn_config"]["use_attn_mask"] = False
        model_cfg["do_mlm"] = False
        model_cfg["return_gene_embeddings"] = False
        strict = True
        if collator_cfg.get("use_chem_token", False):  # 3b: drop the drug encoder for embedding
            collator_cfg["use_chem_token"] = False
            del model_cfg["chemical_encoder"]
            del collator_cfg["drug_to_id_path"]
            strict = False

        composer = ComposerTX(model_config=model_cfg, collator_config=collator_cfg)
        missing, unexpected = composer.load_state_dict(load_file(folder / "model.safetensors"), strict=strict)
        if missing or [k for k in unexpected if "chem" not in k]:
            raise AdapterError(f"checkpoint mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
        # get_batch_embeddings calls the inner TXModel, not the Composer wrapper
        self.model = composer.model.to("cuda").eval()
        self.model_cfg, self.collator_cfg = model_cfg, collator_cfg

    def preprocess(self, request: InferenceRequest) -> Any:
        return prepare_adata(request, self.vocab)

    def infer(self, model_inputs: Any, request: InferenceRequest) -> Any:
        if request.task != "embed":
            # The latent tasks produce their own InferenceResult: they need the
            # model object itself (hooks, autograd), not a detached output.
            return self._infer_latent(model_inputs, request)
        return self._infer_embed(model_inputs, request)

    def _infer_latent(self, model_inputs: Any, request: InferenceRequest) -> Any:
        import latent

        adata, info = model_inputs
        args = (self.model, self.vocab, self.model_cfg, self.collator_cfg, adata)
        if request.task == "hidden_states":
            return latent.run_hidden_states(*args, info, request)
        if request.task == "optimize_intervention":
            return latent.run_optimize_intervention(*args, info, request)
        if request.task == "layer_report":
            from fm_serve.adaptors import InferenceResult

            desc = latent.layer_descriptor(self.model)
            check = latent.verify_cls_identity(
                self.model, self.vocab, self.model_cfg, self.collator_cfg, adata, request
            )
            tree = latent.module_tree(
                self.model, max_depth=int(request.param("module_depth", 3))
            )
            return InferenceResult(
                outputs={**desc, "cls_identity_check": check, "module_tree": tree},
                metadata={**info, "objectives": latent.OBJECTIVES},
            )
        raise AdapterError(f"unhandled task '{request.task}'")

    def _infer_embed(self, model_inputs: Any, request: InferenceRequest) -> Any:
        import torch
        from tahoe_x1.tasks import get_batch_embeddings

        adata, info = model_inputs
        # The collator samples genes at random (cells above the context length are
        # subsampled, shorter ones are padded with random unexpressed genes), so
        # embeddings vary between runs unless seeded.
        seed = int(request.param("seed", 0))
        torch.manual_seed(seed)
        workers = int(request.param("num_workers", 4))
        embeddings = get_batch_embeddings(
            adata=adata,
            model=self.model,
            vocab=self.vocab,
            model_cfg=self.model_cfg,
            collator_cfg=self.collator_cfg,
            gene_ids=adata.var["id_in_vocab"].to_numpy(),
            batch_size=int(request.param("batch_size", self.ctx.params.get("batch_size", 64))),
            num_workers=workers,
            prefetch_factor=8 if workers else None,
            # the library default is "all genes"; the model was trained with this context length
            max_length=int(request.param("max_length", self.collator_cfg["max_length"])),
            return_gene_embeddings=False,
        )
        return embeddings, adata.obs_names, {**info, "model_size": self.ctx.params["model_size"], "seed": seed}

    def postprocess(self, raw: Any, request: InferenceRequest) -> InferenceResult:
        if isinstance(raw, InferenceResult):
            return raw  # latent tasks already built their response
        embeddings, obs_names, info = raw
        return embeddings_result(embeddings, obs_names, info, request)
