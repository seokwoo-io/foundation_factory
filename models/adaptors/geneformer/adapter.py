"""Geneformer (ctheodoris/Geneformer): rank-value encoded single-cell transformer, cell embeddings."""
from __future__ import annotations

import sys
from typing import Any

from fm_serve.adaptors import AdapterError, InferenceRequest, InferenceResult, InvalidInput, ModelAdapter
from postprocessing import embeddings_result
from preprocessing import ORDER_KEY, tokenize


class GeneformerAdapter(ModelAdapter):
    tasks = ("embed",)

    def load(self) -> None:
        import torch

        if self.ctx.device != "cuda" or not torch.cuda.is_available():
            raise AdapterError("Geneformer's embedding code is CUDA-only")
        # the geneformer package (code + gene dictionaries) is shipped as a weight
        sys.path.insert(0, str(self.ctx.weight("code")))
        from geneformer import TranscriptomeTokenizer
        from geneformer import perturber_utils as pu

        self.version = self.ctx.params["model_version"]  # V1 (30M corpus) | V2 (104M corpus)
        model_dir = self.ctx.weight("main") / self.ctx.params["subfolder"]
        self.model = pu.load_model("Pretrained", 0, str(model_dir), mode="eval")
        self.n_layers = pu.quant_layers(self.model)
        # model_version selects dictionaries, input size (2048 / 4096) and special tokens
        self.tokenizer = TranscriptomeTokenizer(
            custom_attr_name_dict={ORDER_KEY: ORDER_KEY},
            nproc=int(self.ctx.params.get("tokenizer_nproc", 4)),
            model_version=self.version,
        )
        self.token_gene_dict = {v: k for k, v in self.tokenizer.gene_token_dict.items()}
        self.pad_token_id = self.tokenizer.gene_token_dict["<pad>"]

    def preprocess(self, request: InferenceRequest) -> Any:
        return tokenize(request, self.tokenizer)

    def infer(self, model_inputs: Any, request: InferenceRequest) -> Any:
        import numpy as np
        from geneformer.emb_extractor import get_embs

        dataset, obs_names, info = model_inputs
        # V2 has a <cls> token; V1 does not and is mean-pooled over genes
        emb_mode = request.param("emb_mode", "cls" if self.version == "V2" else "cell")
        if emb_mode not in ("cls", "cell") or (emb_mode == "cls" and self.version == "V1"):
            raise InvalidInput(f"emb_mode '{emb_mode}' is not available for Geneformer {self.version}")
        emb_layer = int(request.param("emb_layer", -1))  # library convention: 0 = last layer, -1 = second to last
        if emb_layer not in (0, -1):
            raise InvalidInput("emb_layer must be 0 (last layer) or -1 (second to last)")

        dataset = dataset.sort("length", reverse=True)  # longest first: similar lengths share a batch
        cell_index = np.asarray(dataset[ORDER_KEY])
        embs = get_embs(
            model=self.model,
            filtered_input_data=dataset,
            emb_mode=emb_mode,
            layer_to_quant=self.n_layers + emb_layer,
            pad_token_id=self.pad_token_id,
            forward_batch_size=int(request.param("batch_size", self.ctx.params.get("batch_size", 50))),
            token_gene_dict=self.token_gene_dict,
            silent=True,
        )
        info = {**info, "emb_mode": emb_mode, "emb_layer": emb_layer, "model_version": self.version,
                "subfolder": self.ctx.params["subfolder"]}
        return embs.float().cpu().numpy(), cell_index, obs_names, info

    def postprocess(self, raw: Any, request: InferenceRequest) -> InferenceResult:
        embeddings, cell_index, obs_names, info = raw
        return embeddings_result(embeddings, cell_index, obs_names, info, request)
