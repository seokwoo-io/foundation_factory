"""Hibou (histai/hibou-b, histai/hibou-L): DINOv2-with-registers H&E / IHC tile encoders."""
from __future__ import annotations

import os
from typing import Any

from fm_serve.adaptors import AdapterError, InferenceRequest, InferenceResult, ModelAdapter
from postprocessing import embeddings_result
from preprocessing import collect_tiles, load_images


class HibouAdapter(ModelAdapter):
    tasks = ("embed",)

    def load(self) -> None:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")  # everything is in the local weights directory
        import torch
        from transformers import AutoImageProcessor, AutoModel

        path = str(self.ctx.weight("main"))
        # The repo ships its own model class (modeling_dinov2.py), hence trust_remote_code;
        # the code that runs is the pinned revision downloaded with the weights.
        self.processor = AutoImageProcessor.from_pretrained(path, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(path, trust_remote_code=True).to(self.ctx.device).eval()
        if self.model.config.hidden_size != self.ctx.params["embedding_dim"]:
            raise AdapterError(
                f"expected {self.ctx.params['embedding_dim']}-d features, got {self.model.config.hidden_size}"
            )
        self.torch = torch

    def preprocess(self, request: InferenceRequest) -> Any:
        return collect_tiles(request)

    def infer(self, model_inputs: list[str], request: InferenceRequest) -> Any:
        torch = self.torch
        batch_size = int(request.param("batch_size", self.ctx.params.get("batch_size", 64)))
        chunks = []
        with torch.inference_mode():
            for start in range(0, len(model_inputs), batch_size):
                images = load_images(model_inputs[start:start + batch_size])
                # the model's processor: resize to 224 (bicubic), centre-crop, Hibou mean/std
                batch = self.processor(images=images, return_tensors="pt").to(self.ctx.device)
                chunks.append(self.model(**batch).pooler_output.float().cpu())
        return torch.cat(chunks).numpy(), model_inputs

    def postprocess(self, raw: Any, request: InferenceRequest) -> InferenceResult:
        embeddings, paths = raw
        return embeddings_result(embeddings, paths, {"pooling": "pooler_output", "precision": "fp32"}, request)
