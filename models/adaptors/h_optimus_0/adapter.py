"""H-optimus-0 (bioptimus/H-optimus-0): ViT-g/14 H&E tile encoder, 1536-d embeddings."""
from __future__ import annotations

from typing import Any

from fm_serve.adaptors import AdapterError, InferenceRequest, InferenceResult, ModelAdapter
from postprocessing import embeddings_result
from preprocessing import TileDataset, check_tiles, collect_tiles


class HOptimus0Adapter(ModelAdapter):
    tasks = ("embed",)

    def load(self) -> None:
        import timm
        import torch
        from torchvision import transforms

        folder = self.ctx.weight("main")
        # ``local-dir:`` builds the architecture from the folder's config.json, the same
        # way ``hf-hub:bioptimus/H-optimus-0`` does from the Hub. The weights are loaded
        # here, strictly, rather than through timm's local-dir weight lookup.
        model = timm.create_model(
            f"local-dir:{folder}",
            pretrained=False,
            init_values=1e-5,
            dynamic_img_size=False,
            **self.ctx.params.get("create_kwargs", {}),
        )
        if (folder / "model.safetensors").is_file():
            from safetensors.torch import load_file

            state_dict = load_file(folder / "model.safetensors")
        else:
            state_dict = torch.load(folder / "pytorch_model.bin", map_location="cpu", weights_only=True)
        # timm's hub loader passes the checkpoint through this filter first (it converts
        # original DINOv2 key names and is a no-op for timm-format checkpoints)
        from timm.models.vision_transformer import checkpoint_filter_fn

        model.load_state_dict(checkpoint_filter_fn(state_dict, model), strict=True)
        self.model = model.to(self.ctx.device).eval()
        if self.model.num_features != self.ctx.params["embedding_dim"]:
            raise AdapterError(f"expected {self.ctx.params['embedding_dim']}-d features, got {self.model.num_features}")
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=self.ctx.params["mean"], std=self.ctx.params["std"]),
        ])
        self.torch = torch

    def preprocess(self, request: InferenceRequest) -> Any:
        paths = collect_tiles(request)
        check_tiles(paths, resize=bool(request.param("resize", False)))
        return paths

    def infer(self, model_inputs: list[str], request: InferenceRequest) -> Any:
        torch = self.torch
        dataset = TileDataset(model_inputs, self.transform)
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=int(request.param("batch_size", self.ctx.params.get("batch_size", 64))),
            num_workers=int(request.param("num_workers", 4)),
            shuffle=False,
        )
        on_gpu = self.ctx.device == "cuda"
        chunks = []
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=on_gpu):
            for batch in loader:
                chunks.append(self.model(batch.to(self.ctx.device, non_blocking=True)).float().cpu())
        embeddings = torch.cat(chunks).numpy()
        if embeddings.ndim != 2 or embeddings.shape[1] != self.ctx.params["embedding_dim"]:
            raise AdapterError(f"unexpected model output shape {embeddings.shape}")
        return embeddings, model_inputs

    def postprocess(self, raw: Any, request: InferenceRequest) -> InferenceResult:
        embeddings, paths = raw
        return embeddings_result(embeddings, paths, {"precision": "fp16 autocast"}, request)
