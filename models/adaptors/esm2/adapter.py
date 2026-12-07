"""ESM-2 (facebook/esm2_*): protein language model, sequence and residue embeddings."""
from __future__ import annotations

from typing import Any

from fm_serve.adaptors import AdapterError, InferenceRequest, InferenceResult, InvalidInput, ModelAdapter
from postprocessing import embeddings_result
from preprocessing import collect_sequences


class Esm2Adapter(ModelAdapter):
    tasks = ("embed",)

    def load(self) -> None:
        import torch
        from transformers import AutoTokenizer, EsmModel

        folder = next(iter(self.ctx.weights.values()))  # one weight per variant, named after it
        self.tokenizer = AutoTokenizer.from_pretrained(folder)
        # EsmModel drops the masked-LM head: we only want hidden states.
        model = EsmModel.from_pretrained(folder, add_pooling_layer=False)
        self.model = model.to(self.ctx.device).eval()
        hidden = self.model.config.hidden_size
        if hidden != self.ctx.params["hidden_dim"]:
            raise AdapterError(f"expected {self.ctx.params['hidden_dim']}-d hidden states, got {hidden}")
        self.n_layers = int(self.model.config.num_hidden_layers)
        self.torch = torch

    def preprocess(self, request: InferenceRequest) -> Any:
        pairs = collect_sequences(request, int(self.ctx.params.get("max_residues", 1022)))
        pooling = str(request.param("pooling", "mean"))
        if pooling not in ("mean", "cls"):
            raise InvalidInput("params.pooling must be 'mean' or 'cls'")
        layer = request.param("layer")
        if layer is not None:
            layer = int(layer)
            if not 0 <= layer <= self.n_layers:
                raise InvalidInput(f"params.layer must be between 0 (embeddings) and {self.n_layers} (last layer)")
        return pairs, pooling, layer

    def infer(self, model_inputs: Any, request: InferenceRequest) -> Any:
        torch = self.torch
        pairs, pooling, layer = model_inputs
        batch_size = int(request.param("batch_size", self.ctx.params.get("batch_size", 8)))
        per_residue = bool(request.param("per_residue", False))
        on_gpu = self.ctx.device == "cuda"
        eos_id = self.tokenizer.eos_token_id

        pooled_chunks, residue_mats = [], []
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=on_gpu):
            for start in range(0, len(pairs), batch_size):
                seqs = [s for _, s in pairs[start:start + batch_size]]
                enc = self.tokenizer(seqs, padding=True, return_tensors="pt").to(self.ctx.device)
                out = self.model(**enc, output_hidden_states=layer is not None)
                h = out.hidden_states[layer] if layer is not None else out.last_hidden_state
                h = h.float()
                # residue mask: attention mask minus <cls> (position 0) and <eos>
                mask = enc["attention_mask"].clone()
                mask[:, 0] = 0
                mask[enc["input_ids"] == eos_id] = 0
                if pooling == "cls":
                    pooled_chunks.append(h[:, 0, :].cpu())
                else:
                    m = mask.unsqueeze(-1).to(h.dtype)
                    pooled_chunks.append(((h * m).sum(1) / m.sum(1).clamp(min=1)).cpu())
                if per_residue:
                    for i, seq in enumerate(seqs):
                        residue_mats.append(h[i, 1:1 + len(seq), :].cpu().numpy())
        pooled = torch.cat(pooled_chunks).numpy()
        if pooled.shape != (len(pairs), self.ctx.params["hidden_dim"]):
            raise AdapterError(f"unexpected embedding shape {pooled.shape}")
        info = {"pooling": pooling, "layer": self.n_layers if layer is None else layer,
                "precision": "fp16 autocast" if on_gpu else "fp32", "special_tokens_excluded": True}
        return pooled, (residue_mats if per_residue else None), pairs, info

    def postprocess(self, raw: Any, request: InferenceRequest) -> InferenceResult:
        pooled, residue_mats, pairs, info = raw
        return embeddings_result(pooled, residue_mats, pairs, info, request)
