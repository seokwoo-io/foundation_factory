"""Smallest possible adapter. See models/adaptors/* for real ones."""
from __future__ import annotations

import json
import os
import time

from fm_serve.adaptors import Artifact, InferenceRequest, InferenceResult, InvalidInput, ModelAdapter


class EchoAdapter(ModelAdapter):
    tasks = ("echo",)

    def load(self) -> None:
        if self.ctx.params.get("fail_on_load"):
            raise RuntimeError("fail_on_load is set")
        self.prefix = self.ctx.params.get("prefix", "")

    def preprocess(self, request: InferenceRequest) -> str:
        text = request.require_input("text")
        if not isinstance(text, str):
            raise InvalidInput("inputs.text must be a string")
        return text

    def infer(self, model_inputs: str, request: InferenceRequest) -> str:
        time.sleep(float(request.param("sleep_s", 0)))
        return self.prefix + model_inputs * int(request.param("repeat", 1))

    def postprocess(self, raw: str, request: InferenceRequest) -> InferenceResult:
        path = request.output_dir / "echo.json"
        path.write_text(json.dumps({"text": raw}))
        return InferenceResult(
            outputs={"text": raw},
            artifacts=[Artifact(name="echo", path=str(path), format="json")],
            metadata={"pid": os.getpid(), "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "")},
        )
