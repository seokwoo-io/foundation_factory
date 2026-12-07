"""Common execution contract every model adapter implements.

Standard library only: this file is imported inside each model's sandbox.

An adapter turns one model's private API into three steps the worker can call
without knowing anything about the model:

    preprocess(request)  -> model inputs      (models/adaptors/<m>/preprocessing.py)
    infer(model_inputs)  -> raw model output  (the model's own API)
    postprocess(raw)     -> InferenceResult   (models/adaptors/<m>/postprocessing.py)
"""
from __future__ import annotations

import gc
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


class AdapterError(RuntimeError):
    """Model-side failure. Reported to the caller as a 500."""


class InvalidInput(AdapterError):
    """The request cannot be served as given. Reported to the caller as a 422."""


@dataclass
class LoadContext:
    """Everything an adapter needs to load its model."""

    model_id: str
    variant: str | None
    # weight name (manifest ``weights[].name``) -> local directory or file
    weights: dict[str, Path]
    # manifest ``params`` defaults merged with variant ``params``
    params: dict[str, Any]
    device: str  # "cuda" or "cpu"; the sandbox already restricts visible GPUs
    work_dir: Path  # scratch space that lives as long as the instance
    adapter_dir: Path

    def weight(self, name: str = "main") -> Path:
        try:
            return self.weights[name]
        except KeyError:
            raise AdapterError(
                f"weight '{name}' is not declared for {self.model_id}; have {sorted(self.weights)}"
            ) from None


@dataclass
class InferenceRequest:
    request_id: str
    task: str
    # Model-specific payload. Large data is passed by path (e.g. ``h5ad_path``),
    # never inline; the data directory is shared with the sandbox.
    inputs: dict[str, Any]
    params: dict[str, Any]
    output_dir: Path

    def param(self, name: str, default: Any = None) -> Any:
        value = self.params.get(name)
        return default if value is None else value

    def require_input(self, name: str) -> Any:
        if self.inputs.get(name) is None:
            raise InvalidInput(f"inputs.{name} is required for task '{self.task}'")
        return self.inputs[name]


@dataclass
class Artifact:
    """A file written under ``request.output_dir``."""

    name: str
    path: str
    format: str  # npy | h5ad | csv | json | parquet ...
    shape: list[int] | None = None
    description: str = ""


@dataclass
class InferenceResult:
    # Small, JSON-serialisable results returned inline.
    outputs: dict[str, Any] = field(default_factory=dict)
    # Large results, returned by reference.
    artifacts: list[Artifact] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ModelAdapter(ABC):
    """Base class for ``models/adaptors/<model>/adapter.py``."""

    #: tasks this adapter serves; checked before ``preprocess`` is called
    tasks: tuple[str, ...] = ()

    def __init__(self, ctx: LoadContext) -> None:
        self.ctx = ctx

    # -- lifecycle ---------------------------------------------------------
    @abstractmethod
    def load(self) -> None:
        """Load weights onto ``self.ctx.device``. Called once per instance."""

    def unload(self) -> None:
        """Drop model references and release GPU memory."""
        for name, value in list(vars(self).items()):
            if name != "ctx":
                setattr(self, name, None)
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    # -- inference ---------------------------------------------------------
    def preprocess(self, request: InferenceRequest) -> Any:
        return request.inputs

    @abstractmethod
    def infer(self, model_inputs: Any, request: InferenceRequest) -> Any:
        """Run the model's own inference API."""

    @abstractmethod
    def postprocess(self, raw: Any, request: InferenceRequest) -> InferenceResult:
        """Convert the raw model output to the standard response."""

    def run(self, request: InferenceRequest) -> InferenceResult:
        if self.tasks and request.task not in self.tasks:
            raise InvalidInput(
                f"task '{request.task}' is not supported by {self.ctx.model_id}; supported: {list(self.tasks)}"
            )
        model_inputs = self.preprocess(request)
        raw = self.infer(model_inputs, request)
        return self.postprocess(raw, request)
