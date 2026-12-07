"""Agent-facing HTTP API.

An agent's loop is: discover (GET /v1/models) -> run (POST /v1/predict) ->
release (keep_alive_s=0, POST .../unload, or just let the idle TTL expire).
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .. import __version__
from ..manifest import ModelManifest
from ..registry import UnknownModel
from ..runtime import InvalidRequest, ModelRuntime, RuntimeFailure
from ..sandbox import SandboxError
from ..scheduler import InsufficientResources
from ..settings import Settings, load_settings
from ..weights import WeightsError


class PredictRequest(BaseModel):
    model: str
    task: str
    variant: str | None = None
    inputs: dict[str, Any] = Field(default_factory=dict)
    params: dict[str, Any] = Field(default_factory=dict)
    keep_alive_s: float | None = Field(
        None, description="0 = unload right after this request; <0 = keep until unloaded; None = model default"
    )
    request_id: str | None = None


class LoadRequest(BaseModel):
    variant: str | None = None
    keep_alive_s: float | None = None


class UnloadRequest(BaseModel):
    variant: str | None = None
    force: bool = False


class DownloadRequest(BaseModel):
    variant: str | None = None
    force: bool = False


def _summary(runtime: ModelRuntime, m: ModelManifest) -> dict[str, Any]:
    loaded = {i["variant"]: i["state"] for i in runtime.instances() if i["model"] == m.id}
    variants = {}
    for name in m.variants or {None: None}:
        resolved = m.resolve(name)
        variants[name or "default"] = {
            "description": m.variants[name].description if name else "",
            "tasks": resolved.tasks,
            "gpu_memory_mb": resolved.resources.gpu.memory_mb,
            "gpu_count": resolved.resources.gpu.count,
            "weights_downloaded": all(w["present"] or False for w in runtime.weights.status(resolved).values()),
            "state": loaded.get(name, "unloaded"),
        }
    return {
        "id": m.id,
        "name": m.name,
        "category": m.category.value,
        "description": m.description,
        "license": m.license,
        "tasks": {k: v.description for k, v in m.tasks.items()},
        "default_variant": m.default_variant,
        "variants": variants,
    }


def create_app(settings: Settings | None = None, runtime: ModelRuntime | None = None) -> FastAPI:
    settings = settings or load_settings()
    runtime = runtime or ModelRuntime(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        runtime.start_reaper()
        yield
        runtime.shutdown()  # never leave workers holding GPUs

    app = FastAPI(title="fm-serve", version=__version__, lifespan=lifespan,
                  description="Agent-facing Model Execution Plane")
    app.state.runtime = runtime

    def _error(status: int):
        async def handler(_: Request, exc: Exception) -> JSONResponse:
            message = exc.args[0] if isinstance(exc, KeyError) and exc.args else str(exc)
            return JSONResponse(status_code=status,
                                content={"status": "error", "error": {"type": type(exc).__name__, "message": message}})
        return handler

    app.add_exception_handler(UnknownModel, _error(404))
    app.add_exception_handler(KeyError, _error(404))  # unknown variant
    app.add_exception_handler(InvalidRequest, _error(422))
    app.add_exception_handler(InsufficientResources, _error(503))
    app.add_exception_handler(WeightsError, _error(424))
    app.add_exception_handler(SandboxError, _error(500))
    app.add_exception_handler(RuntimeFailure, _error(500))

    # Handlers are sync on purpose: FastAPI runs them in a thread pool, and
    # loading or running a model blocks for a long time.
    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "version": __version__, "backend": runtime.backend.name,
                "models": len(runtime.registry.list()), "manifest_errors": runtime.registry.errors}

    @app.get("/v1/models")
    def list_models(category: str | None = None, task: str | None = None) -> dict[str, Any]:
        models = [
            _summary(runtime, m)
            for m in runtime.registry.list()
            if (category is None or m.category.value == category) and (task is None or task in m.tasks)
        ]
        return {"models": models}

    @app.get("/v1/models/{model_id}")
    def get_model(model_id: str) -> dict[str, Any]:
        m = runtime.registry.get(model_id)
        return {
            **_summary(runtime, m),
            "manifest": m.model_dump(mode="json", exclude_none=True),
            "weights": {name or "default": runtime.weights.status(m.resolve(name)) for name in m.variants or {None: None}},
        }

    @app.post("/v1/models/{model_id}/download")
    def download(model_id: str, req: DownloadRequest | None = None) -> dict[str, Any]:
        req = req or DownloadRequest()
        resolved = runtime.registry.resolve(model_id, req.variant)
        paths = runtime.weights.ensure(resolved, force=req.force)
        return {"model": model_id, "variant": resolved.variant, "weights": {k: str(v) for k, v in paths.items()}}

    @app.post("/v1/models/{model_id}/load")
    def load(model_id: str, req: LoadRequest | None = None) -> dict[str, Any]:
        req = req or LoadRequest()
        return runtime.load(model_id, req.variant, req.keep_alive_s).describe()

    @app.post("/v1/models/{model_id}/unload")
    def unload(model_id: str, req: UnloadRequest | None = None) -> dict[str, Any]:
        req = req or UnloadRequest()
        return {"model": model_id, "variant": req.variant,
                "unloaded": runtime.unload(model_id, req.variant, force=req.force)}

    @app.post("/v1/predict")
    def predict(req: PredictRequest) -> dict[str, Any]:
        return runtime.predict(req.model, req.task, req.inputs, req.params, req.variant,
                               req.keep_alive_s, req.request_id)

    @app.get("/v1/instances")
    def instances() -> dict[str, Any]:
        return {"instances": runtime.instances()}

    @app.get("/v1/gpus")
    def gpus() -> dict[str, Any]:
        return {"gpus": runtime.scheduler.describe()}

    return app


def app_factory() -> FastAPI:  # for ``uvicorn fm_serve.api.app:app_factory --factory``
    return create_app()
