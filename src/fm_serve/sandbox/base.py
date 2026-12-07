"""Sandbox backend interface: how a worker is isolated and started.

The runtime talks to workers over HTTP and to backends through this interface,
so a new execution backend (Kubernetes, Slurm, Apptainer ...) is one new class.
"""
from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from ..manifest import ModelManifest
from ..settings import Settings


# directory that contains the ``fm_serve`` package; put on the worker's PYTHONPATH
PACKAGE_SRC = Path(__file__).resolve().parents[2]


class SandboxError(RuntimeError):
    pass


@dataclass
class LaunchSpec:
    instance_id: str
    manifest: ModelManifest
    adapter_dir: Path  # on the host
    variant: str | None
    weights: dict[str, Path]
    params: dict[str, Any]
    gpu_indices: list[int]
    port: int
    work_dir: Path  # per-model scratch, persists across instances
    env: dict[str, str] = field(default_factory=dict)


@dataclass
class WorkerHandle:
    instance_id: str
    backend: str
    port: int
    log_path: Path | None = None
    pid: int | None = None
    container: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"


class SandboxBackend(ABC):
    name: str = "base"
    #: True when the sandbox sees only explicitly mounted host paths
    isolated_fs: bool = False

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    @abstractmethod
    def available(self) -> bool: ...

    @abstractmethod
    def prepare(self, manifest: ModelManifest, log: Callable[[str], None] = print, rebuild: bool = False) -> None:
        """Build the execution environment (image / venv). Idempotent."""

    @abstractmethod
    def start(self, launch: LaunchSpec) -> WorkerHandle: ...

    @abstractmethod
    def stop(self, handle: WorkerHandle, timeout: float = 20) -> None: ...

    @abstractmethod
    def is_alive(self, handle: WorkerHandle) -> bool: ...

    @abstractmethod
    def logs(self, handle: WorkerHandle, tail: int = 40) -> str: ...

    # -- helpers -----------------------------------------------------------
    def cleanup_orphans(self) -> list[str]:
        """Remove workers left behind by a previous runtime that died. Returns what was removed."""
        return []

    def _write_spec(self, launch: LaunchSpec, host: str, adapter_dir: str, **extra: Any) -> Path:
        run_dir = self.settings.state_dir / "run"
        run_dir.mkdir(parents=True, exist_ok=True)
        path = run_dir / f"{launch.instance_id}.json"
        path.write_text(
            json.dumps(
                {
                    "instance_id": launch.instance_id,
                    "model_id": launch.manifest.id,
                    "variant": launch.variant,
                    "entrypoint": launch.manifest.adapter.entrypoint,
                    "adapter_dir": adapter_dir,
                    "weights": {k: str(v) for k, v in launch.weights.items()},
                    "params": launch.params,
                    "device": "cuda" if launch.gpu_indices else "cpu",
                    "work_dir": str(launch.work_dir),
                    "host": host,
                    "port": launch.port,
                    **extra,
                },
                indent=2,
            )
        )
        return path

    def _worker_env(self, launch: LaunchSpec) -> dict[str, str]:
        return {
            "HF_HOME": str(launch.work_dir / "hf_home"),
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "PYTHONUNBUFFERED": "1",
            "PYTHONDONTWRITEBYTECODE": "1",  # adapters are imported from the repository
            **launch.manifest.runtime.env,
            **launch.env,
        }
