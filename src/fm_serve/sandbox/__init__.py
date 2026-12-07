from ..settings import Settings
from .base import LaunchSpec, SandboxBackend, SandboxError, WorkerHandle
from .docker import DockerBackend
from .process import ProcessBackend

BACKENDS: dict[str, type[SandboxBackend]] = {"docker": DockerBackend, "process": ProcessBackend}


def make_backend(settings: Settings) -> SandboxBackend:
    """Docker first; fall back to per-model venv processes only in ``auto`` mode."""
    if settings.backend == "auto":
        docker = DockerBackend(settings)
        return docker if docker.available() else ProcessBackend(settings)
    backend = BACKENDS[settings.backend](settings)
    if not backend.available():
        raise SandboxError(f"backend '{settings.backend}' is not available on this host")
    return backend


__all__ = [
    "BACKENDS",
    "DockerBackend",
    "LaunchSpec",
    "ProcessBackend",
    "SandboxBackend",
    "SandboxError",
    "WorkerHandle",
    "make_backend",
]
