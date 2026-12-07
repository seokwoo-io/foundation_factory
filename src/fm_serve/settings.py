"""Runtime settings: configs/runtime/*.yaml, configs/gpu/*.yaml, .env, environment.

Precedence (highest first): environment variables, .env, YAML, defaults.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

REPO_ROOT = Path(os.environ.get("FM_SERVE_ROOT") or Path(__file__).resolve().parents[2])


def load_dotenv(path: Path) -> None:
    """Minimal .env loader; variables already in the environment win."""
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip().removeprefix("export ").strip()
        value = value.strip().strip('"').strip("'")
        if key and value:
            os.environ.setdefault(key, value)


class DockerSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    binary: str = "docker"
    network: str = "bridge"
    shm_size: str = "16g"
    # Bind-mount src/ and the adapter directory over the copies baked into the
    # image, so adapter edits do not need an image rebuild.
    dev_mount: bool = False
    extra_run_args: list[str] = Field(default_factory=list)


class ProcessSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    # "uv" creates one venv per model with the manifest's python version.
    venv_tool: Literal["uv", "venv"] = "uv"
    uv_binary: str = "uv"


class GpuSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    inventory: Literal["nvidia-smi", "static"] = "nvidia-smi"
    # static inventory: [{index: 0, name: "H100", total_mb: 81559}]
    devices: list[dict[str, Any]] = Field(default_factory=list)
    # restrict scheduling to these GPU indices (None = all)
    allowed_indices: list[int] | None = None
    headroom_mb: int = 1024
    # also honour memory used by processes fm_serve did not start
    respect_external_usage: bool = True
    policy: Literal["best_fit", "first_fit"] = "best_fit"
    allow_eviction: bool = True


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    repo_root: Path = REPO_ROOT
    # docker | process | auto (docker when the daemon is reachable, else process)
    backend: Literal["auto", "docker", "process"] = "auto"
    # Weights are kept outside the repository (models/ holds no weights).
    weights_dir: Path = Path("~/.cache/fm_serve/weights")
    # Shared with sandboxes at the same absolute path: inputs and outputs.
    data_dir: Path = Path("~/.cache/fm_serve/data")
    # venvs, worker specs, logs. Must be on a filesystem that allows exec.
    state_dir: Path = Path("~/.local/share/fm_serve")
    auto_download: bool = True
    idle_ttl_s: int = 600
    reaper_interval_s: int = 15
    port_range: tuple[int, int] = (18100, 18199)
    api_host: str = "127.0.0.1"
    api_port: int = 8080
    docker: DockerSettings = Field(default_factory=DockerSettings)
    process: ProcessSettings = Field(default_factory=ProcessSettings)
    gpu: GpuSettings = Field(default_factory=GpuSettings)

    @property
    def manifests_dir(self) -> Path:
        return self.repo_root / "models" / "manifests"

    @property
    def custom_dir(self) -> Path:
        return self.repo_root / "models" / "custom"

    @property
    def model_configs_dir(self) -> Path:
        return self.repo_root / "configs" / "models"

    def ensure_dirs(self) -> None:
        for d in (self.weights_dir, self.data_dir, self.state_dir):
            d.mkdir(parents=True, exist_ok=True)


_ENV = {
    "FM_SERVE_BACKEND": "backend",
    "FM_SERVE_WEIGHTS_DIR": "weights_dir",
    "FM_SERVE_DATA_DIR": "data_dir",
    "FM_SERVE_STATE_DIR": "state_dir",
    "FM_SERVE_IDLE_TTL_S": "idle_ttl_s",
    "FM_SERVE_API_HOST": "api_host",
    "FM_SERVE_API_PORT": "api_port",
}


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    data = yaml.safe_load(path.read_text()) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping")
    return data


def load_settings(repo_root: Path | None = None, **overrides: Any) -> Settings:
    root = Path(repo_root or REPO_ROOT)
    load_dotenv(root / ".env")
    profile = os.environ.get("FM_SERVE_PROFILE", "default")
    data = _read_yaml(root / "configs" / "runtime" / f"{profile}.yaml")
    gpu = _read_yaml(root / "configs" / "gpu" / f"{profile}.yaml")
    if gpu:
        data["gpu"] = {**data.get("gpu", {}), **gpu}
    for env, key in _ENV.items():
        if os.environ.get(env):
            data[key] = os.environ[env]
    data.update({k: v for k, v in overrides.items() if v is not None})
    data["repo_root"] = root
    settings = Settings.model_validate(data)
    for key in ("weights_dir", "data_dir", "state_dir"):
        setattr(settings, key, Path(getattr(settings, key)).expanduser().resolve())
    return settings
