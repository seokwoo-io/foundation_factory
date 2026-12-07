"""Model registry: discovers manifests on disk.

    models/manifests/<id>.yaml          built-in models
    models/custom/<id>/manifest.yaml    user models (adapter next to the manifest)
    configs/models/<id>.yaml            optional deployment overrides, deep-merged
"""
from __future__ import annotations

from pathlib import Path

import yaml

from .manifest import ModelManifest, ResolvedModel, load_manifest
from .settings import Settings


class UnknownModel(KeyError):
    pass


class ModelRegistry:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._models: dict[str, ModelManifest] = {}
        self.errors: dict[str, str] = {}
        self.reload()

    def _manifest_paths(self) -> list[Path]:
        paths = sorted(self.settings.manifests_dir.glob("*.yaml"))
        paths += sorted(self.settings.custom_dir.glob("*/manifest.yaml"))
        return paths

    def reload(self) -> None:
        models: dict[str, ModelManifest] = {}
        errors: dict[str, str] = {}
        for path in self._manifest_paths():
            try:
                raw_id = (yaml.safe_load(path.read_text()) or {}).get("id")
                override_path = self.settings.model_configs_dir / f"{raw_id}.yaml"
                overrides = yaml.safe_load(override_path.read_text()) if override_path.is_file() else None
                manifest = load_manifest(path, overrides)
                if manifest.id in models:
                    raise ValueError(f"duplicate model id '{manifest.id}' (also in {models[manifest.id].manifest_path})")
                adapter_dir = self.adapter_dir(manifest)
                module = manifest.adapter.entrypoint.split(":")[0]
                if not (adapter_dir / f"{module}.py").is_file():
                    raise ValueError(f"adapter module not found: {adapter_dir / (module + '.py')}")
                models[manifest.id] = manifest
            except Exception as exc:  # one bad manifest must not hide the others
                errors[str(path)] = f"{type(exc).__name__}: {exc}"
        self._models, self.errors = models, errors

    def adapter_dir(self, manifest: ModelManifest) -> Path:
        return (self.settings.repo_root / manifest.adapter.path).resolve()

    def list(self, include_disabled: bool = False) -> list[ModelManifest]:
        return [m for m in self._models.values() if include_disabled or m.enabled]

    def get(self, model_id: str) -> ModelManifest:
        manifest = self._models.get(model_id)
        if manifest is None or not manifest.enabled:
            raise UnknownModel(f"unknown model '{model_id}'; available: {sorted(m.id for m in self.list())}")
        return manifest

    def resolve(self, model_id: str, variant: str | None = None) -> ResolvedModel:
        return self.get(model_id).resolve(variant)
