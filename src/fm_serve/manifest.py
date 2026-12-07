"""Manifest schema: the declarative description of one model.

A model is registered by adding ``models/manifests/<id>.yaml`` (or
``models/custom/<id>/manifest.yaml``) plus an adapter directory. Nothing in the
runtime, scheduler or API is edited to add a model.
"""
from __future__ import annotations

import copy
from enum import Enum
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SCHEMA_VERSION = 1


class Category(str, Enum):
    perturbation = "perturbation"  # genetic perturbation response
    cell_embedding = "cell_embedding"  # single-cell representation
    drug_response = "drug_response"  # chemical perturbation response
    pathology = "pathology"  # H&E tile encoders (TCGA)
    protein = "protein"  # protein sequence representation
    structure = "structure"  # biomolecular structure / binding prediction
    admet = "admet"  # small-molecule ADMET and toxicity property prediction
    other = "other"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AdapterSpec(_Strict):
    path: str = Field(description="adapter directory, relative to the repository root")
    entrypoint: str = Field("adapter:Adapter", description="'<module>:<class>' inside the adapter directory")

    @field_validator("entrypoint")
    @classmethod
    def _entrypoint(cls, v: str) -> str:
        if v.count(":") != 1 or not all(v.split(":")):
            raise ValueError("entrypoint must look like 'module:ClassName'")
        return v


class RuntimeSpec(_Strict):
    python: str = "3.11"
    image: str | None = Field(None, description="docker image tag; defaults to fm-serve/<id>:<version>")
    dockerfile: str | None = Field(None, description="relative to the repository root")
    requirements: str | None = Field(None, description="relative to the repository root")
    pip_args: list[str] = Field(default_factory=list, description="extra arguments for the venv 'pip install'")
    env: dict[str, str] = Field(default_factory=dict)
    startup_timeout_s: int = 900
    request_timeout_s: int = 3600
    idle_ttl_s: int | None = Field(None, description="unload after this many idle seconds; None = runtime default")
    shm_size: str | None = None


class GpuRequirement(_Strict):
    count: int = Field(1, ge=0)
    memory_mb: int = Field(0, ge=0, description="peak memory per GPU, used by the scheduler for placement")


class Resources(_Strict):
    gpu: GpuRequirement = Field(default_factory=GpuRequirement)
    cpu: int = 4
    memory_mb: int = 16000


class WeightSpec(_Strict):
    """Where weights live. Weights are never stored under ``models/``."""

    name: str = "main"
    source: Literal["huggingface", "url", "s3", "local"]
    # huggingface
    repo_id: str | None = None
    repo_type: Literal["model", "dataset", "space"] = "model"
    revision: str | None = None
    allow_patterns: list[str] | None = None
    ignore_patterns: list[str] | None = None
    gated: bool = Field(False, description="needs HF_TOKEN and accepted terms on the Hub")
    # url
    url: str | None = None
    filename: str | None = None
    sha256: str | None = None
    extract: bool = Field(False, description="unpack zip/tar archives after download")
    # s3 / local
    uri: str | None = Field(None, description="s3://bucket/prefix, or an absolute path (NAS) for source=local")
    optional: bool = False

    @model_validator(mode="after")
    def _check(self) -> "WeightSpec":
        need = {"huggingface": "repo_id", "url": "url", "s3": "uri", "local": "uri"}[self.source]
        if not getattr(self, need):
            raise ValueError(f"weights source '{self.source}' requires '{need}'")
        return self


class IOSpec(_Strict):
    format: str
    description: str = ""
    fields: dict[str, Any] = Field(default_factory=dict)


class TaskSpec(_Strict):
    description: str = ""
    input: IOSpec
    output: IOSpec
    params: dict[str, Any] = Field(default_factory=dict, description="request params: name -> {type, default, description}")


class VariantSpec(_Strict):
    description: str = ""
    tasks: list[str] | None = Field(None, description="tasks this variant serves; None = all of the model's tasks")
    weights: list[WeightSpec] | None = None
    resources: Resources | None = None
    params: dict[str, Any] = Field(default_factory=dict)


class SourceInfo(_Strict):
    homepage: str | None = None
    paper: str | None = None
    code: str | None = None


class ModelManifest(_Strict):
    schema_version: int = SCHEMA_VERSION
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9._-]*$")
    name: str
    version: str = "0.1"
    category: Category
    description: str = ""
    license: str | None = None
    source: SourceInfo = Field(default_factory=SourceInfo)
    enabled: bool = True

    adapter: AdapterSpec
    runtime: RuntimeSpec = Field(default_factory=RuntimeSpec)
    resources: Resources = Field(default_factory=Resources)
    weights: list[WeightSpec] = Field(default_factory=list)
    params: dict[str, Any] = Field(default_factory=dict, description="adapter load-time parameters")
    tasks: dict[str, TaskSpec]

    default_variant: str | None = None
    variants: dict[str, VariantSpec] = Field(default_factory=dict)

    # set by the registry
    manifest_path: Path | None = Field(None, exclude=True)

    @model_validator(mode="after")
    def _check(self) -> "ModelManifest":
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(f"unsupported schema_version {self.schema_version}")
        if not self.tasks:
            raise ValueError("at least one task is required")
        if self.variants and self.default_variant not in self.variants:
            raise ValueError(f"default_variant must be one of {sorted(self.variants)}")
        for name, spec in self.variants.items():
            unknown = set(spec.tasks or []) - set(self.tasks)
            if unknown:
                raise ValueError(f"variants.{name}.tasks names undeclared tasks: {sorted(unknown)}")
        if not self.variants and self.default_variant:
            raise ValueError("default_variant set but no variants declared")
        for label, weights in [("weights", self.weights)] + [
            (f"variants.{k}.weights", v.weights or []) for k, v in self.variants.items()
        ]:
            names = [w.name for w in weights]
            if len(names) != len(set(names)):
                raise ValueError(f"duplicate weight names in {label}: {names}")
        return self

    @property
    def image(self) -> str:
        return self.runtime.image or f"fm-serve/{self.id}:{self.version}"

    def resolve(self, variant: str | None = None) -> "ResolvedModel":
        if variant is None:
            variant = self.default_variant
        if variant is not None and variant not in self.variants:
            raise KeyError(f"model '{self.id}' has no variant '{variant}'; available: {sorted(self.variants)}")
        spec = self.variants[variant] if variant else VariantSpec()
        return ResolvedModel(
            manifest=self,
            variant=variant,
            weights=spec.weights if spec.weights is not None else self.weights,
            resources=spec.resources or self.resources,
            params={**self.params, **spec.params},
            tasks=list(spec.tasks) if spec.tasks is not None else list(self.tasks),
        )


class ResolvedModel(BaseModel):
    """A manifest with one variant selected: what actually gets executed."""

    manifest: ModelManifest
    variant: str | None
    weights: list[WeightSpec]
    resources: Resources
    params: dict[str, Any]
    tasks: list[str]

    @property
    def key(self) -> str:
        return f"{self.manifest.id}@{self.variant}" if self.variant else self.manifest.id


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_manifest(path: Path, overrides: dict[str, Any] | None = None) -> ModelManifest:
    data = yaml.safe_load(path.read_text())
    if not isinstance(data, dict):
        raise ValueError(f"{path}: manifest must be a mapping")
    if overrides:
        data = deep_merge(data, overrides)
    manifest = ModelManifest.model_validate(data)
    manifest.manifest_path = path
    return manifest
