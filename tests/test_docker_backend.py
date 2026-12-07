"""Docker backend command construction, against a recording stand-in for the docker CLI."""
import json
import stat
from pathlib import Path

import pytest

from fm_serve.registry import ModelRegistry
from fm_serve.sandbox import DockerBackend, LaunchSpec
from fm_serve.settings import DockerSettings, Settings

REPO = Path(__file__).resolve().parents[1]

FAKE_DOCKER = """#!/usr/bin/env python3
import json, os, sys
log = os.environ["FAKE_DOCKER_LOG"]
with open(log, "a") as fh:
    fh.write(json.dumps(sys.argv[1:]) + "\\n")
if sys.argv[1:3] == ["image", "inspect"]:
    sys.exit(0 if os.path.exists(log + ".built") else 1)
if sys.argv[1] == "build":
    open(log + ".built", "w").close()
if sys.argv[1] == "inspect":
    print("true")
"""


@pytest.fixture
def docker(tmp_path, monkeypatch):
    binary = tmp_path / "docker"
    binary.write_text(FAKE_DOCKER)
    binary.chmod(binary.stat().st_mode | stat.S_IEXEC)
    log = tmp_path / "docker.log"
    monkeypatch.setenv("FAKE_DOCKER_LOG", str(log))
    monkeypatch.setenv("HF_TOKEN", "secret-token")
    settings = Settings(repo_root=REPO, backend="docker", weights_dir=tmp_path / "w", data_dir=tmp_path / "d",
                        state_dir=tmp_path / "s", docker=DockerSettings(binary=str(binary)))
    settings.ensure_dirs()
    calls = lambda: [json.loads(line) for line in log.read_text().splitlines()]  # noqa: E731
    return DockerBackend(settings), settings, calls


def test_image_is_built_once_from_the_model_dockerfile(docker):
    backend, settings, calls = docker
    manifest = ModelRegistry(settings).get("tahoe-x1")
    backend.prepare(manifest, log=lambda _: None)
    backend.prepare(manifest, log=lambda _: None)
    builds = [c for c in calls() if c[0] == "build"]
    assert len(builds) == 1
    assert builds[0][builds[0].index("-f") + 1] == str(REPO / "models/adaptors/tahoe_x1/Dockerfile")
    assert builds[0][builds[0].index("-t") + 1] == "fm-serve/tahoe-x1:0.1"
    assert builds[0][-1] == str(REPO)  # build context: repository root


def test_container_gets_gpus_mounts_and_port(docker, tmp_path):
    backend, settings, calls = docker
    registry = ModelRegistry(settings)
    manifest = registry.get("tahoe-x1")
    weights = settings.weights_dir / "tahoe-x1" / "main"
    work = settings.state_dir / "work" / "tahoe-x1"
    handle = backend.start(LaunchSpec(
        instance_id="tahoe-x1-abc", manifest=manifest, adapter_dir=registry.adapter_dir(manifest), variant="70m",
        weights={"main": weights}, params={"model_size": "70m"}, gpu_indices=[1], port=18123, work_dir=work,
    ))
    run = next(c for c in calls() if c[0] == "run")
    assert handle.container == "fmserve-tahoe-x1-abc" and handle.url == "http://127.0.0.1:18123"
    assert run[run.index("--gpus") + 1] == '"device=1"'
    assert run[run.index("-p") + 1] == "127.0.0.1:18123:18123"
    mounts = [run[i + 1] for i, a in enumerate(run) if a == "-v"]
    assert f"{weights}:{weights}:ro" in mounts            # weights are read-only
    assert f"{settings.data_dir}:{settings.data_dir}:rw" in mounts
    assert f"{work}:{work}:rw" in mounts
    assert "secret-token" not in " ".join(run) and "HF_TOKEN" in run  # token passed by name only
    assert run[-6:-3] == ["fm-serve/tahoe-x1:0.1", "python", "-m"]

    spec = json.loads((settings.state_dir / "run" / "tahoe-x1-abc.json").read_text())
    assert spec["host"] == "0.0.0.0" and spec["adapter_dir"] == "/opt/fm_serve/adapter"
    assert spec["device"] == "cuda" and spec["weights"] == {"main": str(weights)}

    assert backend.is_alive(handle)
    backend.stop(handle)
    assert [c[0] for c in calls()][-2:] == ["stop", "rm"]


def test_paths_outside_the_data_dir_are_rejected_for_isolated_backends(docker, tmp_path):
    from fm_serve.runtime import InvalidRequest, ModelRuntime

    backend, settings, _ = docker
    runtime = ModelRuntime(settings, backend=backend)
    outside = tmp_path / "cells.h5ad"
    outside.write_text("x")
    with pytest.raises(InvalidRequest, match="outside the shared data directory"):
        runtime.predict("tahoe-x1", "embed", {"h5ad_path": str(outside)})
