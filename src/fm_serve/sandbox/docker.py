"""Docker backend: one image per model, one container per instance.

Images are built from ``models/adaptors/<model>/Dockerfile`` with the
repository root as build context. Host paths (weights read-only, data and
work dir read-write) are mounted at the *same* absolute path inside the
container, so request paths need no translation.

Uses the docker CLI rather than the SDK to keep the control plane light.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Callable

from ..manifest import ModelManifest
from .base import PACKAGE_SRC, LaunchSpec, SandboxBackend, SandboxError, WorkerHandle

# Where the Dockerfiles put the code (see models/adaptors/*/Dockerfile).
IMAGE_SRC = "/opt/fm_serve/src"
IMAGE_ADAPTER = "/opt/fm_serve/adapter"


class DockerBackend(SandboxBackend):
    name = "docker"
    isolated_fs = True

    def _docker(self, *args: str, check: bool = True, timeout: float | None = 120) -> subprocess.CompletedProcess:
        try:
            return subprocess.run(
                [self.settings.docker.binary, *args], capture_output=True, text=True, check=check, timeout=timeout
            )
        except FileNotFoundError as exc:
            raise SandboxError(f"docker binary '{self.settings.docker.binary}' not found") from exc
        except subprocess.CalledProcessError as exc:
            raise SandboxError(f"docker {' '.join(args[:2])} failed: {exc.stderr.strip()[-2000:]}") from exc

    def available(self) -> bool:
        try:
            return self._docker("info", check=False, timeout=15).returncode == 0
        except (SandboxError, subprocess.TimeoutExpired):
            return False

    def is_prepared(self, manifest: ModelManifest) -> bool:
        return self._docker("image", "inspect", manifest.image, check=False).returncode == 0

    def prepare(self, manifest: ModelManifest, log: Callable[[str], None] = print, rebuild: bool = False) -> None:
        if self.is_prepared(manifest) and not rebuild:
            return
        if not manifest.runtime.dockerfile:
            raise SandboxError(f"image {manifest.image} not found and {manifest.id} declares no dockerfile")
        dockerfile = self.settings.repo_root / manifest.runtime.dockerfile
        log(f"[sandbox] building {manifest.image} from {dockerfile}")
        proc = subprocess.run(
            [self.settings.docker.binary, "build", "-f", str(dockerfile), "-t", manifest.image,
             "--build-arg", f"PYTHON_VERSION={manifest.runtime.python}", str(self.settings.repo_root)],
            env={**os.environ, "DOCKER_BUILDKIT": "1"},
        )
        if proc.returncode != 0:
            raise SandboxError(f"docker build failed for {manifest.id}")

    def start(self, launch: LaunchSpec) -> WorkerHandle:
        cfg = self.settings.docker
        name = f"fmserve-{launch.instance_id}"
        adapter_dir = str(launch.adapter_dir) if cfg.dev_mount else IMAGE_ADAPTER
        spec_path = self._write_spec(launch, host="0.0.0.0", adapter_dir=adapter_dir)
        launch.work_dir.mkdir(parents=True, exist_ok=True)

        mounts: dict[Path, str] = {
            self.settings.data_dir: "rw",
            launch.work_dir: "rw",
            spec_path: "ro",
        }
        for path in launch.weights.values():  # includes NAS paths outside weights_dir
            mounts.setdefault(path, "ro")
        cmd = ["run", "-d", "--name", name, "--network", cfg.network, "--shm-size",
               launch.manifest.runtime.shm_size or cfg.shm_size,
               "-p", f"127.0.0.1:{launch.port}:{launch.port}",
               "--cpus", str(launch.manifest.resources.cpu),
               "--memory", f"{launch.manifest.resources.memory_mb}m"]
        if launch.gpu_indices:
            cmd += ["--gpus", '"device=' + ",".join(str(i) for i in launch.gpu_indices) + '"']
        for path, mode in mounts.items():
            cmd += ["-v", f"{path}:{path}:{mode}"]
        env = self._worker_env(launch)
        if cfg.dev_mount:
            cmd += ["-v", f"{PACKAGE_SRC}:{IMAGE_SRC}:ro",
                    "-v", f"{launch.adapter_dir}:{launch.adapter_dir}:ro"]
        for key, value in env.items():
            cmd += ["-e", f"{key}={value}"]
        if os.environ.get("HF_TOKEN"):
            cmd += ["-e", "HF_TOKEN"]  # value taken from our environment, not the command line
        cmd += [*cfg.extra_run_args, launch.manifest.image,
                "python", "-m", "fm_serve.worker", "--spec", str(spec_path)]
        self._docker("rm", "-f", name, check=False)
        self._docker(*cmd)
        return WorkerHandle(launch.instance_id, self.name, launch.port, container=name)

    def cleanup_orphans(self) -> list[str]:
        # A container cannot watch the runtime's pid, so leftovers are removed at
        # startup instead. One runtime per host: every fmserve-* container is ours.
        out = self._docker("ps", "-aq", "--filter", "name=^fmserve-", check=False)
        ids = out.stdout.split() if out.returncode == 0 else []
        if ids:
            self._docker("rm", "-f", *ids, check=False)
        return ids

    def stop(self, handle: WorkerHandle, timeout: float = 20) -> None:
        assert handle.container
        self._docker("stop", "-t", str(int(timeout)), handle.container, check=False, timeout=timeout + 30)
        self._docker("rm", "-f", handle.container, check=False)
        (self.settings.state_dir / "run" / f"{handle.instance_id}.json").unlink(missing_ok=True)

    def is_alive(self, handle: WorkerHandle) -> bool:
        out = self._docker("inspect", "-f", "{{.State.Running}}", handle.container or "", check=False)
        return out.returncode == 0 and out.stdout.strip() == "true"

    def logs(self, handle: WorkerHandle, tail: int = 40) -> str:
        out = self._docker("logs", "--tail", str(tail), handle.container or "", check=False)
        return (out.stdout + out.stderr).strip()
