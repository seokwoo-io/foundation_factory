"""Process backend: one virtualenv + one OS process per model.

For hosts without Docker and for tests. Isolation is weaker than Docker
(dependencies only, not the filesystem); GPUs are restricted with
CUDA_VISIBLE_DEVICES.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path
from typing import Callable

from ..manifest import ModelManifest
from .base import PACKAGE_SRC, LaunchSpec, SandboxBackend, SandboxError, WorkerHandle


class ProcessBackend(SandboxBackend):
    name = "process"
    isolated_fs = False

    def available(self) -> bool:
        return True

    # -- environment -------------------------------------------------------
    def _venv_dir(self, manifest: ModelManifest) -> Path:
        return self.settings.state_dir / "venvs" / manifest.id

    def python(self, manifest: ModelManifest) -> str:
        if not manifest.runtime.requirements:
            return sys.executable  # dependency-free adapter: reuse the control-plane interpreter
        return str(self._venv_dir(manifest) / "bin" / "python")

    def _requirements(self, manifest: ModelManifest) -> Path:
        return self.settings.repo_root / manifest.runtime.requirements  # type: ignore[operator]

    def _stamp(self, manifest: ModelManifest) -> str:
        blob = self._requirements(manifest).read_bytes() + manifest.runtime.python.encode()
        blob += " ".join(manifest.runtime.pip_args).encode()
        return hashlib.sha256(blob).hexdigest()[:16]

    def is_prepared(self, manifest: ModelManifest) -> bool:
        if not manifest.runtime.requirements:
            return True
        stamp = self._venv_dir(manifest) / ".fm_serve_stamp"
        return stamp.is_file() and stamp.read_text() == self._stamp(manifest)

    def prepare(self, manifest: ModelManifest, log: Callable[[str], None] = print, rebuild: bool = False) -> None:
        if not manifest.runtime.requirements or (self.is_prepared(manifest) and not rebuild):
            return
        venv, req = self._venv_dir(manifest), self._requirements(manifest)
        if not req.is_file():
            raise SandboxError(f"requirements file not found: {req}")
        shutil.rmtree(venv, ignore_errors=True)
        venv.parent.mkdir(parents=True, exist_ok=True)
        cfg = self.settings.process
        uv = shutil.which(cfg.uv_binary) or str(Path(sys.executable).parent / cfg.uv_binary)
        if cfg.venv_tool == "uv" and Path(uv).exists():
            cmds = [
                [uv, "venv", "--seed", "--python", manifest.runtime.python, str(venv)],
                [uv, "pip", "install", "--python", str(venv / "bin" / "python"),
                 "-r", str(req), *manifest.runtime.pip_args],
            ]
        else:
            log(f"[sandbox] uv not found: using {sys.executable} (manifest wants python {manifest.runtime.python})")
            cmds = [
                [sys.executable, "-m", "venv", str(venv)],
                [str(venv / "bin" / "pip"), "install", "-r", str(req), *manifest.runtime.pip_args],
            ]
        log_path = self.settings.state_dir / "logs" / f"build-{manifest.id}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log(f"[sandbox] building venv for {manifest.id} (python {manifest.runtime.python}); log: {log_path}")
        with log_path.open("w") as fh:
            for cmd in cmds:
                fh.write("$ " + " ".join(cmd) + "\n")
                fh.flush()
                # cwd = requirements dir so relative paths inside it resolve
                proc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=req.parent)
                if proc.returncode != 0:
                    tail = "\n".join(log_path.read_text().splitlines()[-25:])
                    raise SandboxError(f"venv build failed for {manifest.id} (see {log_path}):\n{tail}")
        (venv / ".fm_serve_stamp").write_text(self._stamp(manifest))
        log(f"[sandbox] venv ready: {venv}")

    # -- process -----------------------------------------------------------
    def start(self, launch: LaunchSpec) -> WorkerHandle:
        spec_path = self._write_spec(
            launch, host="127.0.0.1", adapter_dir=str(launch.adapter_dir),
            supervisor_pid=os.getpid(),  # the worker exits if this runtime dies
        )
        log_path = self.settings.state_dir / "logs" / f"{launch.instance_id}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        env = {**os.environ, **self._worker_env(launch)}
        src = str(PACKAGE_SRC)
        env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in launch.gpu_indices)
        launch.work_dir.mkdir(parents=True, exist_ok=True)
        with log_path.open("w") as fh:
            proc = subprocess.Popen(
                [self.python(launch.manifest), "-m", "fm_serve.worker", "--spec", str(spec_path)],
                stdout=fh, stderr=subprocess.STDOUT, env=env, cwd=launch.work_dir,
                start_new_session=True,  # own process group: stop() takes dataloader children too
            )
        return WorkerHandle(launch.instance_id, self.name, launch.port, log_path, pid=proc.pid, extra={"proc": proc})

    def stop(self, handle: WorkerHandle, timeout: float = 20) -> None:
        proc: subprocess.Popen = handle.extra["proc"]
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)  # worker unloads the model on SIGTERM
                proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=10)
            except ProcessLookupError:
                pass
        try:  # stragglers in the group
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        (self.settings.state_dir / "run" / f"{handle.instance_id}.json").unlink(missing_ok=True)

    def is_alive(self, handle: WorkerHandle) -> bool:
        return handle.extra["proc"].poll() is None

    def logs(self, handle: WorkerHandle, tail: int = 40) -> str:
        if handle.log_path is None or not handle.log_path.is_file():
            return ""
        return "\n".join(handle.log_path.read_text(errors="replace").splitlines()[-tail:])
