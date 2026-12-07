"""Boltz-2 (jwohlwend/boltz): complex structure and protein-ligand affinity prediction.

Runs the ``boltz predict`` CLI per request. The CLI loads the checkpoint on every
call (about a minute), so ``metrics.inference_seconds`` includes that; the
adapter's own ``load`` only prepares the Boltz cache (checkpoints + CCD
molecule set) from the declared weights so nothing is downloaded at run time.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path
from typing import Any

import yaml

from fm_serve.adaptors import AdapterError, InferenceRequest, InferenceResult, ModelAdapter
from postprocessing import collect_results
from preprocessing import build_yaml, cli_flags

CKPTS = ("boltz2_conf.ckpt", "boltz2_aff.ckpt")


class _GpuMonitor:
    """Samples nvidia-smi memory.used of the visible GPU(s) while the CLI runs."""

    def __init__(self, interval_s: float = 2.0) -> None:
        self.interval_s = interval_s
        self.peak_mb: float | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._smi = shutil.which("nvidia-smi")

    def _sample(self) -> None:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        cmd = [self._smi, "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
        if visible:
            cmd += ["-i", visible]
        while not self._stop.is_set():
            try:
                out = subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout
                used = sum(float(x) for x in out.split() if x.strip())
                self.peak_mb = used if self.peak_mb is None else max(self.peak_mb, used)
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def start(self) -> None:
        if self._smi:
            self._thread = threading.Thread(target=self._sample, daemon=True)
            self._thread.start()

    def stop(self) -> float | None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=15)
        return self.peak_mb


class Boltz2Adapter(ModelAdapter):
    tasks = ("predict_structure", "predict_affinity")

    def load(self) -> None:
        weights = self.ctx.weight("main")
        for name in CKPTS + ("mols.tar",):
            if not (weights / name).is_file():
                raise AdapterError(f"{name} missing in {weights}; run fm-serve download boltz2")
        # Boltz wants one cache directory holding checkpoints and the extracted CCD set.
        # Weights are read-only (and may be a slow network mount); the cache lives in
        # work_dir, which survives restarts, and links the checkpoints instead of copying.
        self.cache = self.ctx.work_dir / "boltz_cache"
        self.cache.mkdir(parents=True, exist_ok=True)
        # mols.tar is linked too: the CLI's download step checks for the archive, not
        # only for the extracted directory, and would fetch 1.8 GB again otherwise.
        for name in CKPTS + ("mols.tar",):
            link = self.cache / name
            if not link.exists():
                link.symlink_to(weights / name)
        mols = self.cache / "mols"
        if not mols.is_dir() or not any(mols.iterdir()):
            started = time.monotonic()
            print(f"[boltz2] extracting CCD molecules into {mols} (once)", flush=True)
            with tarfile.open(weights / "mols.tar") as tar:
                tar.extractall(self.cache, filter="data")
            if not mols.is_dir():
                raise AdapterError("mols.tar did not contain a mols/ directory")
            print(f"[boltz2] extracted {sum(1 for _ in mols.iterdir())} entries in {time.monotonic() - started:.0f}s", flush=True)
        self.boltz_bin = shutil.which("boltz", path=str(Path(sys.executable).parent)) or shutil.which("boltz")
        if not self.boltz_bin:
            raise AdapterError("boltz CLI not found next to the interpreter")
        if self.ctx.device == "cuda":
            import torch

            if not torch.cuda.is_available():
                raise AdapterError("device is cuda but torch sees no GPU")

    def preprocess(self, request: InferenceRequest) -> Any:
        doc, info = build_yaml(request)
        flags = cli_flags(request, self.ctx.params, self.ctx.device)
        return doc, info, flags

    def infer(self, model_inputs: Any, request: InferenceRequest) -> Any:
        doc, info, flags = model_inputs
        name = f"job_{request.request_id}"
        in_dir = request.output_dir / "input"
        in_dir.mkdir(parents=True, exist_ok=True)
        yaml_path = in_dir / f"{name}.yaml"
        yaml_path.write_text(yaml.safe_dump(doc, sort_keys=False))
        out_dir = request.output_dir / "boltz"
        cmd = [self.boltz_bin, "predict", str(yaml_path), "--out_dir", str(out_dir), "--cache", str(self.cache), *flags]
        log_path = request.output_dir / "boltz.log"
        env = {**os.environ, "BOLTZ_CACHE": str(self.cache)}
        started = time.monotonic()
        monitor = _GpuMonitor()  # the model runs in a child process: the worker's torch stats cannot see it
        monitor.start()
        try:
            with log_path.open("w") as log:
                log.write("$ " + " ".join(cmd) + "\n")
                log.flush()
                proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=str(self.ctx.work_dir))
        finally:
            peak_mb = monitor.stop()
        if proc.returncode != 0:
            tail = "\n".join(log_path.read_text(errors="replace").splitlines()[-30:])
            raise AdapterError(f"boltz predict failed (exit {proc.returncode}); see {log_path}\n{tail}")
        pred_dir = out_dir / f"boltz_results_{name}" / "predictions" / name
        info = {**info, "boltz_seconds": round(time.monotonic() - started, 1), "gpu_peak_mb_nvidia_smi": peak_mb,
                "cli": " ".join(flags), "log": str(log_path),
                "note": "inference_seconds includes the CLI's own checkpoint load; outputs are predictions, not measurements"}
        return pred_dir, name, info

    def postprocess(self, raw: Any, request: InferenceRequest) -> InferenceResult:
        pred_dir, name, info = raw
        return collect_results(pred_dir, name, info, request)
