"""Model lifecycle: load on demand, run, unload, give the GPU back.

    (absent) -> STARTING -> READY -> STOPPING -> STOPPED
                    \\-> FAILED

The runtime owns worker processes and their state. It asks the scheduler
where to put a model and carries out the evictions the scheduler asks for;
it makes no placement decisions of its own.
"""
from __future__ import annotations

import socket
import threading
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import httpx

from ..manifest import ResolvedModel
from ..registry import ModelRegistry
from ..sandbox import LaunchSpec, SandboxBackend, SandboxError, WorkerHandle, make_backend
from ..scheduler import Candidate, Evict, InsufficientResources, Scheduler, make_inventory
from ..settings import Settings
from ..weights import WeightsError, WeightStore


class RuntimeFailure(RuntimeError):
    """The model could not be started or failed while running."""


class InvalidRequest(ValueError):
    """The caller's request is wrong (unknown task, bad input ...)."""


class InstanceState(str, Enum):
    starting = "starting"
    ready = "ready"
    stopping = "stopping"
    stopped = "stopped"
    failed = "failed"


@dataclass
class Instance:
    id: str
    key: str  # "<model_id>[@<variant>]"
    model: ResolvedModel
    state: InstanceState = InstanceState.starting
    gpu_indices: list[int] = field(default_factory=list)
    handle: WorkerHandle | None = None
    created_at: float = field(default_factory=time.time)
    last_used: float = field(default_factory=time.time)
    in_flight: int = 0
    requests_served: int = 0
    idle_ttl_s: float = 600  # < 0: pinned, never reaped or evicted
    load_seconds: float | None = None
    error: str | None = None
    stop_reason: str | None = None
    ready_event: threading.Event = field(default_factory=threading.Event)

    def describe(self) -> dict[str, Any]:
        return {
            "instance_id": self.id,
            "model": self.model.manifest.id,
            "variant": self.model.variant,
            "state": self.state.value,
            "gpu_indices": self.gpu_indices,
            "gpu_reserved_mb": self.model.resources.gpu.memory_mb,
            "backend": self.handle.backend if self.handle else None,
            "in_flight": self.in_flight,
            "requests_served": self.requests_served,
            "idle_seconds": round(time.time() - self.last_used, 1),
            "idle_ttl_s": self.idle_ttl_s,
            "load_seconds": self.load_seconds,
            "error": self.error,
        }


class ModelRuntime:
    def __init__(
        self,
        settings: Settings,
        registry: ModelRegistry | None = None,
        scheduler: Scheduler | None = None,
        backend: SandboxBackend | None = None,
        weights: WeightStore | None = None,
    ) -> None:
        self.settings = settings
        settings.ensure_dirs()
        self.registry = registry or ModelRegistry(settings)
        self.scheduler = scheduler or Scheduler(make_inventory(settings.gpu), settings.gpu)
        self.backend = backend or make_backend(settings)
        self.weights = weights or WeightStore(settings)
        orphans = self.backend.cleanup_orphans()
        if orphans:
            print(f"[runtime] removed {len(orphans)} worker(s) left by a previous runtime", flush=True)
        self._instances: dict[str, Instance] = {}
        self._lock = threading.RLock()
        self._ports_in_use: set[int] = set()
        self._stop_reaper = threading.Event()
        self._reaper: threading.Thread | None = None

    # -- public API --------------------------------------------------------
    def start_reaper(self) -> None:
        if self._reaper is None:
            self._reaper = threading.Thread(target=self._reap_loop, name="fm-serve-reaper", daemon=True)
            self._reaper.start()

    def instances(self) -> list[dict[str, Any]]:
        with self._lock:
            return [i.describe() for i in self._instances.values()]

    def load(self, model_id: str, variant: str | None = None, keep_alive_s: float | None = None) -> Instance:
        """Return a READY instance, starting one if needed. Blocks while loading."""
        model = self.registry.resolve(model_id, variant)
        while True:
            with self._lock:
                inst = self._instances.get(model.key)
                creator = inst is None
                if creator:
                    inst = Instance(id=f"{model.manifest.id}-{uuid.uuid4().hex[:8]}", key=model.key, model=model,
                                    idle_ttl_s=self._ttl(model, keep_alive_s))
                    self._instances[model.key] = inst
                elif keep_alive_s is not None:
                    inst.idle_ttl_s = keep_alive_s
            if creator:
                self._start(inst)
                return inst
            inst.ready_event.wait()
            if inst.state == InstanceState.ready:
                return inst
            if inst.state == InstanceState.failed:
                raise RuntimeFailure(inst.error or f"{model.key} failed to start")
            # it was stopped while we waited: start over

    def predict(
        self,
        model_id: str,
        task: str,
        inputs: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
        variant: str | None = None,
        keep_alive_s: float | None = None,
        request_id: str | None = None,
    ) -> dict[str, Any]:
        """Run one request. ``keep_alive_s=0`` unloads right after and frees the GPU."""
        started = time.monotonic()
        model = self.registry.resolve(model_id, variant)
        manifest = model.manifest
        if task not in model.tasks:
            hint = ""
            if task in manifest.tasks:
                ok = [n for n in manifest.variants if task in manifest.resolve(n).tasks]
                hint = f"; variants that serve it: {ok}"
            raise InvalidRequest(f"'{model.key}' has no task '{task}'; available: {sorted(model.tasks)}{hint}")
        inputs, params = dict(inputs or {}), dict(params or {})
        self._check_paths(inputs)
        request_id = request_id or uuid.uuid4().hex[:12]
        output_dir = self.settings.data_dir / "outputs" / request_id

        cold = False
        while True:
            with self._lock:
                existing = self._instances.get(model.key)
                cold = cold or existing is None or existing.state != InstanceState.ready
            inst = self.load(model_id, variant, keep_alive_s)
            with self._lock:
                if inst.state == InstanceState.ready:
                    inst.in_flight += 1
                    break
        try:
            assert inst.handle is not None
            try:
                resp = httpx.post(
                    f"{inst.handle.url}/predict",
                    json={"request_id": request_id, "task": task, "inputs": inputs,
                          "params": params, "output_dir": str(output_dir)},
                    timeout=httpx.Timeout(manifest.runtime.request_timeout_s, connect=10),
                )
                body = resp.json()
            except (httpx.HTTPError, ValueError) as exc:
                alive = self.backend.is_alive(inst.handle)
                detail = "" if alive else "\n--- worker log ---\n" + self.backend.logs(inst.handle)
                if not alive:
                    self._stop(inst, reason="worker died", force=True, failed=True)
                raise RuntimeFailure(f"{model.key}: worker request failed ({type(exc).__name__}: {exc}){detail}") from exc
        finally:
            with self._lock:
                inst.in_flight -= 1
                inst.last_used = time.time()

        if resp.status_code == 422:
            raise InvalidRequest(body.get("error", {}).get("message", "invalid input"))
        if resp.status_code != 200:
            err = body.get("error", {})
            raise RuntimeFailure(f"{model.key}: {err.get('type', 'Error')}: {err.get('message', resp.text[:500])}")

        with self._lock:
            inst.requests_served += 1
        released = False
        if keep_alive_s is not None and keep_alive_s == 0:
            released = self._stop(inst, reason="keep_alive_s=0")
        body.setdefault("metrics", {}).update(
            cold_start=cold,
            load_seconds=inst.load_seconds if cold else 0.0,
            total_seconds=round(time.monotonic() - started, 3),
        )
        return {
            "request_id": request_id,
            "model": manifest.id,
            "variant": model.variant,
            "task": task,
            "status": "ok",
            "outputs": body.get("outputs", {}),
            "artifacts": body.get("artifacts", []),
            "metadata": body.get("metadata", {}),
            "metrics": body["metrics"],
            "instance": {"id": inst.id, "gpu_indices": inst.gpu_indices, "released": released},
        }

    def unload(self, model_id: str, variant: str | None = None, force: bool = False) -> bool:
        """Stop the instance and release its GPU. False if it is busy or absent."""
        key = self.registry.resolve(model_id, variant).key
        with self._lock:
            inst = self._instances.get(key)
        if inst is None:
            return False
        if inst.state == InstanceState.starting:
            inst.ready_event.wait()
        return self._stop(inst, reason="unload requested", force=force)

    def shutdown(self) -> None:
        self._stop_reaper.set()
        with self._lock:
            instances = list(self._instances.values())
        for inst in instances:
            if inst.state == InstanceState.starting:
                inst.ready_event.wait(timeout=5)
            self._stop(inst, reason="runtime shutdown", force=True)

    # -- internals ---------------------------------------------------------
    def _ttl(self, model: ResolvedModel, keep_alive_s: float | None) -> float:
        if keep_alive_s is not None:
            return keep_alive_s
        ttl = model.manifest.runtime.idle_ttl_s
        return self.settings.idle_ttl_s if ttl is None else ttl

    def _check_paths(self, inputs: dict[str, Any]) -> None:
        for key, value in inputs.items():
            if not (key.endswith("_path") or key.endswith("_paths") or key.endswith("_dir")) or value is None:
                continue
            for raw in value if isinstance(value, list) else [value]:
                path = Path(str(raw))
                if not path.is_absolute():
                    raise InvalidRequest(f"inputs.{key}: '{raw}' must be an absolute path")
                if not path.exists():
                    raise InvalidRequest(f"inputs.{key}: '{raw}' does not exist")
                if self.backend.isolated_fs and not path.resolve().is_relative_to(self.settings.data_dir):
                    raise InvalidRequest(
                        f"inputs.{key}: '{raw}' is outside the shared data directory "
                        f"{self.settings.data_dir}; the sandbox cannot see it"
                    )

    def _alloc_port(self) -> int:
        lo, hi = self.settings.port_range
        with self._lock:
            for port in range(lo, hi + 1):
                if port in self._ports_in_use:
                    continue
                with socket.socket() as s:
                    try:
                        s.bind(("127.0.0.1", port))
                    except OSError:
                        continue
                self._ports_in_use.add(port)
                return port
        raise RuntimeFailure(f"no free port in {lo}-{hi}")

    def _start(self, inst: Instance) -> None:
        model, manifest = inst.model, inst.model.manifest
        started = time.monotonic()
        port: int | None = None
        try:
            # 1. weights (external storage -> local cache)
            if self.settings.auto_download:
                weights = self.weights.ensure(model)
            else:
                weights = self.weights.resolve(model)
            # 2. execution environment
            self.backend.prepare(manifest)
            # 3. placement, evicting idle instances if the scheduler says so
            inst.gpu_indices = self._place(inst)
            # 4. worker
            port = self._alloc_port()
            inst.handle = self.backend.start(
                LaunchSpec(
                    instance_id=inst.id, manifest=manifest, adapter_dir=self.registry.adapter_dir(manifest),
                    variant=model.variant, weights=weights, params=model.params,
                    gpu_indices=inst.gpu_indices, port=port,
                    work_dir=self.settings.state_dir / "work" / manifest.id,
                )
            )
            self._wait_ready(inst)
        except BaseException as exc:
            inst.error = f"{type(exc).__name__}: {exc}"
            if inst.handle is not None:
                try:
                    self.backend.stop(inst.handle, timeout=5)
                except Exception:
                    pass
            self.scheduler.release(inst.id)
            with self._lock:
                if self._instances.get(inst.key) is inst:
                    del self._instances[inst.key]
                if port is not None:
                    self._ports_in_use.discard(port)
                inst.state = InstanceState.failed
            inst.ready_event.set()
            if isinstance(exc, (RuntimeFailure, InsufficientResources, WeightsError, SandboxError)):
                raise
            raise RuntimeFailure(inst.error) from exc
        with self._lock:
            inst.load_seconds = round(time.monotonic() - started, 2)
            inst.last_used = time.time()
            inst.state = InstanceState.ready
        inst.ready_event.set()

    def _place(self, inst: Instance) -> list[int]:
        for _ in range(8):
            with self._lock:
                evictable = [
                    Candidate(i.id, i.last_used)
                    for i in self._instances.values()
                    if i is not inst and i.state == InstanceState.ready and i.in_flight == 0 and i.idle_ttl_s >= 0
                ]
                by_id = {i.id: i for i in self._instances.values()}
            decision = self.scheduler.place(inst.id, inst.model.resources, evictable)
            if not isinstance(decision, Evict):
                return decision.gpu_indices
            for victim_id in decision.instance_ids:
                victim = by_id.get(victim_id)
                if victim is not None:
                    self._stop(victim, reason=f"evicted for {inst.key}")
        raise InsufficientResources(f"could not place {inst.key}: eviction candidates kept becoming busy")

    def _wait_ready(self, inst: Instance) -> None:
        assert inst.handle is not None
        deadline = time.monotonic() + inst.model.manifest.runtime.startup_timeout_s
        delay = 0.2
        while time.monotonic() < deadline:
            try:
                health = httpx.get(f"{inst.handle.url}/health", timeout=5).json()
            except (httpx.HTTPError, ValueError):
                health = None
            if health and health.get("instance_id") == inst.id:
                if health["status"] == "ready":
                    return
                if health["status"] == "error":
                    raise RuntimeFailure(
                        f"{inst.key} failed to load: {health.get('error')}\n--- worker log ---\n"
                        + self.backend.logs(inst.handle)
                    )
            if not self.backend.is_alive(inst.handle):
                raise RuntimeFailure(
                    f"{inst.key}: worker exited during startup\n--- worker log ---\n" + self.backend.logs(inst.handle)
                )
            time.sleep(delay)
            delay = min(delay * 1.5, 2.0)
        raise RuntimeFailure(
            f"{inst.key}: not ready after {inst.model.manifest.runtime.startup_timeout_s}s\n--- worker log ---\n"
            + self.backend.logs(inst.handle)
        )

    def _stop(self, inst: Instance, reason: str, force: bool = False, failed: bool = False) -> bool:
        with self._lock:
            if inst.state != InstanceState.ready:
                return False
            if inst.in_flight > 0 and not force:
                return False
            inst.state = InstanceState.stopping
            inst.stop_reason = reason
            inst.ready_event.clear()
        try:
            if inst.handle is not None:
                self.backend.stop(inst.handle)
        finally:
            # The reservation is dropped only after the process is gone, so the
            # scheduler never hands out memory that is still occupied.
            self.scheduler.release(inst.id)
            with self._lock:
                if self._instances.get(inst.key) is inst:
                    del self._instances[inst.key]
                if inst.handle is not None:
                    self._ports_in_use.discard(inst.handle.port)
                inst.state = InstanceState.failed if failed else InstanceState.stopped
            inst.ready_event.set()
        print(f"[runtime] stopped {inst.id} ({reason})", flush=True)
        return True

    def _reap_loop(self) -> None:
        while not self._stop_reaper.wait(self.settings.reaper_interval_s):
            try:
                self.reap()
            except Exception as exc:  # the reaper must survive
                print(f"[runtime] reaper error: {exc}", flush=True)

    def reap(self) -> list[str]:
        """Stop instances idle past their TTL and clean up dead workers."""
        now = time.time()
        with self._lock:
            ready = [i for i in self._instances.values() if i.state == InstanceState.ready]
        stopped = []
        for inst in ready:
            if inst.handle is not None and not self.backend.is_alive(inst.handle):
                inst.error = "worker exited unexpectedly"
                if self._stop(inst, reason="worker died", force=True, failed=True):
                    stopped.append(inst.id)
            elif inst.in_flight == 0 and 0 <= inst.idle_ttl_s <= now - inst.last_used:
                if self._stop(inst, reason=f"idle for {inst.idle_ttl_s:.0f}s"):
                    stopped.append(inst.id)
        return stopped
