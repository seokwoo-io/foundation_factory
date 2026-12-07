"""GPU placement decisions.

The scheduler only *decides*. It owns the reservation ledger and answers
"where does this model go, and what has to leave first?". It never starts or
stops anything: the runtime carries out evictions and reports back through
``release``. That keeps placement policy swappable without touching process
management.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field

from ..manifest import Resources
from ..settings import GpuSettings
from .gpu import GpuDevice, GpuInventory


class InsufficientResources(RuntimeError):
    pass


@dataclass
class Reservation:
    instance_id: str
    gpu_indices: list[int]
    memory_mb: int  # per GPU


@dataclass
class Candidate:
    """A running instance the runtime is willing to stop (idle, not pinned)."""

    instance_id: str
    last_used: float


@dataclass
class Placement:
    gpu_indices: list[int]


@dataclass
class Evict:
    """Stop these instances, call ``release`` for each, then ask again."""

    instance_ids: list[str] = field(default_factory=list)


class Scheduler:
    def __init__(self, inventory: GpuInventory, cfg: GpuSettings) -> None:
        self.inventory = inventory
        self.cfg = cfg
        self._reservations: dict[str, Reservation] = {}
        self._lock = threading.Lock()

    # -- ledger ------------------------------------------------------------
    def release(self, instance_id: str) -> None:
        with self._lock:
            self._reservations.pop(instance_id, None)

    def reservations(self) -> list[Reservation]:
        with self._lock:
            return list(self._reservations.values())

    def _devices(self) -> list[GpuDevice]:
        devices = self.inventory.snapshot()
        if self.cfg.allowed_indices is not None:
            devices = [d for d in devices if d.index in self.cfg.allowed_indices]
        return devices

    def _free_mb(self, devices: list[GpuDevice], ignore: set[str] = frozenset()) -> dict[int, int]:
        """Schedulable memory per GPU, pretending ``ignore`` instances are gone."""
        reserved = {d.index: 0 for d in devices}
        ignored = {d.index: 0 for d in devices}
        for r in self._reservations.values():
            for idx in r.gpu_indices:
                if idx not in reserved:
                    continue
                if r.instance_id in ignore:
                    ignored[idx] += r.memory_mb
                else:
                    reserved[idx] += r.memory_mb
        free = {}
        for d in devices:
            by_ledger = d.total_mb - self.cfg.headroom_mb - reserved[d.index]
            if self.cfg.respect_external_usage:
                # Live usage also sees processes we did not start. Memory held by
                # instances about to be evicted is counted as coming back
                # (at most what they reserved).
                live = d.total_mb - self.cfg.headroom_mb - max(0, d.used_mb - ignored[d.index])
                by_ledger = min(by_ledger, live)
            free[d.index] = by_ledger
        return free

    def _pick(self, free: dict[int, int], count: int, memory_mb: int) -> list[int] | None:
        fitting = [idx for idx, mb in free.items() if mb >= memory_mb]
        if len(fitting) < count:
            return None
        if self.cfg.policy == "best_fit":
            fitting.sort(key=lambda idx: (free[idx], idx))  # tightest first: less fragmentation
        else:
            fitting.sort()
        return sorted(fitting[:count])

    # -- decisions ---------------------------------------------------------
    def place(
        self, instance_id: str, resources: Resources, evictable: list[Candidate] | None = None
    ) -> Placement | Evict:
        """Reserve GPUs for ``instance_id`` or say which idle instances must go.

        Raises InsufficientResources when the request cannot fit even after
        evicting everything evictable.
        """
        need, mem = resources.gpu.count, resources.gpu.memory_mb
        with self._lock:
            if need == 0:
                self._reservations[instance_id] = Reservation(instance_id, [], 0)
                return Placement([])
            devices = self._devices()
            if len(devices) < need:
                raise InsufficientResources(f"needs {need} GPU(s), {len(devices)} available")
            biggest = max(d.total_mb for d in devices) - self.cfg.headroom_mb
            if mem > biggest:
                raise InsufficientResources(f"needs {mem} MB per GPU, largest usable GPU has {biggest} MB")

            picked = self._pick(self._free_mb(devices), need, mem)
            if picked is not None:
                self._reservations[instance_id] = Reservation(instance_id, picked, mem)
                return Placement(picked)

            if self.cfg.allow_eviction and evictable:
                victims: set[str] = set()
                for cand in sorted(evictable, key=lambda c: c.last_used):  # least recently used first
                    if cand.instance_id not in self._reservations:
                        continue
                    victims.add(cand.instance_id)
                    if self._pick(self._free_mb(devices, ignore=victims), need, mem) is not None:
                        return Evict(self._minimal(devices, victims, need, mem))

            free = self._free_mb(devices)
            raise InsufficientResources(
                f"needs {need} GPU(s) x {mem} MB; free per GPU: {free}; "
                f"{len(self._reservations)} instance(s) hold reservations and none can be evicted"
            )

    def _minimal(self, devices: list[GpuDevice], victims: set[str], need: int, mem: int) -> list[str]:
        """Drop victims whose eviction is not actually needed (e.g. on another GPU)."""
        keep = set(victims)
        for v in sorted(victims):
            trial = keep - {v}
            if self._pick(self._free_mb(devices, ignore=trial), need, mem) is not None:
                keep = trial
        return sorted(keep)

    def describe(self) -> list[dict]:
        with self._lock:
            devices = self._devices()
            free = self._free_mb(devices)
            return [
                {
                    "index": d.index,
                    "name": d.name,
                    "total_mb": d.total_mb,
                    "used_mb": d.used_mb,
                    "reserved_mb": sum(r.memory_mb for r in self._reservations.values() if d.index in r.gpu_indices),
                    "schedulable_mb": max(0, free[d.index]),
                    "instances": [r.instance_id for r in self._reservations.values() if d.index in r.gpu_indices],
                }
                for d in devices
            ]
