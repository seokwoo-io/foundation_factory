"""GPU inventory: what devices exist and how full they are right now."""
from __future__ import annotations

import subprocess
from dataclasses import dataclass
from typing import Protocol

from ..settings import GpuSettings


@dataclass(frozen=True)
class GpuDevice:
    index: int
    name: str
    total_mb: int
    used_mb: int = 0  # live usage by any process, ours or not
    uuid: str = ""


class GpuInventory(Protocol):
    def snapshot(self) -> list[GpuDevice]: ...


class NvidiaSmiInventory:
    def snapshot(self) -> list[GpuDevice]:
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,uuid",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=20, check=True,
            ).stdout
        except (FileNotFoundError, subprocess.SubprocessError):
            return []  # no GPUs: only gpu.count == 0 models can be placed
        devices = []
        for line in out.strip().splitlines():
            index, name, total, used, uuid = (p.strip() for p in line.split(","))
            devices.append(GpuDevice(int(index), name, int(total), int(used), uuid))
        return devices


class StaticInventory:
    def __init__(self, devices: list[GpuDevice]) -> None:
        self._devices = devices

    def snapshot(self) -> list[GpuDevice]:
        return list(self._devices)


def make_inventory(cfg: GpuSettings) -> GpuInventory:
    if cfg.inventory == "static":
        return StaticInventory(
            [GpuDevice(int(d["index"]), d.get("name", "gpu"), int(d["total_mb"])) for d in cfg.devices]
        )
    return NvidiaSmiInventory()
