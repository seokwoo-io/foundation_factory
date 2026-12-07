import pytest

from fm_serve.manifest import GpuRequirement, Resources
from fm_serve.scheduler import Candidate, Evict, GpuDevice, InsufficientResources, Placement, Scheduler, StaticInventory
from fm_serve.settings import GpuSettings


def sched(devices, **cfg):
    return Scheduler(StaticInventory(devices), GpuSettings(headroom_mb=1000, **cfg))


def res(mb, count=1):
    return Resources(gpu=GpuRequirement(count=count, memory_mb=mb))


def test_cpu_only_model_needs_no_gpu():
    assert sched([]).place("a", res(0, count=0)) == Placement([])


def test_best_fit_packs_the_tightest_gpu():
    s = sched([GpuDevice(0, "big", 80000), GpuDevice(1, "small", 24000)])
    assert s.place("a", res(10000)).gpu_indices == [1]
    assert s.place("b", res(20000)).gpu_indices == [0]  # no longer fits on 1
    assert s.place("c", res(10000)).gpu_indices == [1]


def test_reservations_are_released():
    s = sched([GpuDevice(0, "g", 24000)])
    s.place("a", res(20000))
    with pytest.raises(InsufficientResources):
        s.place("b", res(20000))
    s.release("a")
    assert s.place("b", res(20000)).gpu_indices == [0]


def test_evicts_least_recently_used_and_only_what_is_needed():
    s = sched([GpuDevice(0, "g", 81000)])
    for name in ("old", "mid", "new"):
        s.place(name, res(25000))
    idle = [Candidate("new", 30.0), Candidate("old", 10.0), Candidate("mid", 20.0)]
    assert s.place("x", res(20000), idle) == Evict(["old"])
    assert s.place("y", res(50000), idle) == Evict(["mid", "old"])
    # eviction is a decision only: nothing was reserved or released
    assert {r.instance_id for r in s.reservations()} == {"old", "mid", "new"}


def test_does_not_evict_instances_on_other_gpus():
    s = sched([GpuDevice(0, "g", 41000), GpuDevice(1, "g", 41000)], policy="first_fit")
    assert s.place("a", res(30000)).gpu_indices == [0]
    assert s.place("b", res(30000)).gpu_indices == [1]
    s.place("c", res(8000))
    decision = s.place("x", res(35000), [Candidate("a", 1.0), Candidate("b", 2.0)])
    assert decision == Evict(["b"])  # a alone would not free enough on gpu 0 (c is there too)


def test_busy_instances_are_never_evicted():
    s = sched([GpuDevice(0, "g", 41000)])
    s.place("busy", res(30000))
    with pytest.raises(InsufficientResources):
        s.place("x", res(30000), evictable=[])


def test_request_larger_than_any_gpu_is_rejected_without_eviction():
    s = sched([GpuDevice(0, "g", 24000)])
    s.place("a", res(1000))
    with pytest.raises(InsufficientResources, match="largest usable GPU"):
        s.place("x", res(30000), [Candidate("a", 1.0)])


def test_external_gpu_usage_is_respected():
    s = sched([GpuDevice(0, "g", 80000, used_mb=70000)])
    with pytest.raises(InsufficientResources):
        s.place("a", res(20000))
    assert sched([GpuDevice(0, "g", 80000, used_mb=70000)], respect_external_usage=False).place("a", res(20000))


def test_multi_gpu_request():
    s = sched([GpuDevice(0, "g", 24000), GpuDevice(1, "g", 24000), GpuDevice(2, "g", 24000)])
    s.place("a", res(20000))
    assert len(s.place("b", res(20000, count=2)).gpu_indices) == 2
    with pytest.raises(InsufficientResources):
        s.place("c", res(20000, count=2))
