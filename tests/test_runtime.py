"""End-to-end lifecycle tests: real worker processes, fake GPUs."""
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from fm_serve.api import create_app
from fm_serve.runtime import InvalidRequest, RuntimeFailure
from fm_serve.scheduler import InsufficientResources

GPU = {"resources": {"gpu": {"count": 1, "memory_mb": 50000}, "cpu": 1, "memory_mb": 512}}


def test_predict_cold_then_warm_then_unload(make_runtime):
    rt = make_runtime({"echo": {}})
    first = rt.predict("echo", "echo", {"text": "ab"}, {"repeat": 2})
    assert first["outputs"] == {"text": "abab"}
    assert first["metrics"]["cold_start"] is True
    assert Path(first["artifacts"][0]["path"]).is_file()

    second = rt.predict("echo", "echo", {"text": "x"})
    assert second["metrics"]["cold_start"] is False
    assert second["metadata"]["pid"] == first["metadata"]["pid"]

    assert rt.unload("echo") is True
    assert rt.instances() == []
    assert rt.scheduler.reservations() == []
    assert rt.unload("echo") is False


def test_keep_alive_zero_releases_gpu_after_the_request(make_runtime):
    rt = make_runtime({"m": GPU})
    out = rt.predict("m", "echo", {"text": "x"}, keep_alive_s=0)
    assert out["instance"] == {"id": out["instance"]["id"], "gpu_indices": [0], "released": True}
    assert out["metadata"]["cuda_visible_devices"] == "0"
    assert rt.instances() == [] and rt.scheduler.reservations() == []


def test_idle_model_is_evicted_to_make_room(make_runtime):
    rt = make_runtime({"a": GPU, "b": GPU})
    rt.predict("a", "echo", {"text": "x"})
    rt.predict("b", "echo", {"text": "x"})  # 50 GB + 50 GB does not fit on one 80 GB GPU
    assert [i["model"] for i in rt.instances()] == ["b"]


def test_busy_model_is_not_evicted(make_runtime):
    rt = make_runtime({"a": GPU, "b": GPU})
    rt.load("a")
    t = threading.Thread(target=rt.predict, args=("a", "echo", {"text": "x"}, {"sleep_s": 3}))
    t.start()
    time.sleep(0.5)
    with pytest.raises(InsufficientResources):
        rt.predict("b", "echo", {"text": "x"})
    t.join()
    assert [i["model"] for i in rt.instances()] == ["a"]


def test_pinned_model_is_not_evicted(make_runtime):
    rt = make_runtime({"a": GPU, "b": GPU})
    rt.load("a", keep_alive_s=-1)
    with pytest.raises(InsufficientResources):
        rt.load("b")


def test_idle_ttl_reaper(make_runtime):
    rt = make_runtime({"m": GPU})
    rt.predict("m", "echo", {"text": "x"}, keep_alive_s=0.3)
    assert rt.reap() == []
    time.sleep(0.4)
    assert len(rt.reap()) == 1
    assert rt.scheduler.reservations() == []


def test_dead_worker_is_detected_and_gpu_released(make_runtime):
    rt = make_runtime({"m": GPU})
    inst = rt.load("m")
    inst.handle.extra["proc"].kill()
    inst.handle.extra["proc"].wait()
    assert rt.reap() == [inst.id]
    assert rt.scheduler.reservations() == []
    assert rt.predict("m", "echo", {"text": "again"})["metrics"]["cold_start"] is True


def test_load_failure_reports_the_adapter_error_and_frees_the_gpu(make_runtime):
    rt = make_runtime({"m": {**GPU, "params": {"fail_on_load": True}}})
    with pytest.raises(RuntimeFailure, match="fail_on_load is set"):
        rt.load("m")
    assert rt.instances() == [] and rt.scheduler.reservations() == []


def test_concurrent_loads_share_one_instance(make_runtime):
    rt = make_runtime({"m": GPU})
    pids = []
    threads = [threading.Thread(target=lambda: pids.append(rt.predict("m", "echo", {"text": "x"})["metadata"]["pid"]))
               for _ in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(pids) == 4 and len(set(pids)) == 1


def test_invalid_requests(make_runtime):
    rt = make_runtime({"echo": {}})
    with pytest.raises(InvalidRequest, match="no task"):
        rt.predict("echo", "embed", {})
    with pytest.raises(InvalidRequest, match="inputs.text is required"):
        rt.predict("echo", "echo", {})
    with pytest.raises(InvalidRequest, match="does not exist"):
        rt.predict("echo", "echo", {"text": "x", "h5ad_path": "/nonexistent/x.h5ad"})


def test_http_api(make_runtime):
    rt = make_runtime({"echo": {}, "m": GPU})
    with TestClient(create_app(rt.settings, rt)) as client:
        models = client.get("/v1/models").json()["models"]
        assert {m["id"] for m in models} == {"echo", "m"}
        assert client.get("/v1/models/nope").status_code == 404

        r = client.post("/v1/predict", json={"model": "m", "task": "echo", "inputs": {"text": "hi"}})
        assert r.status_code == 200 and r.json()["outputs"]["text"] == "hi"
        gpu = client.get("/v1/gpus").json()["gpus"][0]
        assert gpu["reserved_mb"] == 50000 and len(gpu["instances"]) == 1
        assert client.get("/v1/instances").json()["instances"][0]["state"] == "ready"

        assert client.post("/v1/predict", json={"model": "m", "task": "echo", "inputs": {}}).status_code == 422
        assert client.post("/v1/models/m/unload").json()["unloaded"] is True
        assert client.get("/v1/gpus").json()["gpus"][0]["reserved_mb"] == 0
        client.post("/v1/models/echo/load")
    assert rt.instances() == []  # lifespan shutdown stops every worker


def test_missing_weights_are_reported_as_a_weights_error(make_runtime):
    from fm_serve.weights import WeightsError

    rt = make_runtime({"m": {**GPU, "weights": [{"name": "main", "source": "local", "uri": "/nonexistent/ckpt"}]}})
    with pytest.raises(WeightsError):
        rt.load("m")
    assert rt.instances() == [] and rt.scheduler.reservations() == []
    with TestClient(create_app(rt.settings, rt)) as client:
        r = client.post("/v1/predict", json={"model": "m", "task": "echo", "inputs": {"text": "x"}})
        assert r.status_code == 424 and r.json()["error"]["type"] == "WeightsError"


def test_worker_exits_when_the_runtime_process_dies(tmp_path):
    """A killed control plane must not leave workers holding GPUs."""
    import os
    import signal
    import subprocess
    import sys
    import textwrap

    from conftest import make_repo

    make_repo(tmp_path / "repo", {"m": GPU})
    script = textwrap.dedent(f"""
        import time
        from fm_serve.runtime import ModelRuntime
        from fm_serve.settings import GpuSettings, Settings
        rt = ModelRuntime(Settings(repo_root={str(tmp_path / "repo")!r}, backend="process",
            weights_dir={str(tmp_path / "w")!r}, data_dir={str(tmp_path / "d")!r}, state_dir={str(tmp_path / "s")!r},
            port_range=(18400, 18449), gpu=GpuSettings(inventory="static", devices=[{{"index": 0, "total_mb": 81559}}])))
        print(rt.load("m").handle.pid, flush=True)
        time.sleep(600)
    """)
    proc = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE, text=True,
                            env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
    worker_pid = int(proc.stdout.readline())
    os.kill(worker_pid, 0)  # alive
    proc.send_signal(signal.SIGKILL)
    proc.wait()
    deadline = time.time() + 20
    while time.time() < deadline:
        try:
            os.kill(worker_pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.5)
    os.kill(worker_pid, signal.SIGKILL)
    pytest.fail("worker survived its runtime")
