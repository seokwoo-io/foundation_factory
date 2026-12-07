"""Worker process: one model, one adapter, one HTTP port.

    python -m fm_serve.worker --spec /path/to/spec.json

The spec is written by the runtime (see ``fm_serve.runtime.lifecycle``):

    {"instance_id": ..., "model_id": ..., "variant": ..., "entrypoint": "adapter:Cls",
     "adapter_dir": ..., "weights": {"main": "/path"}, "params": {...},
     "device": "cuda", "work_dir": ..., "host": "127.0.0.1", "port": 18100,
     "supervisor_pid": 1234}   # optional: exit when this process disappears

Endpoints:
    GET  /health    -> {"status": "loading" | "ready" | "error", ...}
    POST /predict   -> standard response (see ``InferenceResult``)
    POST /shutdown  -> unload the model and exit

The HTTP server starts before the model loads, so the runtime can tell
"still loading" from "crashed".
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import signal
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from fm_serve.adaptors.base import (
    InferenceRequest,
    InvalidInput,
    LoadContext,
    ModelAdapter,
)


def _gpu_stats(reset: bool = False) -> dict[str, Any]:
    torch = sys.modules.get("torch")  # never import torch on the model's behalf
    try:
        if torch is None or not torch.cuda.is_available():
            return {}
        stats = {
            "gpu_allocated_mb": round(torch.cuda.memory_allocated() / 2**20, 1),
            "gpu_peak_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1),
        }
        if reset:
            torch.cuda.reset_peak_memory_stats()
        return stats
    except Exception:  # e.g. /health arrives while the adapter is still importing torch
        return {}


class Worker:
    def __init__(self, spec: dict[str, Any]) -> None:
        self.spec = spec
        self.status = "loading"
        self.error: str | None = None
        self.adapter: ModelAdapter | None = None
        self.load_seconds: float | None = None
        self.requests_served = 0
        self._predict_lock = threading.Lock()  # one request on the GPU at a time
        self.stop_event = threading.Event()

    # -- lifecycle ---------------------------------------------------------
    def load(self) -> None:
        started = time.monotonic()
        try:
            adapter_dir = Path(self.spec["adapter_dir"])
            sys.path.insert(0, str(adapter_dir))
            module_name, _, class_name = self.spec["entrypoint"].partition(":")
            cls = getattr(importlib.import_module(module_name), class_name)
            ctx = LoadContext(
                model_id=self.spec["model_id"],
                variant=self.spec.get("variant"),
                weights={k: Path(v) for k, v in self.spec.get("weights", {}).items()},
                params=self.spec.get("params", {}),
                device=self.spec.get("device", "cuda"),
                work_dir=Path(self.spec["work_dir"]),
                adapter_dir=adapter_dir,
            )
            ctx.work_dir.mkdir(parents=True, exist_ok=True)
            adapter = cls(ctx)
            adapter.load()
            self.adapter = adapter
            self.load_seconds = round(time.monotonic() - started, 2)
            self.status = "ready"
            print(f"[worker] {ctx.model_id} ready in {self.load_seconds}s", flush=True)
        except BaseException as exc:  # report, do not die: the runtime reads /health
            traceback.print_exc()
            self.error = f"{type(exc).__name__}: {exc}"
            self.status = "error"

    def shutdown(self) -> None:
        with self._predict_lock:
            if self.adapter is not None:
                try:
                    self.adapter.unload()
                except Exception:
                    traceback.print_exc()
                self.adapter = None
            self.status = "stopped"
        self.stop_event.set()

    # -- request handling --------------------------------------------------
    def health(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "error": self.error,
            "instance_id": self.spec.get("instance_id"),
            "model_id": self.spec.get("model_id"),
            "variant": self.spec.get("variant"),
            "pid": os.getpid(),
            "load_seconds": self.load_seconds,
            "requests_served": self.requests_served,
            **_gpu_stats(),
        }

    def predict(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if self.status != "ready" or self.adapter is None:
            return 503, {"status": "error", "error": {"type": "NotReady", "message": f"worker is {self.status}"}}
        request = InferenceRequest(
            request_id=body["request_id"],
            task=body["task"],
            inputs=body.get("inputs") or {},
            params=body.get("params") or {},
            output_dir=Path(body["output_dir"]),
        )
        with self._predict_lock:
            started = time.monotonic()
            _gpu_stats(reset=True)
            try:
                request.output_dir.mkdir(parents=True, exist_ok=True)
                result = self.adapter.run(request)
                payload = result.to_dict()
                json.dumps(payload)  # fail here, not while writing the response
            except InvalidInput as exc:
                return 422, {"status": "error", "error": {"type": "InvalidInput", "message": str(exc)}}
            except Exception as exc:
                traceback.print_exc()
                return 500, {
                    "status": "error",
                    "error": {"type": type(exc).__name__, "message": str(exc)},
                }
            self.requests_served += 1
            payload["status"] = "ok"
            payload["metrics"] = {
                "inference_seconds": round(time.monotonic() - started, 3),
                **_gpu_stats(),
            }
            return 200, payload


def _make_handler(worker: Worker) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _send(self, code: int, payload: dict[str, Any]) -> None:
            data = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                self._send(200, worker.health())
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b"{}"
            if self.path == "/predict":
                try:
                    body = json.loads(raw)
                    code, payload = worker.predict(body)
                except (json.JSONDecodeError, KeyError) as exc:
                    code, payload = 400, {
                        "status": "error",
                        "error": {"type": "BadRequest", "message": f"{type(exc).__name__}: {exc}"},
                    }
                self._send(code, payload)
            elif self.path == "/shutdown":
                self._send(200, {"status": "stopping"})
                threading.Thread(target=worker.shutdown, daemon=True).start()
            else:
                self._send(404, {"error": "not found"})

        def log_message(self, fmt: str, *args: Any) -> None:
            if "/health" not in (args[0] if args else ""):
                sys.stderr.write("[worker] " + fmt % args + "\n")

    return Handler


def _watch_supervisor(pid: int, worker: Worker) -> None:
    """Exit when the runtime that started us is gone, so a crashed control
    plane never leaves a worker holding a GPU."""
    while not worker.stop_event.wait(5):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            print(f"[worker] supervisor {pid} is gone; shutting down", flush=True)
            worker.shutdown()
            os._exit(0)  # load() may still be running on the main thread
        except PermissionError:
            pass  # exists, owned by another user


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="fm_serve.worker")
    parser.add_argument("--spec", default=os.environ.get("FM_SERVE_WORKER_SPEC"), required=False)
    args = parser.parse_args(argv)
    if not args.spec:
        parser.error("--spec or FM_SERVE_WORKER_SPEC is required")
    spec = json.loads(Path(args.spec).read_text())

    worker = Worker(spec)
    server = ThreadingHTTPServer((spec.get("host", "127.0.0.1"), int(spec["port"])), _make_handler(worker))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    signal.signal(signal.SIGTERM, lambda *_: threading.Thread(target=worker.shutdown, daemon=True).start())
    signal.signal(signal.SIGINT, lambda *_: threading.Thread(target=worker.shutdown, daemon=True).start())

    supervisor = spec.get("supervisor_pid")
    if supervisor:
        threading.Thread(target=_watch_supervisor, args=(int(supervisor), worker), daemon=True).start()

    worker.load()  # main thread: some frameworks insist on it
    worker.stop_event.wait()
    server.shutdown()
    return 0
