"""Manifests shipped in the repository, and the weight store."""
from pathlib import Path

import pytest
import yaml

from fm_serve.manifest import ModelManifest, WeightSpec
from fm_serve.registry import ModelRegistry
from fm_serve.settings import Settings
from fm_serve.weights import WeightsError, WeightStore

REPO = Path(__file__).resolve().parents[1]
EXPECTED = {"gears", "state", "txpert", "tahoe-x1", "geneformer", "cpa", "chemcpa", "h-optimus-0", "hibou"}


@pytest.fixture
def settings(tmp_path):
    return Settings(repo_root=REPO, weights_dir=tmp_path / "w", data_dir=tmp_path / "d", state_dir=tmp_path / "s")


def test_every_shipped_manifest_is_valid(settings):
    registry = ModelRegistry(settings)
    assert registry.errors == {}
    assert EXPECTED <= {m.id for m in registry.list()}
    for m in registry.list():
        for rel in (m.runtime.dockerfile, m.runtime.requirements):
            assert rel is None or (REPO / rel).is_file(), f"{m.id}: missing {rel}"
        if m.id in EXPECTED:
            adapter = registry.adapter_dir(m)
            for name in ("adapter.py", "preprocessing.py", "postprocessing.py", "requirements.txt", "Dockerfile"):
                assert (adapter / name).is_file(), f"{m.id}: missing {name}"
        for variant in m.variants or {None: None}:
            resolved = m.resolve(variant)
            if resolved.resources.gpu.count:
                assert resolved.resources.gpu.memory_mb > 0, f"{resolved.key}: gpu.memory_mb not set"
            for w in resolved.weights:
                if w.source == "huggingface":
                    assert w.revision and len(w.revision) == 40, f"{resolved.key}/{w.name}: pin a commit sha"


def test_no_weights_inside_the_repository():
    suffixes = {".pt", ".ckpt", ".safetensors", ".bin", ".h5ad", ".pth"}
    found = [p for p in (REPO / "models").rglob("*") if p.suffix in suffixes]
    assert found == []


def test_unknown_manifest_keys_are_rejected():
    data = yaml.safe_load((REPO / "models/custom/echo/manifest.yaml").read_text())
    with pytest.raises(ValueError):
        ModelManifest.model_validate({**data, "gpu_memory": 10})
    with pytest.raises(ValueError, match="default_variant"):
        ModelManifest.model_validate({**data, "variants": {"a": {}}})
    with pytest.raises(ValueError, match="requires 'repo_id'"):
        WeightSpec(source="huggingface")


def test_variant_overrides(settings):
    m = ModelRegistry(settings).get("tahoe-x1")
    small, big = m.resolve(), m.resolve("3b")
    assert small.key == "tahoe-x1@70m" and small.params["model_size"] == "70m"
    assert big.resources.gpu.memory_mb > small.resources.gpu.memory_mb
    with pytest.raises(KeyError):
        m.resolve("nope")


def test_url_weights_are_fetched_extracted_and_locked(settings, tmp_path, monkeypatch):
    import http.server
    import threading
    import zipfile

    served = tmp_path / "served"
    served.mkdir()
    with zipfile.ZipFile(served / "ckpt.zip", "w") as zf:
        zf.writestr("ckpt/model.pt", "weights")
    (served / "page").write_text("<html>login</html>")

    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=str(served), **kw)

        def guess_type(self, path):
            return "text/html" if path.endswith("page") else super().guess_type(path)

        def log_message(self, *a):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        data = yaml.safe_load((REPO / "models/custom/echo/manifest.yaml").read_text())
        data["weights"] = [{"name": "main", "source": "url", "url": f"{base}/ckpt.zip", "extract": True}]
        model = ModelManifest.model_validate(data).resolve()
        store = WeightStore(settings)
        settings.ensure_dirs()
        with pytest.raises(WeightsError, match="not downloaded"):
            store.resolve(model)
        paths = store.ensure(model)
        assert (paths["main"] / "ckpt" / "model.pt").read_text() == "weights"
        assert store.resolve(model) == paths
        (served / "ckpt.zip").unlink()  # a second ensure must not touch the network
        assert store.ensure(model) == paths

        data["weights"] = [{"name": "main", "source": "url", "url": f"{base}/page"}]
        with pytest.raises(WeightsError, match="HTML page"):
            store.ensure(ModelManifest.model_validate(data).resolve())
    finally:
        server.shutdown()


def test_local_weights_are_used_in_place(settings, tmp_path):
    data = yaml.safe_load((REPO / "models/custom/echo/manifest.yaml").read_text())
    data["weights"] = [{"name": "main", "source": "local", "uri": "{weights_dir}/nas/ckpt"}]
    model = ModelManifest.model_validate(data).resolve()
    store = WeightStore(settings)
    with pytest.raises(WeightsError):
        store.ensure(model)
    (settings.weights_dir / "nas" / "ckpt").mkdir(parents=True)
    assert store.ensure(model) == {"main": settings.weights_dir / "nas" / "ckpt"}


def test_import_of_hand_downloaded_hf_weights_checks_sizes(settings, tmp_path, monkeypatch):
    from types import SimpleNamespace

    import huggingface_hub

    class FakeApi:
        def __init__(self, token=None):
            pass

        def repo_info(self, repo_id, **kw):
            files = {"config.json": 2, "pytorch_model.bin": 10, "logo.png": 5}
            return SimpleNamespace(sha="a" * 40, siblings=[SimpleNamespace(rfilename=k, size=v) for k, v in files.items()])

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    settings.ensure_dirs()
    store = WeightStore(settings)
    model = ModelRegistry(settings).resolve("h-optimus-0")
    src = tmp_path / "dl"
    src.mkdir()
    (src / "config.json").write_text("{}")
    with pytest.raises(WeightsError, match="pytorch_model.bin: missing"):
        store.import_files(model, "main", src)
    (src / "pytorch_model.bin").write_text("12345")  # still downloading
    with pytest.raises(WeightsError, match="incomplete download"):
        store.import_files(model, "main", src)
    assert not store.is_present("h-optimus-0", model.weights[0])

    (src / "pytorch_model.bin").write_text("1234567890")
    dest = store.import_files(model, "main", src, move=True)
    assert sorted(p.name for p in dest.iterdir()) == ["config.json", "pytorch_model.bin"]
    assert store.resolve(model) == {"main": dest}
    assert list(src.iterdir()) == []
