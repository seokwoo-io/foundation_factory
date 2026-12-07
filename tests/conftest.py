from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import yaml

from fm_serve.runtime import ModelRuntime
from fm_serve.settings import GpuSettings, Settings

REPO = Path(__file__).resolve().parents[1]
ECHO = REPO / "models" / "custom" / "echo"


def make_repo(root: Path, models: dict[str, dict]) -> None:
    """A throwaway repository whose models are copies of the echo adapter."""
    (root / "models" / "manifests").mkdir(parents=True)
    base = yaml.safe_load((ECHO / "manifest.yaml").read_text())
    for model_id, overrides in models.items():
        d = root / "models" / "custom" / model_id
        d.mkdir(parents=True)
        shutil.copy(ECHO / "adapter.py", d / "adapter.py")
        manifest = {**base, "id": model_id, **overrides,
                    "adapter": {"path": f"models/custom/{model_id}", "entrypoint": "adapter:EchoAdapter"}}
        (d / "manifest.yaml").write_text(yaml.safe_dump(manifest))


@pytest.fixture
def make_runtime(tmp_path):
    runtimes: list[ModelRuntime] = []

    def factory(models: dict[str, dict], gpus: list[int] = (81559,), **settings_kw) -> ModelRuntime:
        root = tmp_path / "repo"
        make_repo(root, models)
        settings = Settings(
            repo_root=root, backend="process", weights_dir=tmp_path / "weights", data_dir=tmp_path / "data",
            state_dir=tmp_path / "state", port_range=(18300, 18399),
            gpu=GpuSettings(inventory="static", headroom_mb=1024,
                            devices=[{"index": i, "total_mb": mb} for i, mb in enumerate(gpus)]),
            **settings_kw,
        )
        runtime = ModelRuntime(settings)
        assert not runtime.registry.errors, runtime.registry.errors
        runtimes.append(runtime)
        return runtime

    yield factory
    for runtime in runtimes:
        runtime.shutdown()
