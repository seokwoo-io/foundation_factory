#!/usr/bin/env python3
"""Download model weights declared in models/manifests/*.yaml.

Thin wrapper around ``fm-serve download`` for use before the package is installed:

    python scripts/download_models.py                    # default variant of every model
    python scripts/download_models.py tahoe-x1 gears
    python scripts/download_models.py tahoe-x1 --variant 3b
    python scripts/download_models.py --all-variants --dry-run

What to fetch and from where (Hugging Face / URL / S3 / NAS) is defined per model in
its manifest; weights go to the weights directory (configs/runtime/default.yaml),
never into models/. HF_TOKEN is read from the environment or .env.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fm_serve.cli import app  # noqa: E402

if __name__ == "__main__":
    app(args=["download", *sys.argv[1:]])
