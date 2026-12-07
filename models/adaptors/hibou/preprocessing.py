"""Request -> list of tile paths -> RGB images."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from fm_serve.adaptors import InferenceRequest, InvalidInput

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


def collect_tiles(request: InferenceRequest) -> list[str]:
    """``inputs.image_paths`` (list) and/or ``inputs.image_dir`` (searched recursively, sorted)."""
    paths = [str(p) for p in request.inputs.get("image_paths") or []]
    image_dir = request.inputs.get("image_dir")
    if image_dir:
        found = sorted(str(p) for p in Path(image_dir).rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
        if not found:
            raise InvalidInput(f"inputs.image_dir '{image_dir}' contains no images ({sorted(IMAGE_SUFFIXES)})")
        paths += found
    if not paths:
        raise InvalidInput("provide inputs.image_paths (list of tile files) or inputs.image_dir")
    if len(set(paths)) != len(paths):
        raise InvalidInput("the same image path was given more than once")
    return paths


def load_images(paths: list[str]) -> list[Any]:
    from PIL import Image

    images = []
    for path in paths:
        try:
            images.append(Image.open(path).convert("RGB"))
        except Exception as exc:
            raise InvalidInput(f"cannot read image '{path}': {type(exc).__name__}: {exc}") from exc
    return images
