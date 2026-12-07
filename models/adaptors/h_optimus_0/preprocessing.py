"""Request -> list of tile paths; tiles -> normalised tensors."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from fm_serve.adaptors import InferenceRequest, InvalidInput

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
TILE_SIZE = 224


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


def check_tiles(paths: list[str], resize: bool) -> None:
    """Fail before inference, with the offending file named (headers only: cheap)."""
    from PIL import Image

    for path in paths:
        try:
            with Image.open(path) as image:
                size = image.size
        except Exception as exc:
            raise InvalidInput(f"cannot read image '{path}': {type(exc).__name__}: {exc}") from exc
        if size != (TILE_SIZE, TILE_SIZE) and not resize:
            raise InvalidInput(
                f"'{path}' is {size[0]}x{size[1]}; the model expects {TILE_SIZE}x{TILE_SIZE} tiles at "
                "0.5 microns/pixel. Re-tile, or set params.resize=true to resize the short side and "
                "centre-crop (this changes the effective magnification)."
            )


class TileDataset:
    """torch Dataset over tile files that passed ``check_tiles``."""

    def __init__(self, paths: list[str], transform: Any) -> None:
        self.paths, self.transform = paths, transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        from PIL import Image

        image = Image.open(self.paths[i]).convert("RGB")
        if image.size != (TILE_SIZE, TILE_SIZE):  # only reachable with resize=true, see check_tiles
            scale = TILE_SIZE / min(image.size)
            image = image.resize((max(TILE_SIZE, round(image.size[0] * scale)),
                                  max(TILE_SIZE, round(image.size[1] * scale))), Image.BICUBIC)
            left, top = (image.size[0] - TILE_SIZE) // 2, (image.size[1] - TILE_SIZE) // 2
            image = image.crop((left, top, left + TILE_SIZE, top + TILE_SIZE))
        return self.transform(image)
