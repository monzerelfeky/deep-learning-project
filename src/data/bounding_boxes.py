
import json
import math
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def load_bounding_boxes(path):

    path = Path(path)

    if not path.is_absolute():
        path = REPO_ROOT / path

    if not path.is_file():
        raise FileNotFoundError(
            f"Bounding-box file not found: {path}"
        )

    with path.open("r", encoding="utf-8") as f:
        mapping = json.load(f)

    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("Invalid bounding-box mapping.")

    return mapping


def crop_bounding_box(image, bbox, margin=0.15):

    if not math.isfinite(margin) or margin < 0:
        raise ValueError("Invalid bounding-box margin.")

    x, y, width, height = map(float, bbox)

    if not all(
        math.isfinite(v)
        for v in [x, y, width, height]
    ):
        raise ValueError(f"Invalid bounding box: {bbox}")

    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid bounding-box size: {bbox}")

    left = max(0, math.floor(x - width * margin))

    top = max(0, math.floor(y - height * margin))

    right = min(
        image.width,
        math.ceil(x + width * (1 + margin))
    )

    bottom = min(
        image.height,
        math.ceil(y + height * (1 + margin))
    )

    if right <= left or bottom <= top:
        raise ValueError("Invalid crop coordinates.")

    return image.crop((left, top, right, bottom))
