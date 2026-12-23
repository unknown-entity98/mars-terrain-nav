"""A one-off scan of the masks: which classes each label contains, and how many pixels.

The scan is cached as JSON next to the code (cache/), so startup no longer
re-reads every mask, and the sampler can find images that contain big rock.
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image

from src.data import CLASSES, UNLABELED

CACHE_DIR = Path("cache")


def _scan(lbl_path: Path) -> dict:
    mask = np.array(Image.open(lbl_path))
    counts = np.bincount(mask.ravel(), minlength=256)
    return {"pixels": {int(c): int(counts[c]) for c in CLASSES if counts[c]},
            "labelled": int(counts.sum() - counts[UNLABELED])}


def class_index(pairs: list, name: str, cache_dir: Path = CACHE_DIR) -> dict:
    """Return {label filename: {"pixels": {class: count}, "labelled": n}} for these pairs.

    Cached in cache_dir/<name>.json and rebuilt for any label missing from the cache.
    """
    cache_dir.mkdir(exist_ok=True)
    path = cache_dir / f"{name}.json"
    index = json.loads(path.read_text()) if path.exists() else {}
    missing = [lbl for _, lbl in pairs if lbl.name not in index]
    for lbl in missing:
        index[lbl.name] = _scan(lbl)
    if missing:
        path.write_text(json.dumps(index))
    # JSON keys are strings; turn class ids back into ints
    return {k: {"pixels": {int(c): n for c, n in v["pixels"].items()}, "labelled": v["labelled"]}
            for k, v in index.items()}
