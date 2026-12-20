"""Load AI4Mars (MSL Navcam) images and terrain masks."""
import os
import warnings
from pathlib import Path

import numpy as np
from PIL import Image

# Class ids as stored in the AI4Mars label PNGs.
CLASSES = {
    0: "soil",
    1: "bedrock",
    2: "sand",
    3: "big rock",
}
UNLABELED = 255  # sky, rover body, far terrain: ignored in training and evaluation

# Where the unzipped dataset lives. Override with the AI4MARS_ROOT environment variable.
DATA_ROOT = os.environ.get("AI4MARS_ROOT", "data/ai4mars-dataset-merged-0.6")

TEST_SPLITS = ("min1", "min2", "min3")


def list_pairs(root: str = DATA_ROOT, split: str = "train") -> list[tuple[Path, Path]]:
    """Return (image_path, mask_path) pairs found under root.

    split: 'train' or one of 'min1', 'min2', 'min3' for the gold test sets.
    Labels whose image can't be found are dropped, and the count is reported,
    so a wrong path or name rule can't silently shrink the dataset.
    """
    root = Path(root)
    img_dir = root / "msl/ncam/images/edr"
    img_by_stem = {p.stem: p for p in sorted(img_dir.glob("*.JPG"))}

    if split == "train":
        lbl_dir = root / "msl/ncam/labels/train"
    elif split in TEST_SPLITS:
        lbl_dir = root / f"msl/ncam/labels/test/masked-gold-{split}-100agree"
    else:
        raise ValueError(f"split must be 'train' or one of {TEST_SPLITS}, got {split!r}")

    pairs, missing = [], []
    for lbl in sorted(lbl_dir.glob("*.png")):
        # test masks carry a _merged suffix that the image name doesn't
        stem = lbl.stem.replace("_merged", "")
        img = img_by_stem.get(stem)
        if img is None:
            missing.append(lbl.name)
        else:
            pairs.append((img, lbl))

    assert len(pairs) > 0, f"No pairs found for split='{split}' under {root}"
    if missing:
        warnings.warn(
            f"split='{split}': {len(missing)} of {len(missing) + len(pairs)} labels "
            f"have no matching image and were dropped (first: {missing[0]})"
        )
    return pairs


def load_pair(image_path: Path, mask_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return (image, mask) as uint8 arrays; the mask keeps its raw class ids."""
    img = np.array(Image.open(image_path))
    mask = np.array(Image.open(mask_path))
    return img, mask
