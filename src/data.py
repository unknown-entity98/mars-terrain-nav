"""Step 1a: load AI4Mars images and masks.

Fill in the TODOs one at a time. Run the test after each one.
"""
from pathlib import Path
from PIL import Image
import numpy as np

# TODO 1: from the dataset docs, write down the class ids and what each means.
# Don't guess: the docs also say what value marks "unlabeled" pixels.
CLASSES = {
    0: "soil",
    1: "bedrock",
    2: "sand",
    3: "big rock",
}
UNLABELED = 255 #pixels to ignore during training/eval


def list_pairs(root: str, split: str = "train") -> list[tuple[Path, Path]]:
    """Return (image_path, mask_path) pairs found under root.

    split: 'train' or one of 'min1', 'min2', 'min3' for the gold test sets.
    """
    root = Path(root)
    img_dir = root / "msl/ncam/images/edr"
    img_stem = {p.stem: p for p in sorted(img_dir.glob("*.JPG"))}

    if split == "train":
        lbl_dir = root / "msl/ncam/labels/train"
        pairs = []
        for lbl in sorted(lbl_dir.glob("*.png")):
            img = img_stem.get(lbl.stem)
            if img is not None:
                pairs.append((img, lbl))
    else:
        lbl_dir = root / f"msl/ncam/labels/test/masked-gold-{split}-100agree"
        pairs = []
        for lbl in sorted(lbl_dir.glob("*.png")):
            # test masks have a _merged suffix the image name does not
            stem = lbl.stem.replace("_merged", "")
            img = img_stem.get(stem)
            if img is not None:
                pairs.append((img, lbl))

    assert len(pairs) > 0, f"No pairs found for split='{split}' under {root}"
    return pairs


def load_pair(image_path: Path, mask_path: Path):
    img = np.array(Image.open(image_path))
    mask = np.array(Image.open(mask_path))
    return img, mask