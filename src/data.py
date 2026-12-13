"""Step 1a: load AI4Mars images and masks.

Fill in the TODOs one at a time. Run the test after each one.
"""
from pathlib import Path

# TODO 1: from the dataset docs, write down the class ids and what each means.
# Don't guess: the docs also say what value marks "unlabeled" pixels.
CLASSES = {
    # 0: "...",
}


def list_pairs(root: str) -> list[tuple[Path, Path]]:
    """Return (image_path, mask_path) pairs found under root.

    TODO 2: look at how the downloaded folders are actually laid out, then write this.
    Hint: sort both lists and assert the counts match before zipping them.
    """
    raise NotImplementedError


def load_pair(image_path: Path, mask_path: Path):
    """Return (image, mask) as numpy arrays.

    TODO 3: what dtype and shape does each come back as? Print them first.
    """
    raise NotImplementedError
