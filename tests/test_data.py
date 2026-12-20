"""Loader tests. They need the dataset, so they skip on a machine without it.

Point them at the data with AI4MARS_ROOT=/path/to/ai4mars-dataset-merged-0.6
(defaults to data/ai4mars-dataset-merged-0.6).
"""
from pathlib import Path

import pytest

from src.data import CLASSES, DATA_ROOT, UNLABELED, list_pairs, load_pair

pytestmark = pytest.mark.skipif(
    not (Path(DATA_ROOT) / "msl").is_dir(),
    reason=f"AI4Mars not found at {DATA_ROOT}",
)
VALID = set(CLASSES) | {UNLABELED}


@pytest.mark.parametrize("split", ["train", "min1", "min2", "min3"])
def test_split_has_pairs(split):
    assert len(list_pairs(DATA_ROOT, split)) > 0


@pytest.mark.parametrize("split", ["train", "min2"])
def test_first_pair_shapes_and_values(split):
    img, mask = load_pair(*list_pairs(DATA_ROOT, split)[0])
    assert img.shape[:2] == mask.shape[:2]
    assert set(mask.flatten().tolist()) <= VALID


def test_test_masks_pair_with_matching_image():
    # gold test masks carry a _merged suffix; the pairing must strip it
    for img, lbl in list_pairs(DATA_ROOT, "min2")[:20]:
        assert img.stem == lbl.stem.replace("_merged", "")


def test_unknown_split_rejected():
    with pytest.raises(ValueError):
        list_pairs(DATA_ROOT, "val")
