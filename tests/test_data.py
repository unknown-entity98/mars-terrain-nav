"""Tests for src/data.py."""
from src.data import list_pairs, load_pair, CLASSES, UNLABELED

DATA_ROOT = "data/ai4mars-dataset-merged-0.6"


def test_list_pairs_not_empty():
    pairs = list_pairs(DATA_ROOT)
    assert len(pairs) > 0


def test_image_mask_same_size():
    pairs = list_pairs(DATA_ROOT)
    img, mask = load_pair(*pairs[0])
    assert img.shape[:2] == mask.shape[:2]


def test_mask_values_valid():
    pairs = list_pairs(DATA_ROOT)
    _, mask = load_pair(*pairs[0])
    valid = set(CLASSES.keys()) | {UNLABELED}
    assert set(mask.flatten().tolist()).issubset(valid)