"""Rock polygons and fusion, no dataset or YOLO needed."""
import numpy as np
import pytest

from src.rocks import BIG_ROCK, fuse, rock_polygons, yolo_label_lines


def test_one_polygon_per_blob_and_tiny_blobs_dropped():
    mask = np.zeros((100, 200), np.uint8)
    mask[10:30, 10:40] = BIG_ROCK      # blob 1
    mask[60:90, 150:190] = BIG_ROCK    # blob 2
    mask[50, 100] = BIG_ROCK           # single pixel: noise
    assert len(rock_polygons(mask)) == 2


def test_label_lines_are_normalised():
    mask = np.zeros((100, 200), np.uint8)
    mask[10:30, 10:40] = BIG_ROCK
    (line,) = yolo_label_lines(mask)
    parts = line.split()
    assert parts[0] == "0"
    coords = np.array(parts[1:], dtype=float)
    assert len(coords) % 2 == 0 and coords.min() >= 0 and coords.max() <= 1
    xs, ys = coords[0::2], coords[1::2]
    assert xs.min() == pytest.approx(10 / 200, abs=0.01) and ys.max() == pytest.approx(29 / 100, abs=0.01)


def test_fuse_yolo_replaces_terrain_rock_with_next_best():
    logits = np.zeros((4, 1, 3))
    logits[:, 0, 0] = [0, 2, 0, 5]   # terrain says big rock, bedrock next
    logits[:, 0, 1] = [3, 0, 0, 0]   # soil
    logits[:, 0, 2] = [3, 0, 0, 0]   # soil, but YOLO says rock here
    rock = np.array([[False, False, True]])
    assert fuse(logits, rock, "yolo").tolist() == [[1, 0, BIG_ROCK]]
    assert fuse(logits, rock, "union").tolist() == [[BIG_ROCK, 0, BIG_ROCK]]


def test_fuse_rejects_unknown_source():
    with pytest.raises(ValueError):
        fuse(np.zeros((4, 1, 1)), np.zeros((1, 1), bool), "both")
