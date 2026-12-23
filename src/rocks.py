"""Big rocks as separate objects: masks to YOLO polygons, and YOLO masks back into a terrain map.

The terrain model labels every pixel; big rocks are rare (0.9% of labelled pixels)
and come as discrete blobs, which is what an instance segmenter like YOLO is built for.
"""
import cv2
import numpy as np

from src.data import UNLABELED

BIG_ROCK = 3
MIN_AREA = 50  # pixels; smaller blobs are label noise more often than rocks


def rock_polygons(mask: np.ndarray, min_area: int = MIN_AREA) -> list[np.ndarray]:
    """One polygon per connected big-rock blob, as (N, 2) arrays of x, y in pixels."""
    binary = (mask == BIG_ROCK).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polys = []
    for c in contours:
        if cv2.contourArea(c) >= min_area and len(c) >= 3:
            polys.append(c.reshape(-1, 2))
    return polys


def yolo_label_lines(mask: np.ndarray, class_id: int = 0, min_area: int = MIN_AREA) -> list[str]:
    """YOLO segmentation label lines: 'class x1 y1 x2 y2 ...' with coordinates in 0..1."""
    h, w = mask.shape
    lines = []
    for poly in rock_polygons(mask, min_area):
        coords = np.column_stack([poly[:, 0] / w, poly[:, 1] / h]).clip(0, 1).ravel()
        lines.append(" ".join([str(class_id)] + [f"{v:.6f}" for v in coords]))
    return lines


def fuse(terrain_logits: np.ndarray, rock_mask: np.ndarray, source: str = "yolo") -> np.ndarray:
    """Combine a terrain model's logits (C, H, W) with a YOLO big-rock mask (H, W) into one class map.

    source="yolo":  big rock comes only from YOLO; where the terrain model said big rock
                    and YOLO didn't, use the terrain model's next-best class.
    source="union": big rock wherever either model says so.
    """
    pred = terrain_logits.argmax(0)
    if source == "yolo":
        without_rock = terrain_logits.copy()
        without_rock[BIG_ROCK] = -np.inf
        pred = np.where(pred == BIG_ROCK, without_rock.argmax(0), pred)
    elif source != "union":
        raise ValueError(f"source must be 'yolo' or 'union', got {source!r}")
    return np.where(rock_mask, BIG_ROCK, pred)


def has_labelled_pixels(mask: np.ndarray) -> bool:
    return bool((mask != UNLABELED).any())
