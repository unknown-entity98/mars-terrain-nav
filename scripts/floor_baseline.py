"""The floor any model has to beat: predict one class everywhere.

Bedrock is the most common class in the training masks (48.8% of labelled
pixels), so predicting it for every pixel is the 'do nothing clever' baseline.
Scored at native resolution on the gold test sets. Needs no model or GPU.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np

from src.data import CLASSES, DATA_ROOT, UNLABELED, list_pairs, load_pair
from src.metrics import confusion, iou_per_class, mean_iou, pixel_accuracy

MAJORITY_CLASS = 1  # bedrock


def main():
    for split in ("min1", "min2", "min3"):
        cm = np.zeros((len(CLASSES), len(CLASSES)), dtype=np.int64)
        for img_path, lbl_path in list_pairs(DATA_ROOT, split):
            _, mask = load_pair(img_path, lbl_path)
            pred = np.full_like(mask, MAJORITY_CLASS)
            cm += confusion(pred, mask, len(CLASSES), ignore=UNLABELED)
        ious = iou_per_class(cm)
        print(f"{split}: mIoU {mean_iou(cm):.3f}, pixel accuracy {pixel_accuracy(cm):.3f}")
        for c, name in CLASSES.items():
            print(f"  {name:>10}: IoU {ious[c]:.3f}   ({cm[c].sum():,} labelled px)")


if __name__ == "__main__":
    main()
