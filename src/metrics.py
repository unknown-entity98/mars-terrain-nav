"""Segmentation metrics built on a running confusion matrix.

A confusion matrix is accumulated batch by batch, so evaluation never has to
hold every prediction in memory, and per-class pixel counts come for free.
"""
import numpy as np

from src.data import UNLABELED


def confusion(pred: np.ndarray, target: np.ndarray, n_classes: int,
              ignore: int = UNLABELED) -> np.ndarray:
    """n_classes x n_classes pixel counts; rows = true class, cols = predicted.

    Pixels where target == ignore are dropped before counting.
    """
    pred = np.asarray(pred).ravel()
    target = np.asarray(target).ravel()
    keep = target != ignore
    pred, target = pred[keep].astype(np.int64), target[keep].astype(np.int64)
    if pred.size and (pred.min() < 0 or pred.max() >= n_classes):
        raise ValueError("prediction contains a class id outside 0..n_classes-1")
    if target.size and target.max() >= n_classes:
        raise ValueError("target contains a class id outside 0..n_classes-1")
    idx = n_classes * target + pred
    return np.bincount(idx, minlength=n_classes * n_classes).reshape(n_classes, n_classes)


def iou_per_class(cm: np.ndarray) -> np.ndarray:
    """IoU = TP / (TP + FP + FN) per class; NaN for a class absent from both."""
    cm = np.asarray(cm, dtype=np.float64)
    tp = np.diag(cm)
    fn = cm.sum(axis=1) - tp   # true class c, predicted something else
    fp = cm.sum(axis=0) - tp   # predicted c, true class something else
    union = tp + fp + fn
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(union > 0, tp / union, np.nan)


def mean_iou(cm: np.ndarray) -> float:
    """Mean IoU over the classes that appear in the labels or predictions."""
    return float(np.nanmean(iou_per_class(cm)))


def pixel_accuracy(cm: np.ndarray) -> float:
    cm = np.asarray(cm, dtype=np.float64)
    return float(np.trace(cm) / cm.sum()) if cm.sum() else float("nan")


def precision_recall(cm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per class: precision = TP / (TP + FP), recall = TP / (TP + FN); NaN where undefined."""
    cm = np.asarray(cm, dtype=np.float64)
    tp = np.diag(cm)
    predicted = cm.sum(axis=0)  # column sums: everything predicted as c
    actual = cm.sum(axis=1)     # row sums: everything truly c
    with np.errstate(invalid="ignore", divide="ignore"):
        precision = np.where(predicted > 0, tp / predicted, np.nan)
        recall = np.where(actual > 0, tp / actual, np.nan)
    return precision, recall
