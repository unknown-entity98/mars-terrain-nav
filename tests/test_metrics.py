"""Metric tests: no dataset needed."""
import numpy as np
import pytest

from src.data import UNLABELED
from src.metrics import confusion, iou_per_class, mean_iou, pixel_accuracy


def test_perfect_prediction_scores_one():
    target = np.array([[0, 1], [2, 3]])
    cm = confusion(target, target, 4)
    assert np.allclose(iou_per_class(cm), 1.0)
    assert mean_iou(cm) == pytest.approx(1.0)


def test_hand_worked_example():
    # true:  0 0 1 1     pred: 0 1 1 1
    # class 0: TP=1 FN=1 FP=0 -> 1/2 ; class 1: TP=2 FN=0 FP=1 -> 2/3
    target = np.array([0, 0, 1, 1])
    pred = np.array([0, 1, 1, 1])
    ious = iou_per_class(confusion(pred, target, 2))
    assert ious == pytest.approx([0.5, 2 / 3])
    assert pixel_accuracy(confusion(pred, target, 2)) == pytest.approx(0.75)


def test_unlabelled_pixels_are_ignored():
    target = np.array([0, UNLABELED, UNLABELED])
    pred = np.array([0, 1, 1])
    cm = confusion(pred, target, 2)
    assert cm.sum() == 1
    assert iou_per_class(cm)[0] == pytest.approx(1.0)


def test_absent_class_is_nan_not_zero():
    cm = confusion(np.array([0, 0]), np.array([0, 0]), 3)
    ious = iou_per_class(cm)
    assert ious[0] == pytest.approx(1.0)
    assert np.isnan(ious[1]) and np.isnan(ious[2])
    assert mean_iou(cm) == pytest.approx(1.0)


def test_out_of_range_prediction_raises():
    with pytest.raises(ValueError):
        confusion(np.array([5]), np.array([0]), 4)


def test_precision_recall_hand_example():
    from src.metrics import precision_recall
    target = np.array([0, 0, 1, 1])
    pred = np.array([0, 1, 1, 1])
    p, r = precision_recall(confusion(pred, target, 2))
    assert p == pytest.approx([1.0, 2 / 3])
    assert r == pytest.approx([0.5, 1.0])


def test_precision_nan_when_class_never_predicted():
    from src.metrics import precision_recall
    p, r = precision_recall(confusion(np.array([0, 0]), np.array([0, 1]), 2))
    assert np.isnan(p[1]) and r[1] == pytest.approx(0.0)
