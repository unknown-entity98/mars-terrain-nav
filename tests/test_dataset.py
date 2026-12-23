"""Dataset, index and loss tests on a tiny synthetic dataset (no AI4Mars needed)."""
import numpy as np
import pytest
import torch
from PIL import Image

from src.dataset import SIZE, MarsDataset
from src.index import class_index
from src.losses import dice_loss


@pytest.fixture
def pairs(tmp_path):
    rng = np.random.default_rng(0)
    out = []
    for i in range(4):
        img = rng.integers(0, 255, (700, 600), dtype=np.uint8)
        mask = np.zeros((700, 600), np.uint8)
        mask[:100] = 255                      # unlabelled sky
        if i % 2 == 0:
            mask[600:650, 500:550] = 3        # big rock near a corner
        ip, lp = tmp_path / f"im{i}.JPG", tmp_path / f"im{i}.png"
        Image.fromarray(img).save(ip, format="PNG")
        Image.fromarray(mask).save(lp)
        out.append((ip, lp))
    blank = tmp_path / "blank.png"
    Image.fromarray(np.full((700, 600), 255, np.uint8)).save(blank)
    out.append((out[0][0], blank))
    return out


def test_index_finds_rock_and_drops_blank(pairs, tmp_path):
    index = class_index(pairs, "t", cache_dir=tmp_path / "cache")
    ds = MarsDataset(pairs, mode="full", index=index)
    assert len(ds) == 4                       # all-unlabelled mask dropped
    assert ds.has_rock == [True, False, True, False]
    assert (tmp_path / "cache" / "t.json").exists()


@pytest.mark.parametrize("mode,shape", [("resize", (SIZE, SIZE)), ("crop", (SIZE, SIZE)), ("full", (700, 600))])
def test_modes_give_expected_shapes(pairs, tmp_path, mode, shape):
    ds = MarsDataset(pairs, mode=mode, index=class_index(pairs, "t", cache_dir=tmp_path))
    img, mask = ds[0]
    assert img.shape == (1, *shape) and mask.shape == shape
    assert img.dtype == torch.float32 and 0 <= img.min() and img.max() <= 1
    assert set(mask.unique().tolist()) <= {0, 1, 2, 3, 255}


def test_rock_crop_contains_big_rock(pairs, tmp_path):
    ds = MarsDataset(pairs, mode="crop", index=class_index(pairs, "t", cache_dir=tmp_path), rock_crop_prob=1.0)
    for _ in range(10):
        _, mask = ds[0]
        assert (mask == 3).any()


def test_flip_keeps_image_and_mask_aligned(pairs, tmp_path):
    # the rock is a bright square in the image and class 3 in the mask; a flip must move both
    img_path, lbl_path = pairs[0]
    img = np.zeros((700, 600), np.uint8)
    img[600:650, 500:550] = 255
    Image.fromarray(img).save(img_path, format="PNG")
    ds = MarsDataset([(img_path, lbl_path)], mode="full", augment=True)
    for _ in range(10):
        x, m = ds[0]
        assert ((x[0] > 0.5) == (m == 3)).all()


def test_dice_loss_small_when_right_large_when_wrong():
    target = torch.tensor([[[0, 1], [2, 255]]])
    good = torch.full((1, 4, 2, 2), -10.0)
    for (r, c), k in {(0, 0): 0, (0, 1): 1, (1, 0): 2}.items():
        good[0, k, r, c] = 10.0
    bad = good.roll(1, dims=1)
    assert dice_loss(good, target) < 0.4 < dice_loss(bad, target)


def test_distill_loss_zero_when_matching_and_pulls_student_toward_teacher():
    import torch
    from src.losses import distill_loss
    torch.manual_seed(0)
    teacher = torch.randn(2, 4, 8, 8)
    assert distill_loss(teacher.clone(), teacher).item() < 1e-6
    student = torch.zeros(2, 4, 8, 8, requires_grad=True)
    before = distill_loss(student, teacher)
    before.backward()
    with torch.no_grad():
        after = distill_loss(student - 1.0 * student.grad, teacher)
    assert before.item() > 0 and after.item() < before.item()
