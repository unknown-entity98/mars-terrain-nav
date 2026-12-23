"""PyTorch dataset over AI4Mars pairs, in three modes.

resize: whole image and mask shrunk to SIZE x SIZE (the first run's setup)
crop:   a random SIZE x SIZE crop at native resolution (keeps rock detail)
full:   native resolution, no resizing (used for evaluation)
"""
import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from src.data import UNLABELED, load_pair

SIZE = 512
BIG_ROCK = 3


class MarsDataset(Dataset):
    def __init__(self, pairs: list, mode: str = "resize", augment: bool = False,
                 index: dict | None = None, rock_crop_prob: float = 0.0):
        """index: from src.index.class_index; used to drop all-unlabelled masks and to
        centre crops on big rock. rock_crop_prob: in crop mode, the chance that a crop
        from an image with big rock is placed over a big-rock pixel."""
        if mode not in ("resize", "crop", "full"):
            raise ValueError(f"unknown mode {mode!r}")
        self.mode, self.augment, self.rock_crop_prob = mode, augment, rock_crop_prob
        if index is not None:
            self.pairs = [(i, l) for i, l in pairs if index[l.name]["labelled"] > 0]
            self.has_rock = [BIG_ROCK in index[l.name]["pixels"] for _, l in self.pairs]
        else:
            self.pairs = [(i, l) for i, l in pairs
                          if not (np.array(Image.open(l)) == UNLABELED).all()]
            self.has_rock = [False] * len(self.pairs)

    def __len__(self):
        return len(self.pairs)

    def _crop_box(self, mask: np.ndarray, idx: int):
        h, w = mask.shape
        if h <= SIZE and w <= SIZE:
            return 0, 0
        if self.has_rock[idx] and random.random() < self.rock_crop_prob:
            ys, xs = np.nonzero(mask == BIG_ROCK)
            if len(ys):
                k = random.randrange(len(ys))
                top = min(max(ys[k] - SIZE // 2, 0), h - SIZE)
                left = min(max(xs[k] - SIZE // 2, 0), w - SIZE)
                return top, left
        return random.randint(0, h - SIZE), random.randint(0, w - SIZE)

    def __getitem__(self, idx):
        img_path, lbl_path = self.pairs[idx]
        img, mask = load_pair(img_path, lbl_path)

        if self.mode == "resize":
            # image bilinear, mask nearest (never interpolate class ids)
            img = np.array(Image.fromarray(img).resize((SIZE, SIZE), Image.BILINEAR))
            mask = np.array(Image.fromarray(mask).resize((SIZE, SIZE), Image.NEAREST))
        elif self.mode == "crop":
            top, left = self._crop_box(mask, idx)
            img = img[top:top + SIZE, left:left + SIZE]
            mask = mask[top:top + SIZE, left:left + SIZE]

        img = img.astype(np.float32) / 255.0
        if self.augment:
            if random.random() < 0.5:  # left-right only: the sky is always at the top
                img, mask = img[:, ::-1], mask[:, ::-1]
            img = np.clip(img * random.uniform(0.9, 1.1) + random.uniform(-0.05, 0.05), 0, 1)

        img_t = torch.from_numpy(np.ascontiguousarray(img)).unsqueeze(0)  # (1, H, W) in [0, 1]
        mask_t = torch.from_numpy(np.ascontiguousarray(mask)).long()      # 255 stays for ignore_index
        return img_t, mask_t
