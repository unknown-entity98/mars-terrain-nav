from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from src.data import load_pair, UNLABELED

SIZE = 512  # resize all images and masks to this


class MarsDataset(Dataset):
    def __init__(self, pairs: list):
        # drop pairs whose mask is entirely unlabeled
        self.pairs = [
            (img, lbl) for img, lbl in pairs
            if not _all_unlabeled(lbl)
        ]

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        img_path, lbl_path = self.pairs[idx]
        img, mask = load_pair(img_path, lbl_path)

        # resize: image with bilinear, mask with nearest (never interpolate class ids)
        img_pil  = Image.fromarray(img).resize((SIZE, SIZE), Image.BILINEAR)
        mask_pil = Image.fromarray(mask).resize((SIZE, SIZE), Image.NEAREST)

        # image -> float tensor (1, H, W) in [0, 1]
        img_t = torch.from_numpy(np.array(img_pil)).float().unsqueeze(0) / 255.0

        # mask -> long tensor (H, W); UNLABELED pixels stay as 255 for ignore_index
        mask_t = torch.from_numpy(np.array(mask_pil)).long()

        return img_t, mask_t


def _all_unlabeled(lbl_path: Path) -> bool:
    mask = np.array(Image.open(lbl_path))
    return (mask == UNLABELED).all()
        