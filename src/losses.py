import torch
import torch.nn.functional as F

from src.data import UNLABELED


def dice_loss(logits: torch.Tensor, target: torch.Tensor, ignore: int = UNLABELED,
              eps: float = 1.0) -> torch.Tensor:
    """Soft Dice loss averaged over classes; ignores unlabelled pixels.

    Dice rewards overlap the way IoU does, so a rare class counts as much as a common one.
    """
    n_classes = logits.shape[1]
    valid = (target != ignore).unsqueeze(1).float()
    probs = logits.softmax(dim=1) * valid
    onehot = F.one_hot(target.clamp(0, n_classes - 1), n_classes).permute(0, 3, 1, 2).float() * valid
    dims = (0, 2, 3)
    inter = (probs * onehot).sum(dims)
    total = probs.sum(dims) + onehot.sum(dims)
    return 1 - ((2 * inter + eps) / (total + eps)).mean()
