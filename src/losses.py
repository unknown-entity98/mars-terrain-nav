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


def distill_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor,
                 temperature: float = 2.0) -> torch.Tensor:
    """KL divergence from the teacher's softened class probabilities to the student's, per pixel.

    Uses every pixel, labelled or not: many AI4Mars pixels carry no label (sky, rover, far
    terrain), and the teacher still has an opinion there. The T^2 factor keeps gradients on the same scale as
    cross-entropy whatever the temperature (Hinton et al., 2015).
    """
    t = temperature
    log_p_student = F.log_softmax(student_logits / t, dim=1)
    p_teacher = F.softmax(teacher_logits / t, dim=1)
    kl = (p_teacher * (p_teacher.clamp_min(1e-8).log() - log_p_student)).sum(1)  # (N, H, W)
    return kl.mean() * t * t
