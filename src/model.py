import torch
import torch.nn as nn
import torchvision.models.segmentation as seg_models

NUM_CLASSES = 4

# The pretrained weights expect inputs normalised with ImageNet statistics.
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def build_model() -> nn.Module:
    """FCN-ResNet50 with its head replaced for the 4 Mars classes.

    weights="DEFAULT" is torchvision's COCO_WITH_VOC_LABELS_V1: the whole network
    was trained for segmentation on a subset of COCO (20 Pascal VOC classes),
    on top of an ImageNet-pretrained ResNet-50 backbone.
    """
    model = seg_models.fcn_resnet50(weights="DEFAULT")
    model.classifier[4] = nn.Conv2d(512, NUM_CLASSES, kernel_size=1)
    # The auxiliary head isn't used in the loss, so drop it instead of computing it every step.
    model.aux_classifier = None
    return model


def forward(model: nn.Module, imgs: torch.Tensor, normalize: bool = True) -> torch.Tensor:
    """Run the model on a grayscale batch in [0, 1]. Returns logits (B, NUM_CLASSES, H, W).

    normalize=False reproduces the first run (commit c0c453c), which fed raw [0, 1]
    pixels; use it only to load checkpoints from that run.
    """
    imgs_rgb = imgs.repeat(1, 3, 1, 1)  # Navcam is single channel; the weights expect RGB
    if normalize:
        imgs_rgb = (imgs_rgb - IMAGENET_MEAN.to(imgs.device)) / IMAGENET_STD.to(imgs.device)
    return model(imgs_rgb)["out"]


def load_checkpoint(path, device="cpu") -> nn.Module:
    """Build the model and load weights, ignoring the aux head that older checkpoints carry."""
    model = build_model()
    state = torch.load(path, map_location=device)
    state = {k: v for k, v in state.items() if not k.startswith("aux_classifier.")}
    model.load_state_dict(state)
    return model.to(device).eval()
