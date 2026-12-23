import torch
import torch.nn as nn
import torchvision.models.segmentation as seg_models

NUM_CLASSES = 4

# The pretrained weights expect inputs normalised with ImageNet statistics.
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

# Both use torchvision's COCO_WITH_VOC_LABELS_V1 weights when pretrained: trained for
# segmentation on a subset of COCO (20 Pascal VOC classes) on an ImageNet backbone.
MODELS = {
    "fcn_resnet50": (seg_models.fcn_resnet50, 512),
    "deeplabv3_mobilenet": (seg_models.deeplabv3_mobilenet_v3_large, 256),
}


def build_model(name: str = "fcn_resnet50", pretrained: bool = True) -> nn.Module:
    """A segmentation network with its last layer replaced for the 4 Mars classes."""
    if name not in MODELS:
        raise ValueError(f"model must be one of {list(MODELS)}, got {name!r}")
    ctor, head_in = MODELS[name]
    model = ctor(weights="DEFAULT") if pretrained else ctor(weights=None, weights_backbone=None)
    model.classifier[4] = nn.Conv2d(head_in, NUM_CLASSES, kernel_size=1)
    # The auxiliary head isn't used in the loss, so don't compute it every step.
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


def load_checkpoint(path, name: str = "fcn_resnet50", device="cpu") -> nn.Module:
    """Build the model and load weights, ignoring the aux head that older checkpoints carry."""
    model = build_model(name, pretrained=False)
    state = torch.load(path, map_location=device)
    state = {k: v for k, v in state.items() if not k.startswith("aux_classifier.")}
    model.load_state_dict(state)
    return model.to(device).eval()


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
