import torch
import torch.nn as nn
import torchvision.models.segmentation as seg_models

NUM_CLASSES = 4


def build_model() -> nn.Module:
    """FCN-ResNet50 pretrained on ImageNet, output head replaced for 4 Mars classes."""
    model = seg_models.fcn_resnet50(weights="DEFAULT")

    # replace the classifier head: 512 -> NUM_CLASSES
    model.classifier[4] = nn.Conv2d(512, NUM_CLASSES, kernel_size=1)

    # replace the auxiliary head too so no shape mismatch during training
    model.aux_classifier[4] = nn.Conv2d(256, NUM_CLASSES, kernel_size=1)

    return model


def forward(model: nn.Module, imgs: torch.Tensor) -> torch.Tensor:
    """Run model on a grayscale batch. Returns logits (B, NUM_CLASSES, H, W)."""
    # FCN was trained on 3-channel RGB; repeat the single channel 3 times
    imgs_rgb = imgs.repeat(1, 3, 1, 1)
    return model(imgs_rgb)["out"]
