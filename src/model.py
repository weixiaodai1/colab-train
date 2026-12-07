import torch
import torch.nn as nn
from torchvision import models

_RESNET_BUILDERS = {
    "resnet18": (models.resnet18, models.ResNet18_Weights.DEFAULT),
    "resnet34": (models.resnet34, models.ResNet34_Weights.DEFAULT),
    "resnet50": (models.resnet50, models.ResNet50_Weights.DEFAULT),
}


def build_model(
    arch: str = "resnet18",
    num_classes: int = 10,
    pretrained: bool = False,
    cifar_stem: bool = True,
) -> nn.Module:
    """Build a torchvision ResNet classifier configured for CIFAR-10 or standard inputs."""
    if arch not in _RESNET_BUILDERS:
        supported = ", ".join(sorted(_RESNET_BUILDERS))
        raise ValueError(f"Unsupported architecture '{arch}'. Choose from: {supported}")

    builder, default_weights = _RESNET_BUILDERS[arch]
    weights = default_weights if pretrained else None
    model = builder(weights=weights)

    if cifar_stem and not pretrained:
        # Preserve 32x32 spatial resolution before residual stages
        model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        model.maxpool = nn.Identity()

    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model
