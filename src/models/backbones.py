"""Backbones with pluggable attention (SE / CBAM).

Supported backbones:
    resnet18, resnet34, resnet50, resnet101
    efficientnet_b0, efficientnet_b3

`attention` in {"none", "se", "cbam"} selects the attention module injected
after each residual stage (ResNet) or after the final conv block (EfficientNet).
"""
import torch
import torch.nn as nn
import torchvision

from .attention import SELayer, CBAM

_WEIGHTS_ENUM = {
    "resnet18": "ResNet18_Weights",
    "resnet34": "ResNet34_Weights",
    "resnet50": "ResNet50_Weights",
    "resnet101": "ResNet101_Weights",
    "efficientnet_b0": "EfficientNet_B0_Weights",
    "efficientnet_b3": "EfficientNet_B3_Weights",
}

# Output channels per residual stage for ResNet.
_RESNET_STAGE_CHANNELS = {
    "resnet18": [64, 128, 256, 512],
    "resnet34": [64, 128, 256, 512],
    "resnet50": [256, 512, 1024, 2048],
    "resnet101": [256, 512, 1024, 2048],
}

# Final feature-map channels for EfficientNet variants.
_EFFICIENTNET_CHANNELS = {
    "efficientnet_b0": 1280,
    "efficientnet_b3": 1536,
}


def _make_attention(name: str, channels: int, reduction: int) -> nn.Module:
    if name == "se":
        return SELayer(channels, reduction)
    if name == "cbam":
        return CBAM(channels, reduction)
    return nn.Identity()


class ResNetAttention(nn.Module):
    """ResNet with optional SE/CBAM after every residual stage."""

    def __init__(self, name: str, num_classes: int, attention: str = "none",
                 reduction: int = 16, pretrained: bool = True):
        super().__init__()
        weights_cls = getattr(torchvision.models, _WEIGHTS_ENUM[name])
        weights = weights_cls.DEFAULT if pretrained else None
        backbone = getattr(torchvision.models, name)(weights=weights)

        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool
        self.stages = nn.ModuleList([backbone.layer1, backbone.layer2,
                                     backbone.layer3, backbone.layer4])
        channels = _RESNET_STAGE_CHANNELS[name]
        self.attns = nn.ModuleList(
            [_make_attention(attention, c, reduction) for c in channels]
        )
        self.avgpool = backbone.avgpool
        self.fc = nn.Linear(backbone.fc.in_features, num_classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        for stage, attn in zip(self.stages, self.attns):
            x = stage(x)
            x = attn(x)
        return x

    def classify_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classify_features(self.forward_features(x))


class EfficientNetAttention(nn.Module):
    """EfficientNet with optional SE/CBAM after the final conv block."""

    def __init__(self, name: str, num_classes: int, attention: str = "none",
                 reduction: int = 16, pretrained: bool = True):
        super().__init__()
        weights_cls = getattr(torchvision.models, _WEIGHTS_ENUM[name])
        weights = weights_cls.DEFAULT if pretrained else None
        backbone = getattr(torchvision.models, name)(weights=weights)

        self.features = backbone.features
        channels = _EFFICIENTNET_CHANNELS[name]
        self.attn = _make_attention(attention, channels, reduction)
        self.avgpool = backbone.avgpool
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.3, inplace=True),
            nn.Linear(channels, num_classes),
        )

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.attn(x)

    def classify_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classify_features(self.forward_features(x))


def build_model(backbone: str, num_classes: int, attention: str = "none",
                reduction: int = 16, pretrained: bool = True) -> nn.Module:
    """Build a model by backbone name with optional attention."""
    if backbone == "hybrid":
        from .hybrid import HybridViT
        return HybridViT(num_classes)
    if backbone.startswith("resnet"):
        return ResNetAttention(backbone, num_classes, attention, reduction, pretrained)
    if backbone.startswith("efficientnet"):
        return EfficientNetAttention(backbone, num_classes, attention, reduction, pretrained)
    raise ValueError(f"Unsupported backbone: {backbone}")
