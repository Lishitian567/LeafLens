"""CNN-Transformer hybrid with CBAM attention (transfer-learning based).

Our own clean implementation in the spirit of the GA-CCB model (Zou et al. 2025):
a *pretrained* ResNet-50 stem supplies strong local features (transfer learning),
CBAM sharpens fine-grained channel/spatial detail, and a Transformer encoder on
top captures long-range / global context. A from-scratch ViT-style stem is
unstable at these data sizes and, more importantly, would not use transfer
learning, which is the core of the assignment.
"""
import torch
import torch.nn as nn
import torchvision

from .attention import CBAM


class TransformerHead(nn.Module):
    """Project CNN features -> CBAM -> Transformer encoder -> classification.

    ``cls_token`` / ``pos_embed`` are zero-initialised so the head starts
    near-identity: on the first step the Transformer sees the (projected)
    pretrained features with no positional perturbation, so it cannot corrupt
    them before the linear head has adapted. This mirrors the zero-init fix used
    for ``SpatialAttention`` (a randomly initialised module here would destroy
    pretrained features and restart learning from scratch).
    """

    def __init__(self, in_channels: int, emb_size: int, num_classes: int,
                 depth: int, num_heads: int, drop_p: float, n_patches: int):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, emb_size, kernel_size=1)
        self.cbam = CBAM(emb_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, emb_size))
        self.pos_embed = nn.Parameter(torch.zeros(1, n_patches + 1, emb_size))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=emb_size, nhead=num_heads, dim_feedforward=emb_size * 4,
            dropout=drop_p, activation="gelu", batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.norm = nn.LayerNorm(emb_size)
        self.fc = nn.Linear(emb_size, num_classes)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        x = self.proj(feat)                       # B, E, H, W
        x = self.cbam(x)                          # channel + spatial attention
        tokens = x.flatten(2).transpose(1, 2)     # B, H*W, E
        cls = self.cls_token.expand(tokens.size(0), -1, -1)
        tokens = torch.cat([cls, tokens], dim=1) + self.pos_embed
        tokens = self.encoder(tokens)             # B, 1+H*W, E
        return self.fc(self.norm(tokens[:, 0]))


class HybridViT(nn.Module):
    """Pretrained ResNet-50 stem (conv1..layer3 -> 14x14x1024) -> TransformerHead."""

    def __init__(self, num_classes: int, backbone: str = "resnet50",
                 emb_size: int = 384, depth: int = 4, num_heads: int = 6,
                 drop_p: float = 0.1):
        super().__init__()
        weights_cls = getattr(torchvision.models, "ResNet50_Weights")
        pretrained = getattr(torchvision.models, backbone)(weights=weights_cls.DEFAULT)
        # Stem up to layer3 keeps a 14x14 feature map at 1024 channels (224 input).
        self.stem = nn.Sequential(
            pretrained.conv1, pretrained.bn1, pretrained.relu, pretrained.maxpool,
            pretrained.layer1, pretrained.layer2, pretrained.layer3,
        )
        in_channels = 1024  # ResNet-50 layer3 output channels
        n_patches = (224 // 16) ** 2  # 14x14 = 196 tokens
        self.head = TransformerHead(in_channels, emb_size, num_classes,
                                    depth, num_heads, drop_p, n_patches)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.stem(x)

    def classify_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classify_features(self.forward_features(x))
