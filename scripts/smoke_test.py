"""Smoke test: build every model and run a dummy forward pass.

Run from the project root:
    python -m scripts.smoke_test
"""
import torch

from src.models import build_model
from src.utils import count_parameters, get_device


def main():
    device = get_device()
    print(f"device={device} | cuda_available={torch.cuda.is_available()}")
    x = torch.randn(2, 3, 224, 224).to(device)

    configs = [
        ("resnet50", "none"),
        ("resnet50", "se"),
        ("resnet50", "cbam"),
        ("efficientnet_b3", "none"),
        ("efficientnet_b3", "cbam"),
        ("hybrid", "none"),
    ]
    for backbone, attn in configs:
        model = build_model(backbone, num_classes=38, attention=attn).to(device)
        y = model(x)
        print(f"{backbone:16s}+{attn:5s}  params={count_parameters(model)/1e6:6.2f}M  "
              f"out={tuple(y.shape)}")


if __name__ == "__main__":
    main()
