"""Single-leaf disease predictor — "give a leaf photo, get a diagnosis".

Run from the project root:
    python -m src.predict path/to/leaf.jpg
    python -m src.predict path/to/leaf.jpg --topk 5
    python -m src.predict path/to/leaf.jpg --config configs/hybrid.yaml \
        --checkpoint results/hybrid/best.pth

Defaults to the best Macro-F1 model (ResNet50 + SE, 38 PlantVillage classes).
Uses the same eval preprocessing as training (Resize 255 -> CenterCrop 224 ->
ImageNet normalize). Class names are hard-coded, so the dataset folder is NOT
needed — only the code and the checkpoint file.
"""
import argparse
import sys

import yaml
from PIL import Image

from src.inference import (CLASS_NAMES_10, CLASS_NAMES_38, build_classifier,
                           predict_topk, predict_topk_tta)

# Make Chinese output render correctly regardless of the Windows console codepage.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

DEFAULTS = {
    "backbone": "resnet50",
    "attention": "none",
    "reduction": 16,
    "num_classes": 38,
    "size": 224,
}


def main():
    parser = argparse.ArgumentParser(description="Predict a leaf's disease.")
    parser.add_argument("image", type=str, help="path to a leaf photo")
    parser.add_argument("--config", type=str, default="configs/resnet50_se.yaml")
    parser.add_argument("--checkpoint", type=str,
                        default="results/resnet50_se/best.pth")
    parser.add_argument("--topk", type=int, default=3)
    parser.add_argument("--tta", action="store_true",
                        help="average softmax over 4 flips (more robust for "
                             "real-world photos)")
    args = parser.parse_args()

    cfg = dict(DEFAULTS)
    with open(args.config, encoding="utf-8") as f:
        cfg.update(yaml.safe_load(f))

    class_names = CLASS_NAMES_10 if cfg["num_classes"] == 10 else CLASS_NAMES_38
    model, device = build_classifier(
        cfg["backbone"], len(class_names), attention=cfg["attention"],
        reduction=cfg["reduction"], checkpoint=args.checkpoint)

    image = Image.open(args.image).convert("RGB")
    predict_fn = predict_topk_tta if args.tta else predict_topk
    top = predict_fn(model, image, class_names, size=cfg["size"],
                     device=device, topk=args.topk)

    print(f"图片: {args.image}")
    print(f"模型: {cfg['backbone']} + {cfg['attention']}  （共 {len(class_names)} 个类别）")
    print("\n最可能的诊断：")
    for i, (raw, zh, p) in enumerate(top, 1):
        print(f"  {i}. {zh}  [{raw}]  {p * 100:.1f}%")

    if top and top[0][2] < 0.6:
        print("\n⚠ 提醒：模型对这张图不太确定，建议换一张正对叶片、光照均匀的清晰照片再试。")


if __name__ == "__main__":
    main()
