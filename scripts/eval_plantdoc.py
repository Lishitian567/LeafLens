"""Cross-dataset evaluation: 38-class model on PlantDoc real-field test images.

PlantDoc only covers 28 of the 38 PlantVillage classes; we map those 28 folder
names to PlantVillage names (see prepare_plantdoc.py) and score only those 28
classes. This lets us compare the "before" (PlantVillage-only) and "after"
(PlantDoc-fine-tuned) models on genuinely realistic images.

Usage:
    python -m scripts.eval_plantdoc --checkpoint results/resnet50_se/best.pth
    python -m scripts.eval_plantdoc --checkpoint results/finetune_plantdoc/best.pth --tta
"""
import argparse
import os

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from src.datasets import build_transforms
from src.inference import CLASS_NAMES_38, CHINESE_LABELS
from src.metrics import compute_metrics
from src.models import build_model
from src.utils import get_device, set_seed

ROOT = os.path.join(os.path.dirname(__file__), "..")
PD_TEST = os.path.join(ROOT, "data", "PlantDoc", "mapped", "test")


def collect_samples(test_root):
    """Return [(path, class_name, class_index)] for every image in test_root."""
    name_to_idx = {n: i for i, n in enumerate(CLASS_NAMES_38)}
    samples = []
    for cls in sorted(os.listdir(test_root)):
        d = os.path.join(test_root, cls)
        if not os.path.isdir(d) or cls not in name_to_idx:
            continue
        for f in sorted(os.listdir(d)):
            if os.path.splitext(f)[1].lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            samples.append((os.path.join(d, f), cls, name_to_idx[cls]))
    return samples


def predict_probs(model, img, transform, device, tta: bool):
    """Return a 38-dim softmax vector for one PIL image (optionally TTA)."""
    img = img.convert("RGB")
    views = [img]
    if tta:
        views += [img.transpose(Image.FLIP_LEFT_RIGHT),
                  img.transpose(Image.FLIP_TOP_BOTTOM),
                  img.transpose(Image.FLIP_LEFT_RIGHT).transpose(Image.FLIP_TOP_BOTTOM)]
    probs = None
    with torch.no_grad():
        for v in views:
            x = transform(v).unsqueeze(0).to(device)
            p = torch.softmax(model(x), dim=1)
            probs = p if probs is None else probs + p
    return (probs / len(views))[0].cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--backbone", default="resnet50")
    ap.add_argument("--attention", default="se")
    ap.add_argument("--reduction", type=int, default=16)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--tta", action="store_true",
                    help="average softmax over 4 flips")
    args = ap.parse_args()

    set_seed(42)
    device = get_device()
    model = build_model(args.backbone, len(CLASS_NAMES_38),
                        attention=args.attention, reduction=args.reduction,
                        pretrained=False)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    model = model.to(device).eval()

    samples = collect_samples(PD_TEST)
    transform = build_transforms(train=False, size=args.size)

    y_true, y_pred = [], []
    for path, cls, idx in tqdm(samples, desc="evaluating", leave=False):
        probs = predict_probs(model, Image.open(path), transform, device, args.tta)
        y_true.append(idx)
        y_pred.append(int(probs.argmax()))

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    present = sorted(np.unique(y_true))               # the 28 classes that exist
    metrics = compute_metrics(y_true, y_pred, labels=present)

    print(f"\n[plantdoc] checkpoint = {args.checkpoint}")
    print(f"[plantdoc] images = {len(samples)}  classes = {len(present)}  "
          f"tta = {args.tta}")
    print(f"[plantdoc] accuracy = {metrics['accuracy']:.4f}")
    print(f"[plantdoc] macro-F1  = {metrics['macro_f1']:.4f}  "
          f"(over the {len(present)} PlantDoc classes)")

    # per-class accuracy so we can see where the model fails on real data
    print("\n  per-class accuracy (worst -> best):")
    rows = []
    for i in present:
        m = y_true == i
        acc = float((y_pred[m] == i).mean())
        rows.append((acc, CLASS_NAMES_38[i], CHINESE_LABELS.get(CLASS_NAMES_38[i], ""), int(m.sum())))
    for acc, name, zh, n in sorted(rows):
        print(f"    {acc:.3f}  {name:<52} {zh:<20} n={n}")


if __name__ == "__main__":
    main()
