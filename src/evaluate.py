"""Evaluate a trained model on the test split.

Run from the project root:
    python -m src.evaluate --config configs/baseline_resnet50.yaml \
        --checkpoint results/exp/best.pth
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import yaml
from sklearn.metrics import classification_report, confusion_matrix
from tqdm import tqdm

from src.datasets import build_loaders
from src.metrics import compute_metrics, top_confusions
from src.models import build_model
from src.utils import get_device, set_seed

DEFAULTS = {
    "backbone": "resnet50",
    "attention": "none",
    "reduction": 16,
    "num_classes": 38,
    "batch_size": 32,
    "size": 224,
    "num_workers": 4,
    "seed": 42,
    "data_dir": "data/PlantVillage/split",
    "output_dir": "results/exp",
}


def plot_confusion_matrix(cm, class_names, out_path):
    fig, ax = plt.subplots(figsize=(max(8, len(class_names) * 0.45),
                                    max(6, len(class_names) * 0.4)))
    sns.heatmap(cm, annot=False, cmap="Blues", xticklabels=class_names,
                yticklabels=class_names, ax=ax, cbar_kws={"shrink": 0.8})
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    plt.xticks(rotation=90, fontsize=6)
    plt.yticks(rotation=0, fontsize=6)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()

    cfg = dict(DEFAULTS)
    if args.config:
        with open(args.config, encoding="utf-8") as f:
            cfg.update(yaml.safe_load(f))
    if args.data_dir:
        cfg["data_dir"] = args.data_dir
    if args.output_dir:
        cfg["output_dir"] = args.output_dir

    set_seed(cfg["seed"])
    device = get_device()

    _, _, test_loader, class_names = build_loaders(
        cfg["data_dir"], batch_size=cfg["batch_size"],
        size=cfg["size"], num_workers=cfg["num_workers"])

    model = build_model(cfg["backbone"], cfg["num_classes"],
                        attention=cfg["attention"], reduction=cfg["reduction"])
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model"])
    model = model.to(device)
    model.eval()

    preds_list, labels_list = [], []
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="test"):
            images = images.to(device)
            logits = model(images)
            preds_list.append(logits.argmax(dim=1).cpu().numpy())
            labels_list.append(labels.numpy())
    y_pred = np.concatenate(preds_list)
    y_true = np.concatenate(labels_list)

    metrics = compute_metrics(y_true, y_pred)
    report = classification_report(y_true, y_pred, target_names=class_names,
                                   zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    confusions = top_confusions(cm, class_names, k=10)

    os.makedirs(cfg["output_dir"], exist_ok=True)
    plot_confusion_matrix(cm, class_names,
                          os.path.join(cfg["output_dir"], "confusion_matrix.png"))

    result = {
        "metrics": metrics,
        "classification_report": report,
        "top_confusions": confusions,
    }
    with open(os.path.join(cfg["output_dir"], "test_metrics.json"), "w",
              encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Macro-F1: {metrics['macro_f1']:.4f}")
    print(f"Macro-Precision: {metrics['macro_precision']:.4f}")
    print(f"Macro-Recall: {metrics['macro_recall']:.4f}")
    print("\nClassification report:\n", report)
    print("Top confused pairs:")
    for c in confusions:
        print(f"  {c['true']} -> {c['pred']}: {c['count']}")
    print(f"\nSaved results to {cfg['output_dir']}")


if __name__ == "__main__":
    main()
