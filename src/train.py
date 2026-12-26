"""Training script.

Run from the project root:
    python -m src.train --config configs/baseline_resnet50.yaml
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

from src.datasets import build_loaders
from src.metrics import compute_metrics
from src.models import build_model
from src.utils import count_parameters, get_device, set_seed

DEFAULTS = {
    "backbone": "resnet50",
    "attention": "none",          # none | se | cbam
    "reduction": 16,
    "num_classes": 38,
    "batch_size": 32,
    "epochs": 20,
    "lr": 1e-4,
    "backbone_lr_ratio": 0.1,     # backbone lr = lr * ratio (differential lr)
    "weight_decay": 1e-4,
    "size": 224,
    "num_workers": 4,
    "seed": 42,
    "class_weight": False,
    "amp": True,
    "grad_clip": 0.0,          # max grad-norm for clipping; 0 disables
    "strong": False,           # heavier augmentation (real-world robustness)
    "bg_replace": False,       # background replacement for lab images
    "data_dir": "data/PlantVillage/split",
    "output_dir": "results/exp",
}


def load_config(path):
    cfg = dict(DEFAULTS)
    if path:
        with open(path, encoding="utf-8") as f:
            cfg.update(yaml.safe_load(f))
    # PyYAML parses `1e-4` (no decimal point) as a string; coerce numeric fields.
    for key in ("lr", "weight_decay", "backbone_lr_ratio"):
        if isinstance(cfg.get(key), str):
            cfg[key] = float(cfg[key])
    return cfg


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, use_amp,
                    grad_clip=0.0):
    model.train()
    total_loss, total = 0.0, 0
    for images, labels in tqdm(loader, desc="train", leave=False):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        if use_amp:
            with autocast():
                logits = model(images)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
        total_loss += loss.item() * images.size(0)
        total += images.size(0)
    return total_loss / total


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    preds_list, labels_list = [], []
    for images, labels in tqdm(loader, desc="eval", leave=False):
        images = images.to(device)
        logits = model(images)
        preds_list.append(logits.argmax(dim=1).cpu().numpy())
        labels_list.append(labels.numpy())
    return compute_metrics(np.concatenate(preds_list), np.concatenate(labels_list))


def _head_module(model):
    for attr in ("fc", "classifier", "head"):
        if hasattr(model, attr):
            return getattr(model, attr)
    raise AttributeError("no classification head found on model")


def configure_optimizer(model, cfg):
    head = _head_module(model)
    head_param_ids = {id(p) for p in head.parameters()}
    head_params = [p for p in model.parameters()
                   if p.requires_grad and id(p) in head_param_ids]
    backbone_params = [p for p in model.parameters()
                       if p.requires_grad and id(p) not in head_param_ids]
    groups = [
        {"params": backbone_params, "lr": cfg["lr"] * cfg["backbone_lr_ratio"]},
        {"params": head_params, "lr": cfg["lr"]},
    ]
    return torch.optim.AdamW(groups, weight_decay=cfg["weight_decay"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--init-from", type=str, default=None,
                        help="initialize weights from a checkpoint (fine-tune); "
                             "optimizer/epoch start fresh")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.data_dir:
        cfg["data_dir"] = args.data_dir
    if args.output_dir:
        cfg["output_dir"] = args.output_dir
    if args.epochs:
        cfg["epochs"] = args.epochs

    set_seed(cfg["seed"])
    device = get_device()
    print(f"[train] device={device}, cfg={json.dumps(cfg, ensure_ascii=False)}")

    train_loader, val_loader, _, class_names = build_loaders(
        cfg["data_dir"], batch_size=cfg["batch_size"],
        size=cfg["size"], num_workers=cfg["num_workers"],
        strong=cfg.get("strong", False), bg_replace=cfg.get("bg_replace", False))
    cfg["num_classes"] = len(class_names)

    model = build_model(cfg["backbone"], cfg["num_classes"],
                        attention=cfg["attention"], reduction=cfg["reduction"])
    model = model.to(device)
    print(f"[train] model={cfg['backbone']}+{cfg['attention']}, "
          f"trainable params={count_parameters(model)/1e6:.2f}M")

    optimizer = configure_optimizer(model, cfg)

    if cfg["class_weight"]:
        from collections import Counter
        labels = [s for _, s in train_loader.dataset.samples]
        counts = Counter(labels)
        total = sum(counts.values())
        weights = [total / (len(counts) * counts[i]) for i in range(len(class_names))]
        criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, device=device))
    else:
        criterion = nn.CrossEntropyLoss()

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg["epochs"])
    use_amp = cfg["amp"] and device.type == "cuda"
    scaler = GradScaler(enabled=use_amp)

    os.makedirs(cfg["output_dir"], exist_ok=True)
    start_epoch, best_f1 = 0, 0.0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt["epoch"] + 1
        best_f1 = ckpt.get("best_f1", 0.0)
        print(f"[train] resumed from epoch {start_epoch}")
    elif args.init_from:
        ckpt = torch.load(args.init_from, map_location=device)
        model.load_state_dict(ckpt["model"])
        print(f"[train] initialized weights from {args.init_from} (fresh optimizer)")

    for epoch in range(start_epoch, cfg["epochs"]):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer,
                                     scaler, device, use_amp,
                                     grad_clip=cfg.get("grad_clip", 0.0))
        val_metrics = evaluate(model, val_loader, device)
        scheduler.step()

        print(f"epoch {epoch+1}/{cfg['epochs']} | train_loss {train_loss:.4f} | "
              f"val_acc {val_metrics['accuracy']:.4f} | "
              f"val_macro_f1 {val_metrics['macro_f1']:.4f}")

        ckpt = {"epoch": epoch, "model": model.state_dict(),
                "optimizer": optimizer.state_dict(), "best_f1": best_f1}
        torch.save(ckpt, os.path.join(cfg["output_dir"], "last.pth"))
        if val_metrics["macro_f1"] > best_f1:
            best_f1 = val_metrics["macro_f1"]
            torch.save(ckpt, os.path.join(cfg["output_dir"], "best.pth"))
            print(f"  -> new best macro-F1 {best_f1:.4f}")

    with open(os.path.join(cfg["output_dir"], "best_f1.json"), "w") as f:
        json.dump({"best_macro_f1": best_f1, "num_classes": len(class_names)},
                  f, indent=2)
    print(f"[train] done. best val macro-F1 = {best_f1:.4f}")


if __name__ == "__main__":
    main()
