"""python -u -m scripts.train_field [--resume] from project root."""
import argparse
import ctypes
import json
import math
import os
from pathlib import Path
import random
import subprocess
import time

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Sampler
from torchvision import datasets, transforms as T

from src.datasets import IMAGENET_MEAN, IMAGENET_STD, RandomBackgroundReplace, build_transforms
from src.inference import CLASS_NAMES_38
from src.metrics import compute_metrics
from src.models import build_model
from src.utils import set_seed

OUT = Path("results/field_v2")
INIT = Path("results/finetune_plantdoc/best.pth")
PV = Path("data/PlantVillage/split")
PD = Path("data/PlantDoc/mapped")
EPOCHS, BATCH, SEED = 12, 24, 42
NAMES = CLASS_NAMES_38
DEVICE = torch.device("cuda:0")


def log(message):
    line = time.strftime("%H:%M:%S ") + message
    print(line, flush=True)
    with (OUT / "progress.log").open("a", encoding="utf8") as f:
        print(line, file=f)


def save(obj, name):
    tmp = OUT / (name + ".tmp")
    if name.endswith(".json"):
        tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf8")
    else:
        torch.save(obj, tmp)
    os.replace(tmp, OUT / name)


class Pause(Exception):
    pass


class Monitor:
    def __init__(self):
        self.next_check = 0

    def __call__(self):
        if (OUT / "PAUSE").exists():
            raise Pause("pause requested")
        if time.monotonic() < self.next_check:
            return
        self.next_check = time.monotonic() + 25
        if os.name == "nt":
            status = (ctypes.c_ubyte * 12)()
            if ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)) and status[0] == 0:
                raise Pause("AC disconnected")
        reading = subprocess.check_output(
            ["nvidia-smi", "-i", "0", "--query-gpu=temperature.gpu,memory.used,utilization.gpu",
             "--format=csv,noheader,nounits"], text=True, timeout=8).strip()
        temp, mem, util = map(int, reading.split(","))
        log(f"GPU {temp}C {mem}MiB {util}%")
        if temp >= 82:
            raise Pause("GPU temperature reached 82C")


def images(path, transform):
    ds = datasets.ImageFolder(path, transform=transform)
    # PlantDoc has fewer classes. Local folder indices are NOT 38-way indices.
    ids = [NAMES.index(name) for name in ds.classes]
    ds.samples = [(p, ids[i]) for p, i in ds.samples]
    ds.imgs = ds.samples
    ds.targets = [i for _, i in ds.samples]
    return ds


class Pairs(Sampler):
    def __init__(self, field, lab):
        self.n, self.m = len(field), len(lab)
        self.epoch = 0

    def __len__(self):
        return self.n * 2

    def __iter__(self):
        rng = random.Random(SEED + self.epoch)
        for a, b in zip(rng.sample(range(self.n), self.n), rng.sample(range(self.m), self.n)):
            yield a
            yield self.n + b


def train_loader():
    common = [T.RandomHorizontalFlip(), T.RandomRotation(15),
              T.ColorJitter(0.25, 0.25, 0.2, 0.03), T.ToTensor(),
              T.Normalize(IMAGENET_MEAN, IMAGENET_STD), T.RandomErasing(p=0.1)]
    field = images(PD / "train", T.Compose([
        T.Resize((256, 256)), T.RandomResizedCrop(224, scale=(0.70, 1.0)), *common]))
    lab = images(PV / "train", T.Compose([
        RandomBackgroundReplace(p=0.3), T.RandomResizedCrop(224, scale=(0.8, 1.0)), *common]))
    log(f"field={len(field)} lab pool={len(lab)} sampled lab={len(field)} per epoch")
    return DataLoader(ConcatDataset([field, lab]), sampler=Pairs(field, lab),
                      batch_size=BATCH, num_workers=2, persistent_workers=True, pin_memory=True)


def eval_loader(path, mode):
    if mode == "center":
        transform = build_transforms(train=False)
    elif mode == "full":
        transform = T.Compose([T.Resize((224, 224)), T.ToTensor(),
                               T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    else:
        raise ValueError(mode)
    return DataLoader(images(path, transform), batch_size=BATCH, shuffle=False)


@torch.inference_mode()
def score(model, loader, monitor, errors=None):
    model.eval()
    truth, pred = [], []
    for x, y in loader:
        monitor()
        logits = model(x.to(DEVICE))
        if not torch.isfinite(logits).all():
            raise Pause("non-finite prediction")
        truth.extend(y.tolist())
        pred.extend(logits.argmax(1).tolist())
    m = compute_metrics(np.array(truth), np.array(pred), labels=sorted(set(truth)))
    crops = [n.split("___")[0] for n in NAMES]
    m.update(n=len(truth), classes=len(set(truth)),
             crop_accuracy=sum(crops[y] == crops[p] for y,p in zip(truth,pred)) / len(truth))
    if errors is not None:
        errors.extend(dict(file=loader.dataset.samples[i][0], true=NAMES[y], predicted=NAMES[p])
                      for i,(y,p) in enumerate(zip(truth,pred)) if y != p)
    return m


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def run(resume):
    monitor = Monitor()
    monitor()
    set_seed(SEED)
    model = build_model("resnet50", len(NAMES), attention="se", pretrained=False)
    state = load(OUT / "last.pth" if resume else INIT)
    model.load_state_dict(state["model"])
    model.to(DEVICE)
    # Adapt later layers more strongly than early pretrained filters.
    groups = [[], [], []]
    for name, param in model.named_parameters():
        group = 2 if name.startswith("fc.") else int(name.startswith(("attns.", "stages.2.", "stages.3.")))
        groups[group].append(param)
    optim = torch.optim.AdamW([dict(params=g, lr=lr) for g,lr in
                               zip(groups, (0.00001, 0.00005, 0.00015))], weight_decay=0.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, EPOCHS)
    scaler = torch.amp.GradScaler("cuda")
    val = {mode: eval_loader(PD / "val", mode) for mode in ("center", "full")}
    if resume:
        optim.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        start, best, history = state["epoch"], state["best"], state["history"]
    else:
        start, best, history = 0, None, []
        baseline = score(model, val["center"], monitor)
        log(f"old field val {baseline}")
        save(baseline, "baseline_val.json")
    del state
    train = train_loader() if start < EPOCHS else None
    for epoch in range(start + 1, EPOCHS + 1):
        t0 = time.monotonic()
        train.sampler.epoch = epoch
        model.train()
        total = 0.0
        for step, (x, y) in enumerate(train, 1):
            monitor()
            optim.zero_grad(set_to_none=True)
            with torch.autocast("cuda"):
                logits = model(x.to(DEVICE, non_blocking=True))
                loss = torch.nn.functional.cross_entropy(logits, y.to(DEVICE), label_smoothing=0.05)
            value = loss.item()
            if not math.isfinite(value):
                raise Pause("non-finite training loss")
            scaler.scale(loss).backward()
            scaler.unscale_(optim)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optim)
            scaler.update()
            total += value * len(y)
            if step % 60 == 0:
                log(f"epoch {epoch}/{EPOCHS} step {step}/{len(train)}")
        scheduler.step()
        metrics = {mode: score(model, loader, monitor) for mode,loader in val.items()}
        history.append(dict(epoch=epoch, val=metrics, loss=total / len(train.sampler)))
        for mode, m in metrics.items():
            if best is None or (m["macro_f1"], m["accuracy"]) > (best["macro_f1"], best["accuracy"]):
                best = dict(epoch=epoch, mode=mode, **m)
                save(dict(model=model.state_dict(), **best), "best.pth")
        save(dict(epoch=epoch, model=model.state_dict(), optimizer=optim.state_dict(),
                  scheduler=scheduler.state_dict(), scaler=scaler.state_dict(),
                  history=history, best=best), "last.pth")
        save(dict(best=best, history=history), "validation.json")
        log(f"epoch {epoch}/{EPOCHS} saved {time.monotonic()-t0:.0f}s "
            f"val F1 center={metrics['center']['macro_f1']:.4f} full={metrics['full']['macro_f1']:.4f} best={best}")
    del train, optim
    log("training finished, weights and preprocessing locked")
    results = {}
    for tag, path, mode in [("old", INIT, "center"), ("candidate", OUT / "best.pth", best["mode"])]:
        model.load_state_dict(load(path)["model"])
        errors = []
        results[tag] = dict(mode=mode, field=score(model, eval_loader(PD/"test",mode), monitor, errors))
        save(errors, tag + "_errors.json")
        log(f"{tag} {results[tag]}")
        results[tag]["lab"] = score(model, eval_loader(PV/"test",mode), monitor)
        save(results, "comparison.json")
    log(f"done {results}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if not args.resume and (OUT/"last.pth").exists():
        parser.error("Use --resume to continue existing field_v2.")
    log(f"pid={os.getpid()} resume={args.resume}")
    try:
        run(args.resume)
    except (Pause, KeyboardInterrupt) as exc:
        log(f"paused: {exc}")
        raise SystemExit(2)
