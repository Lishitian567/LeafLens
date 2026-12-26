"""Build a CPU-only leaf reference from train images and calibrate on validation."""
import random
from pathlib import Path

from PIL import Image
import torch

from src.photo_guard import ROOT, REFERENCE, PREPROCESS, embed, similarity

FIELD = ROOT / "data/PlantDoc/mapped"
LAB = ROOT / "data/PlantVillage/split"


def sample(root: Path, count=None):
    rng = random.Random(42)
    paths = []
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        images = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        paths.extend(images if count is None else rng.sample(images, min(count, len(images))))
    return paths


def features(paths):
    output = []
    for start in range(0, len(paths), 8):
        batch = []
        for path in paths[start:start+8]:
            with Image.open(path) as image:
                batch.append(PREPROCESS(image.convert("RGB")))
        output.append(embed(torch.stack(batch)))
    return torch.cat(output)


def main():
    torch.set_num_threads(3)
    train = sample(FIELD / "train", 12) + sample(LAB / "train", 6)
    print("Training references:", len(train), flush=True)
    bank = features(train)
    print("Calibrating on validation only", flush=True)
    # Allow about 5% of each validation domain to fall below the threshold.
    thresholds = {}
    for key, val in [("field", sample(FIELD / "val")), ("lab", sample(LAB / "val", 4))]:
        scores = similarity(features(val), bank)
        thresholds[key] = scores.quantile(0.05).item()
        print(key, len(val), thresholds[key], flush=True)
    target = REFERENCE.with_suffix(".tmp")
    REFERENCE.parent.mkdir(exist_ok=True, parents=True)
    torch.save(dict(bank=bank, threshold=min(thresholds.values()), calibration=thresholds), target)
    target.replace(REFERENCE)


if __name__ == "__main__":
    main()
