"""Evaluate the default web path without uploading images or starting a server."""
from collections import Counter
from importlib.util import find_spec
import json
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"

from PIL import Image
import torch

from scripts.build_leaf_guard import FIELD, sample
from src import app
from src.photo_guard import REFERENCE, reference


def examples():
    # Local package fixtures, not a representative open-set benchmark.
    for package, folder, names in [
        ("sklearn", "datasets/images", ["china.jpg", "flower.jpg"]),
        ("gradio", "media_assets/images", ["cheetah.jpg", "cheetah1.jpg", "lion.jpg",
                                          "groot.jpeg", "tower.jpg", "hf-logo_transpng.png"]),
        ("matplotlib", "mpl-data/sample_data", ["grace_hopper.jpg", "logo2.png"]),
    ]:
        module = find_spec(package)
        if module is not None:
            for name in names:
                path = Path(module.origin).parent / folder / name
                if path.is_file():
                    yield path


def main():
    torch.set_num_threads(3)
    name = next(iter(app.MODELS))
    stats = Counter()
    fixtures = {}
    for path in examples():
        with Image.open(path) as image:
            labels, message = app.diagnose(image.convert("RGB"), name)
        fixtures[path.name] = bool(labels)
        print(path.name, "accepted" if labels else "blocked", message, flush=True)
    for path in sample(FIELD / "test"):
        with Image.open(path) as image:
            labels, message = app.diagnose(image.convert("RGB"), name)
        if "文件暂不可用" in message:
            raise RuntimeError(message)
        stats["total"] += 1
        if not labels:
            stats["blocked"] += 1
            continue
        group = "warning" if "置信度低" in message else "normal"
        stats[group] += 1
        if next(iter(labels)) == app.CHINESE_LABELS[path.parent.name]:
            stats[group + "_correct"] += 1
    result = dict(model=name, threshold=reference()["threshold"], field=stats,
                  fixture_accepted=fixtures)
    print(result)
    REFERENCE.with_name("evaluation.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
