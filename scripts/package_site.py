"""Create an isolated LeafLens release without touching deploy/ or leafapp.zip."""
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_STORED
import hashlib
import os

import torch

ROOT = Path(__file__).resolve().parents[1]
VERSION = "leaflens-5.2"
RUNS = (
    "field_v2", "finetune_plantdoc", "resnet50_se", "resnet50_cbam",
    "baseline_resnet50", "efficientnet_b3", "efficientnet_b3_cbam",
    "hybrid", "tomato_resnet50_cbam",
)
SOURCE = ("__init__.py", "app.py", "site_api.py", "inference.py", "datasets.py",
          "gradcam.py", "photo_guard.py", "utils.py", "guide.json")

START = """#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export TORCH_HOME="$PWD/torch-cache"
export GRADIO_ANALYTICS_ENABLED=False
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
exec "${PYTHON:-python3}" -m src.app --no-browser --port "${PORT:-17860}" "$@"
"""


def package():
    target = ROOT / "results/releases"
    target.mkdir(parents=True, exist_ok=True)
    output = target / (VERSION + ".zip")
    with TemporaryDirectory(dir=target) as tmp:
        stage = Path(tmp)
        archive = stage / output.name
        with ZipFile(archive, "w", compression=ZIP_STORED) as z:
            def add(path, name):
                z.write(path, VERSION + "/" + name)

            for name in SOURCE:
                add(ROOT / "src" / name, "src/" + name)
            for path in (ROOT / "src/models").glob("*.py"):
                add(path, "src/models/" + path.name)
            for path in (ROOT / "src/web").rglob("*"):
                if path.is_file() and path.suffix.lower() in {".jpg", ".svg", ".html", ".css", ".js"}:
                    add(path, path.relative_to(ROOT).as_posix())
            ref = "results/leaf_guard/reference.pt"
            add(ROOT / ref, ref)
            base = "resnet50-11ad3fa6.pth"
            add(Path(torch.hub.get_dir()) / "checkpoints" / base, "torch-cache/hub/checkpoints/" + base)
            for run in RUNS:
                path = ROOT / "results" / run / "best.pth"
                state = torch.load(path, map_location="cpu", weights_only=True)["model"]
                slim = stage / (run + ".pth")
                torch.save({"model": state}, slim)
                del state
                add(slim, "weights/" + slim.name)
                print("Packed", run, flush=True)
            z.writestr(VERSION + "/start.sh", START)
            z.writestr(VERSION + "/requirements.txt",
                       "torch==2.5.1\ntorchvision==0.20.1\ngradio>=6,<7\n"
                       "fastapi\nuvicorn\npython-multipart\npillow\nnumpy\n")
        with ZipFile(archive) as z:
            bad = z.testzip()
            if bad:
                raise ValueError(f"Unreadable file: {bad}")
        os.replace(archive, output)
    with output.open("rb") as f:
        checksum = hashlib.file_digest(f, "sha256").hexdigest()
    output.with_suffix(".zip.sha256").write_bytes(f"{checksum}  {output.name}\n".encode("ascii"))
    print(output.name, output.stat().st_size, checksum)


if __name__ == "__main__":
    package()
