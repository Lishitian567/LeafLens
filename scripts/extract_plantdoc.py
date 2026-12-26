"""Extract the PlantDoc GitHub zip, sanitising filenames for Windows.

Two problems with the raw repo prevent a plain `git clone` / `unzip`:
  1. Image names contain `?` (e.g. `IMG_1629.JPG?1507122477.jpg`), which is
     illegal in a Windows filename.
  2. Many image names are very long stock-photo descriptions, exceeding
     Windows' 260-character path limit.

We therefore rename every image to a short, deterministic name inside its
class folder (`img_000001.jpg`, ...). ImageFolder only reads the class folder
name, so the original filename is irrelevant for training/evaluation.

Usage:
    python scripts/extract_plantdoc.py  [path/to/PlantDoc.zip]
"""
import os
import shutil
import sys
import zipfile

ROOT = os.path.join(os.path.dirname(__file__), "..")
ZIP_PATH = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "data", "PlantDoc.zip")
OUT_DIR = os.path.join(ROOT, "data", "PlantDoc")

# lower-case extension -> canonical short extension
EXT = {
    ".jpg": ".jpg", ".jpeg": ".jpg", ".png": ".png",
}


def sanitize(name: str):
    """Return (rel_class_dir, ext) for a zip entry, or None to skip."""
    parts = name.split("/")
    if parts and parts[0].startswith("PlantDoc-Dataset"):
        parts = parts[1:]
    if not parts or parts[0] not in ("train", "test"):
        return None
    ext = EXT.get(os.path.splitext(parts[-1])[1].lower())
    if ext is None:
        return None
    return parts[0], ext


def main():
    if os.path.exists(OUT_DIR):
        raise FileExistsError(f"Move existing directory before preparing data: {OUT_DIR}")
    os.makedirs(OUT_DIR, exist_ok=True)

    counters = {}            # (split, class_dir) -> next index
    n = 0
    with zipfile.ZipFile(ZIP_PATH) as z:
        for info in z.infolist():
            if info.is_dir():
                continue
            rel = sanitize(info.filename)
            if rel is None:
                continue
            split, ext = rel
            # the class folder is the second path component (after train/test)
            parts = info.filename.split("/")
            if parts and parts[0].startswith("PlantDoc-Dataset"):
                parts = parts[1:]
            cls = parts[1] if len(parts) > 2 else "unknown"
            key = (split, cls)
            idx = counters.get(key, 1)
            counters[key] = idx + 1

            dst_dir = os.path.join(OUT_DIR, split, cls)
            os.makedirs(dst_dir, exist_ok=True)
            dst = os.path.join(dst_dir, f"img_{idx:06d}{ext}")
            with z.open(info) as src, open(dst, "wb") as out:
                shutil.copyfileobj(src, out)
            n += 1
    print(f"[extract] 解压并清理了 {n} 张图片 -> {OUT_DIR}")


if __name__ == "__main__":
    main()
