"""Reproduce the historical filename-prefix split. Physical leaves may overlap across sets.
Run from the project root:
    python -m data.make_split
"""
import argparse
import os
import random
import shutil
from collections import defaultdict

from tqdm import tqdm


def extract_leaf_id(stem: str) -> str:
    """Historical group key is everything before the first '___'."""
    return stem.split("___")[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", default="data/PlantVillage-Dataset/raw/color")
    parser.add_argument("--dst", default="data/PlantVillage/split")
    parser.add_argument("--val", type=float, default=0.15)
    parser.add_argument("--test", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    classes = sorted(d for d in os.listdir(args.src)
                     if os.path.isdir(os.path.join(args.src, d)))
    groups = defaultdict(list)
    for cls in classes:
        cdir = os.path.join(args.src, cls)
        for fn in os.listdir(cdir):
            if fn.lower().endswith((".jpg", ".jpeg", ".png")):
                lid = extract_leaf_id(os.path.splitext(fn)[0])
                groups[(cls, lid)].append(fn)

    n_leaves = len(groups)
    n_imgs = sum(len(v) for v in groups.values())
    print(f"classes={len(classes)}  leaf_groups={n_leaves}  images={n_imgs}  "
          f"imgs_per_leaf={n_imgs / n_leaves:.2f}")

    rng = random.Random(args.seed)
    items = list(groups.items())
    rng.shuffle(items)
    n_test = int(len(items) * args.test)
    n_val = int(len(items) * args.val)
    splits = {
        "test": items[:n_test],
        "val": items[n_test:n_test + n_val],
        "train": items[n_test + n_val:],
    }

    for split, its in splits.items():
        count = 0
        for (cls, _), fns in tqdm(its, desc=split):
            dst_dir = os.path.join(args.dst, split, cls)
            os.makedirs(dst_dir, exist_ok=True)
            for fn in fns:
                shutil.copy2(os.path.join(args.src, cls, fn),
                             os.path.join(dst_dir, fn))
                count += 1
        print(f"{split}: {count} images")


if __name__ == "__main__":
    main()
