"""Reproduce the historical filename-prefix split. Physical leaves may overlap across sets.
Run from the project root:
    python -m data.make_tomato_subset
"""
import argparse
import os
import shutil

PREFIX = "Tomato___"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", default="data/PlantVillage/split")
    parser.add_argument("--dst", default="data/PlantVillage/tomato_split")
    args = parser.parse_args()

    total = 0
    for split in ("train", "val", "test"):
        src_split = os.path.join(args.src, split)
        for cls in sorted(os.listdir(src_split)):
            if cls.startswith(PREFIX):
                shutil.copytree(os.path.join(src_split, cls),
                                os.path.join(args.dst, split, cls),
                                dirs_exist_ok=True)
                n = len(os.listdir(os.path.join(src_split, cls)))
                total += n
                print(f"{split}/{cls}: {n} images")
    print(f"total tomato images: {total}")


if __name__ == "__main__":
    main()
