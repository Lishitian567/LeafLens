"""Prepare PlantDoc for fine-tuning and cross-dataset evaluation.

1. Maps PlantDoc's class folder names to the PlantVillage class names (28
   overlapping classes) and writes a clean ImageFolder layout to
   data/PlantDoc/mapped/{train,val,test}.
2. Builds a combined training dir data/combined/{train,val,test} that merges
   PlantVillage (38 classes) with the mapped PlantDoc images, so the existing
   38-class model can be fine-tuned on real field images.
3. Writes data/PlantDoc/class_mapping.json for the cross-dataset eval script.

Uses hardlinks (falling back to copies) so no extra disk space is consumed.
"""
import json
import os
import random
import shutil

ROOT = os.path.join(os.path.dirname(__file__), "..")
PV_SPLIT = os.path.join(ROOT, "data", "PlantVillage", "split")
PD_SRC = os.path.join(ROOT, "data", "PlantDoc")          # cloned repo (train/test)
PD_MAPPED = os.path.join(ROOT, "data", "PlantDoc", "mapped")
COMBINED = os.path.join(ROOT, "data", "combined")

# PlantDoc class folder name -> PlantVillage class name (28 overlapping classes).
PLANTDOC_TO_PV = {
    "Apple Scab Leaf": "Apple___Apple_scab",
    "Apple leaf": "Apple___healthy",
    "Apple rust leaf": "Apple___Cedar_apple_rust",
    "Bell_pepper leaf spot": "Pepper,_bell___Bacterial_spot",
    "Bell_pepper leaf": "Pepper,_bell___healthy",
    "Blueberry leaf": "Blueberry___healthy",
    "Cherry leaf": "Cherry_(including_sour)___healthy",
    "Corn Gray leaf spot": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn leaf blight": "Corn_(maize)___Northern_Leaf_Blight",
    "Corn rust leaf": "Corn_(maize)___Common_rust_",
    "Peach leaf": "Peach___healthy",
    "Potato leaf early blight": "Potato___Early_blight",
    "Potato leaf late blight": "Potato___Late_blight",
    "Raspberry leaf": "Raspberry___healthy",
    "Soyabean leaf": "Soybean___healthy",
    "Squash Powdery mildew leaf": "Squash___Powdery_mildew",
    "Strawberry leaf": "Strawberry___healthy",
    "Tomato Early blight leaf": "Tomato___Early_blight",
    "Tomato Septoria leaf spot": "Tomato___Septoria_leaf_spot",
    "Tomato leaf bacterial spot": "Tomato___Bacterial_spot",
    "Tomato leaf late blight": "Tomato___Late_blight",
    "Tomato leaf mosaic virus": "Tomato___Tomato_mosaic_virus",
    "Tomato leaf yellow virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato leaf": "Tomato___healthy",
    "Tomato mold leaf": "Tomato___Leaf_Mold",
    "Tomato two spotted spider mites leaf": "Tomato___Spider_mites Two-spotted_spider_mite",
    "grape leaf black rot": "Grape___Black_rot",
    "grape leaf": "Grape___healthy",
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}


def link_file(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst):
        return
    try:
        os.link(src, dst)               # hardlink: no extra disk on same volume
    except OSError:
        shutil.copy2(src, dst)


def list_images(d):
    if not os.path.isdir(d):
        return []
    return sorted(f for f in os.listdir(d)
                  if os.path.splitext(f)[1] in IMAGE_EXTS)


def build_mapped():
    """PlantDoc train/test -> data/PlantDoc/mapped/{train,val,test} (28 classes)."""
    if os.path.exists(PD_MAPPED):
        raise FileExistsError(f"Move existing directory before preparing data: {PD_MAPPED}")
    counts = {}
    # 1) copy train + test images under mapped PV names
    for split in ("train", "test"):
        src_split = os.path.join(PD_SRC, split)
        if not os.path.isdir(src_split):
            continue
        for pd_class in sorted(os.listdir(src_split)):
            pv_class = PLANTDOC_TO_PV.get(pd_class)
            if pv_class is None:
                print(f"[skip] 未映射的类别: {pd_class}")
                continue
            imgs = list_images(os.path.join(src_split, pd_class))
            for f in imgs:
                link_file(os.path.join(src_split, pd_class, f),
                          os.path.join(PD_MAPPED, split, pv_class, f))
            counts.setdefault(pv_class, {}).setdefault(split, len(imgs))
    # 2) carve a val split out of the mapped train (10% per class, min 1)
    random.seed(42)
    train_root = os.path.join(PD_MAPPED, "train")
    val_root = os.path.join(PD_MAPPED, "val")
    for pv_class in sorted(os.listdir(train_root)):
        imgs = list_images(os.path.join(train_root, pv_class))
        n_val = max(1, int(round(len(imgs) * 0.1)))
        random.shuffle(imgs)
        val_imgs = imgs[:n_val]
        for f in val_imgs:
            link_file(os.path.join(train_root, pv_class, f),
                      os.path.join(val_root, pv_class, f))
            os.remove(os.path.join(train_root, pv_class, f))
        counts.setdefault(pv_class, {})["val"] = len(val_imgs)

    with open(os.path.join(PD_MAPPED, "class_mapping.json"), "w",
              encoding="utf-8") as f:
        json.dump({"plantdoc_to_pv": PLANTDOC_TO_PV,
                   "pv_classes": sorted(counts.keys()),
                   "counts": counts}, f, ensure_ascii=False, indent=2)
    print(f"[mapped] 共 {len(counts)} 个映射类别 -> {PD_MAPPED}")


def build_combined():
    """Merge PlantVillage (38) + mapped PlantDoc (28) into data/combined."""
    if os.path.exists(COMBINED):
        raise FileExistsError(f"Move existing directory before preparing data: {COMBINED}")
    # PlantVillage: train/val/test all 38 classes
    for split in ("train", "val", "test"):
        src = os.path.join(PV_SPLIT, split)
        for pv_class in os.listdir(src):
            for f in list_images(os.path.join(src, pv_class)):
                link_file(os.path.join(src, pv_class, f),
                          os.path.join(COMBINED, split, pv_class, f))
    # PlantDoc mapped: add train + val (real field images) into the same dirs
    for split in ("train", "val"):
        src = os.path.join(PD_MAPPED, split)
        for pv_class in os.listdir(src):
            for f in list_images(os.path.join(src, pv_class)):
                link_file(os.path.join(src, pv_class, f),
                          os.path.join(COMBINED, split, pv_class, f))
    print(f"[combined] PlantVillage + PlantDoc -> {COMBINED}")


if __name__ == "__main__":
    build_mapped()
    build_combined()
    print("[done] PlantDoc 数据准备完成")
