"""Shared single-image inference helpers (used by predict.py and app.py).

Keeps the class-name list and Chinese labels in ONE place so the CLI and the
web app never drift apart. The 38/10 class names are hard-coded in ImageFolder
order (sorted folder names), which is exactly the order the model's output
layer was trained with — so no dataset directory is needed at inference time.
"""
import torch
from PIL import Image

from src.datasets import build_transforms
from src.models import build_model
from src.utils import get_device

# PlantVillage 38-class labels, ImageFolder order (sorted folder names).
CLASS_NAMES_38 = [
    "Apple___Apple_scab",
    "Apple___Black_rot",
    "Apple___Cedar_apple_rust",
    "Apple___healthy",
    "Blueberry___healthy",
    "Cherry_(including_sour)___Powdery_mildew",
    "Cherry_(including_sour)___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight",
    "Corn_(maize)___healthy",
    "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)",
    "Peach___Bacterial_spot",
    "Peach___healthy",
    "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Raspberry___healthy",
    "Soybean___healthy",
    "Squash___Powdery_mildew",
    "Strawberry___Leaf_scorch",
    "Strawberry___healthy",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
]

# Tomato fine-grained subset (10 classes), same ImageFolder order.
CLASS_NAMES_10 = [
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
]

# Friendly Chinese labels (falls back to the raw folder name if a key is missing).
CHINESE_LABELS = {
    "Apple___Apple_scab": "苹果疮痂病",
    "Apple___Black_rot": "苹果黑腐病",
    "Apple___Cedar_apple_rust": "苹果雪松锈病",
    "Apple___healthy": "苹果（健康）",
    "Blueberry___healthy": "蓝莓（健康）",
    "Cherry_(including_sour)___Powdery_mildew": "樱桃白粉病",
    "Cherry_(including_sour)___healthy": "樱桃（健康）",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": "玉米灰斑病",
    "Corn_(maize)___Common_rust_": "玉米普通锈病",
    "Corn_(maize)___Northern_Leaf_Blight": "玉米大斑病",
    "Corn_(maize)___healthy": "玉米（健康）",
    "Grape___Black_rot": "葡萄黑腐病",
    "Grape___Esca_(Black_Measles)": "葡萄埃斯卡病（黑麻疹）",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": "葡萄叶枯病",
    "Grape___healthy": "葡萄（健康）",
    "Orange___Haunglongbing_(Citrus_greening)": "柑橘黄龙病",
    "Peach___Bacterial_spot": "桃细菌性斑点病",
    "Peach___healthy": "桃（健康）",
    "Pepper,_bell___Bacterial_spot": "甜椒细菌性斑点病",
    "Pepper,_bell___healthy": "甜椒（健康）",
    "Potato___Early_blight": "马铃薯早疫病",
    "Potato___Late_blight": "马铃薯晚疫病",
    "Potato___healthy": "马铃薯（健康）",
    "Raspberry___healthy": "覆盆子（健康）",
    "Soybean___healthy": "大豆（健康）",
    "Squash___Powdery_mildew": "南瓜白粉病",
    "Strawberry___Leaf_scorch": "草莓叶焦枯病",
    "Strawberry___healthy": "草莓（健康）",
    "Tomato___Bacterial_spot": "番茄细菌性斑点病",
    "Tomato___Early_blight": "番茄早疫病",
    "Tomato___Late_blight": "番茄晚疫病",
    "Tomato___Leaf_Mold": "番茄叶霉病",
    "Tomato___Septoria_leaf_spot": "番茄斑枯病",
    "Tomato___Spider_mites Two-spotted_spider_mite": "番茄红蜘蛛（二斑叶螨）",
    "Tomato___Target_Spot": "番茄靶斑病",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": "番茄黄化曲叶病毒病",
    "Tomato___Tomato_mosaic_virus": "番茄花叶病毒病",
    "Tomato___healthy": "番茄（健康）",
}


def build_classifier(backbone: str, num_classes: int, attention: str = "none",
                     reduction: int = 16, checkpoint: str = None,
                     device=None):
    """Build a model and (optionally) load a checkpoint, ready for inference."""
    if device is None:
        device = get_device()
    # pretrained=False: every weight is overwritten by the checkpoint anyway.
    model = build_model(backbone, num_classes, attention=attention,
                        reduction=reduction, pretrained=False)
    if checkpoint is not None:
        ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
    model = model.to(device)
    model.eval()
    return model, device


def predict_topk(model, image, class_names, size: int = 224, device=None,
                 topk: int = 5):
    """Classify a PIL image; return top-k [(raw_name, zh_name, prob)]."""
    transform = build_transforms(train=False, size=size)
    x = transform(image.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        return rank_logits(model(x), class_names, topk)


def rank_logits(logits, class_names, topk):
    probs = torch.softmax(logits.detach(), dim=1)[0]
    topk = min(topk, len(class_names))
    vals, idxs = probs.topk(topk)
    out = []
    for v, i in zip(vals.tolist(), idxs.tolist()):
        raw = class_names[i]
        out.append((raw, CHINESE_LABELS.get(raw, raw), float(v)))
    return out


def predict_topk_tta(model, image, class_names, size: int = 224, device=None,
                     topk: int = 5):
    """Test-time augmentation: average softmax over 4 flips, then take top-k.

    Returns the same format as predict_topk. Small but reliable boost for
    real-world images whose orientation varies.
    """
    transform = build_transforms(train=False, size=size)
    img = image.convert("RGB")
    views = [
        img,
        img.transpose(Image.FLIP_LEFT_RIGHT),
        img.transpose(Image.FLIP_TOP_BOTTOM),
        img.transpose(Image.FLIP_LEFT_RIGHT).transpose(Image.FLIP_TOP_BOTTOM),
    ]
    probs = None
    with torch.no_grad():
        for v in views:
            x = transform(v).unsqueeze(0).to(device)
            p = torch.softmax(model(x), dim=1)
            probs = p if probs is None else probs + p
    probs = (probs / len(views))[0]
    topk = min(topk, len(class_names))
    vals, idxs = probs.topk(topk)
    out = []
    for v, i in zip(vals.tolist(), idxs.tolist()):
        raw = class_names[i]
        out.append((raw, CHINESE_LABELS.get(raw, raw), float(v)))
    return out
