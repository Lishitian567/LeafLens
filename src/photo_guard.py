"""Independent image check before the local web classifier."""
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torchvision.models import ResNet50_Weights, resnet50

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "results" / "leaf_guard" / "reference.pt"
WEIGHTS = ResNet50_Weights.IMAGENET1K_V2
PREPROCESS = WEIGHTS.transforms()


@lru_cache(maxsize=1)
def encoder():
    # Use only the cached ImageNet model. Never fetch weights from a request.
    path = Path(torch.hub.get_dir()) / "checkpoints" / WEIGHTS.url.split("/")[-1]
    model = resnet50(weights=None)
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    model.fc = torch.nn.Identity()
    return model.eval()


@torch.inference_mode()
def embed(batch):
    return torch.nn.functional.normalize(encoder()(batch), dim=1)


def similarity(features, bank):
    # Require agreement with several training photos, not just one neighbor.
    return (features @ bank.T).topk(5, dim=1).values.mean(dim=1)


@lru_cache(maxsize=1)
def reference():
    return torch.load(REFERENCE, map_location="cpu", weights_only=True)


def quality_issue(image):
    if min(image.size) < 64:
        return "图片尺寸太小，暂不判断。请上传清晰原图，避免使用缩略图。"
    gray = np.asarray(image.convert("L").resize((224, 224)), dtype=np.float32)
    if gray.std() < 5:
        return "画面缺少细节，暂不判断。请检查光线，避免全黑、过曝或纯色画面。"
    if np.abs(np.diff(gray, axis=0)).mean() + np.abs(np.diff(gray, axis=1)).mean() < 1.5:
        return "画面纹理不清，暂不判断。请对焦叶片后重新拍摄。"
    return None


def screen_photo(image):
    issue = quality_issue(image)
    if issue:
        return issue
    try:
        ref = reference()
        features = embed(PREPROCESS(image.convert("RGB")).unsqueeze(0))
    except (OSError, RuntimeError):
        return ("叶片检查所需的本地文件暂不可用，已暂停识别。"
                "请检查 ResNet50 缓存和 results/leaf_guard/reference.pt。")
    score = similarity(features, ref["bank"]).item()
    if not score >= ref["threshold"]:
        return ("**暂不识别** · 画面与已知叶片样本差异较大。"
                "请确认拍摄对象是支持的作物，让一片叶子居中并占据大部分画面。")
    return None
