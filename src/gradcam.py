"""Class-specific Grad-CAM on the same center crop used for diagnosis."""
import numpy as np
from PIL import Image
import torch

from src.datasets import build_transforms


def cam_forward(model, image, device):
    """Keep a graph for the classifier only. No hooks or parameter gradients."""
    resize, crop, to_tensor, normalize = build_transforms(train=False).transforms
    resized = resize(image.convert("RGB"))
    patch = crop(resized)
    # Match torchvision CenterCrop's rounding, including odd resize dimensions.
    box = []
    for width, size in zip(resized.size, patch.size):
        start = round((width - size) / 2)
        box.append((start / width, (start + size) / width))
    with torch.no_grad():
        x = normalize(to_tensor(patch)).unsqueeze(0).to(device)
        features = model.forward_features(x)
    features = features.detach().requires_grad_(True)
    logits = model.classify_features(features)
    return logits, features, box


def activation_map(logits, features, target):
    """Positive contribution to the selected pre-softmax class score."""
    gradient, = torch.autograd.grad(logits[0, target], features)
    weights = gradient.mean(dim=(2, 3), keepdim=True)
    response = (features.detach() * weights).sum(dim=1)[0].relu()
    low, high = torch.aminmax(response)
    if not torch.isfinite(response).all() or high - low <= 1e-10:
        return None
    return ((response - low) / (high - low)).cpu().numpy()


def render_maps(image, response, box):
    """Only color pixels from the field of view actually seen by the network."""
    original = image.convert("RGB")
    original.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
    (x0, x1), (y0, y1) = box
    w, h = original.size
    left, top = round(x0*w), round(y0*h)
    size = (max(1, round(x1*w) - left), max(1, round(y1*h) - top))
    intensity = np.asarray(Image.fromarray(response).resize(size, Image.Resampling.BILINEAR))
    palette = np.array([[28, 60, 207], [12, 180, 241], [27, 195, 113],
                        [255, 218, 42], [241, 41, 23]])
    stops = np.linspace(0, 1, len(palette))
    colors = np.stack([np.interp(intensity, stops, channel) for channel in palette.T], axis=-1)
    patch = Image.fromarray(colors.astype(np.uint8))
    heat = Image.new("RGB", original.size, (32, 36, 45))
    heat.paste(patch, (left, top))
    return original, heat, (original, patch, (left, top))


def blend_overlay(state, opacity):
    """Use session-local PIL images only. Moving the slider never reruns a model."""
    if state is None:
        return None
    original, patch, (x, y) = state
    out = original.copy()
    base = original.crop((x, y, x + patch.width, y + patch.height))
    out.paste(Image.blend(base, patch, opacity / 100), (x, y))
    return out
