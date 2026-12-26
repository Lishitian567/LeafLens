"""Dataset loading and image transforms."""
import os
import random

import numpy as np
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class RandomBackgroundReplace:
    """Replace a near-uniform (lab-style) background with a random one.

    The background colour is estimated from the image border (median of the
    four edge rows/columns), then every pixel close to that colour is replaced
    by a random gradient + noise. This breaks the model's reliance on the clean
    PlantVillage background (which is grey, not white) and makes it more robust
    to real-world photos. Images with a complex real background (no large
    near-uniform region) are left untouched.
    """

    def __init__(self, p: float = 0.5, tol: float = 40.0,
                 min_bg_frac: float = 0.15):
        self.p = p
        self.tol = tol
        self.min_bg_frac = min_bg_frac

    def __call__(self, img):
        if random.random() > self.p:
            return img
        arr = np.asarray(img).astype(np.float32)          # HxWx3, 0..255
        h, w = arr.shape[:2]
        # background colour = median of the border pixels (edges are almost
        # entirely background in lab images)
        border = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]])
        bg_color = np.median(border, axis=0)
        dist = np.abs(arr - bg_color).mean(axis=2)        # closeness to background
        bg_mask = dist < self.tol
        if bg_mask.mean() < self.min_bg_frac:             # complex real background
            return img

        base = np.random.randint(0, 200, size=3).astype(np.float32)
        grad = np.linspace(0.8, 1.2, h, dtype=np.float32)[:, None, None]
        new_bg = base[None, None, :] * grad
        new_bg = new_bg + np.random.normal(0, 15, size=arr.shape).astype(np.float32)
        new_bg = np.clip(new_bg, 0, 255)
        out = np.where(bg_mask[..., None], new_bg, arr).astype(np.uint8)
        return Image.fromarray(out)


def build_transforms(train: bool = True, size: int = 224,
                     strong: bool = False, bg_replace: bool = False):
    """Image transforms.

    `strong` enables a heavier augmentation schedule (wider crop, rotation,
    stronger colour jitter, random erasing) for real-world robustness.
    `bg_replace` applies RandomBackgroundReplace to lab images.
    """
    if train:
        ops = []
        if bg_replace:
            ops.append(RandomBackgroundReplace(p=0.5))
        scale = (0.5, 1.0) if strong else (0.8, 1.0)
        ops.append(transforms.RandomResizedCrop(size, scale=scale))
        ops.append(transforms.RandomHorizontalFlip())
        ops.append(transforms.RandomVerticalFlip())
        if strong:
            ops.append(transforms.RandomRotation(degrees=30))
            ops.append(transforms.ColorJitter(brightness=0.4, contrast=0.4,
                                              saturation=0.4, hue=0.1))
        else:
            ops.append(transforms.ColorJitter(brightness=0.2, contrast=0.2,
                                              saturation=0.2, hue=0.05))
        ops.append(transforms.ToTensor())
        ops.append(transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD))
        if strong:
            ops.append(transforms.RandomErasing(p=0.3, scale=(0.02, 0.15)))
        return transforms.Compose(ops)

    return transforms.Compose([
        transforms.Resize(int(size * 1.14)),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def build_loaders(root: str, batch_size: int = 32, size: int = 224,
                  num_workers: int = 4, strong: bool = False,
                  bg_replace: bool = False):
    """Build train/val/test loaders from an ImageFolder-style directory.

    Expected layout:
        root/train/<class>/<img>
        root/val/<class>/<img>
        root/test/<class>/<img>
    """
    train_ds = datasets.ImageFolder(
        os.path.join(root, "train"),
        transform=build_transforms(True, size, strong, bg_replace))
    val_ds = datasets.ImageFolder(os.path.join(root, "val"),
                                  transform=build_transforms(False, size))
    test_ds = datasets.ImageFolder(os.path.join(root, "test"),
                                   transform=build_transforms(False, size))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=True)

    return train_loader, val_loader, test_loader, train_ds.classes
