"""Traditional baseline: LBP / HOG features + SVM (no torch dependency).

Run from the project root:
    python -m src.baseline_svm --data-dir data/PlantVillage/split --feature lbp
"""
import argparse
import json
import os

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from tqdm import tqdm

from src.metrics import compute_metrics


def lbp_histogram(gray: np.ndarray, bins: int = 256) -> np.ndarray:
    """Basic 8-neighbour, radius-1 LBP histogram (normalised)."""
    h, w = gray.shape
    g = gray.astype(np.int32)
    center = g[1:h - 1, 1:w - 1]
    offsets = [(-1, -1), (-1, 0), (-1, 1), (0, 1),
               (1, 1), (1, 0), (1, -1), (0, -1)]
    code = np.zeros_like(center, dtype=np.uint8)
    for i, (dy, dx) in enumerate(offsets):
        neighbor = g[1 + dy:h - 1 + dy, 1 + dx:w - 1 + dx]
        code |= ((neighbor >= center).astype(np.uint8) << i)
    hist, _ = np.histogram(code, bins=bins, range=(0, bins))
    return hist.astype(np.float32) / (hist.sum() + 1e-6)


def hog_features(gray: np.ndarray, size: int = 128, cells: int = 8,
                 bins: int = 9) -> np.ndarray:
    """Histogram of Oriented Gradients (Dalal-Triggs), pure numpy (vectorised).

    Equivalent configuration to cv2.HOGDescriptor(win=128, cell=8, block=16,
    stride=8, bins=9) but with no dependency on OpenCV's objdetect module
    (removed in opencv-python 5.x).
    """
    img = cv2.resize(gray, (size, size)).astype(np.float32)
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=1)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=1)
    mag = np.sqrt(gx * gx + gy * gy)
    ang = np.rad2deg(np.arctan2(gy, gx)) % 180.0  # unsigned [0, 180)

    bin_idx = np.minimum((ang * (bins / 180.0)).astype(np.int32), bins - 1)

    n_cells = size // cells
    cell_ii = np.arange(size) // cells                     # (size,)
    cell_idx = cell_ii[:, None] * n_cells + cell_ii[None, :]  # per-pixel cell id
    flat = (cell_idx * bins + bin_idx).ravel()
    hist = np.bincount(flat, weights=mag.ravel(),
                       minlength=n_cells * n_cells * bins)
    cell_hists = hist.reshape(n_cells, n_cells, bins).astype(np.float32)

    # L2-normalise over 2x2 overlapping cell blocks (Dalal-Triggs style).
    blk = sliding_window_view(cell_hists, (2, 2), axis=(0, 1))  # (15, 15, 2, 2, 9)
    blk = blk.reshape(-1, 4 * bins)
    norm = np.linalg.norm(blk, axis=1, keepdims=True) + 1e-6
    return (blk / norm).ravel().astype(np.float32)


def list_samples(root):
    """Return (path, class_idx) pairs for an ImageFolder-style directory."""
    classes = sorted(d for d in os.listdir(root)
                     if os.path.isdir(os.path.join(root, d)))
    class_to_idx = {c: i for i, c in enumerate(classes)}
    samples = []
    for cls in classes:
        cdir = os.path.join(root, cls)
        for fn in os.listdir(cdir):
            if fn.lower().endswith((".jpg", ".jpeg", ".png")):
                samples.append((os.path.join(cdir, fn), class_to_idx[cls]))
    return samples


def load_features(root, feature, max_samples, size):
    samples = list_samples(root)
    if max_samples and max_samples < len(samples):
        samples = samples[:max_samples]
    X, y = [], []
    for path, label in tqdm(samples, desc=os.path.basename(root)):
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        img = cv2.resize(img, (size, size))
        feat = lbp_histogram(img) if feature == "lbp" else hog_features(img)
        X.append(feat)
        y.append(label)
    return np.stack(X), np.array(y)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--feature", type=str, default="lbp", choices=["lbp", "hog"])
    parser.add_argument("--max-train", type=int, default=None)
    parser.add_argument("--max-test", type=int, default=None)
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--C", type=float, default=1.0)
    parser.add_argument("--kernel", type=str, default="linear",
                        choices=["linear", "rbf"])
    parser.add_argument("--output-dir", type=str, default="results/svm")
    args = parser.parse_args()

    print(f"[svm] feature={args.feature}, loading train...")
    X_train, y_train = load_features(os.path.join(args.data_dir, "train"),
                                     args.feature, args.max_train, args.size)
    print(f"[svm] train {X_train.shape}, loading test...")
    X_test, y_test = load_features(os.path.join(args.data_dir, "test"),
                                   args.feature, args.max_test, args.size)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    clf = SVC(C=args.C, kernel=args.kernel, gamma="scale", random_state=42)
    print(f"[svm] fitting ({args.kernel} kernel)...")
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    metrics = compute_metrics(y_test, y_pred)
    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, f"{args.feature}_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Macro-F1: {metrics['macro_f1']:.4f}")
    print(f"Macro-Precision: {metrics['macro_precision']:.4f}")
    print(f"Macro-Recall: {metrics['macro_recall']:.4f}")


if __name__ == "__main__":
    main()
