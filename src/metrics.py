"""Metric helpers built on scikit-learn."""
import numpy as np
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                    labels=None) -> dict:
    """Overall metrics. Macro-F1 is the primary metric."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro",
                                   labels=labels, zero_division=0)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro",
                                                 labels=labels, zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro",
                                           labels=labels, zero_division=0)),
    }


def top_confusions(conf_mat: np.ndarray, class_names, k: int = 10) -> list:
    """Return the k most-confused off-diagonal class pairs."""
    pairs = []
    n = conf_mat.shape[0]
    for i in range(n):
        for j in range(n):
            if i != j:
                pairs.append((conf_mat[i, j], i, j))
    pairs.sort(reverse=True)
    out = []
    for count, i, j in pairs[:k]:
        out.append({
            "true": class_names[i],
            "pred": class_names[j],
            "count": int(count),
        })
    return out
