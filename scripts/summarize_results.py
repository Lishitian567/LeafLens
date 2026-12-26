"""Collect every experiment's metrics into a comparison table (Macro-F1 primary).

Reads:
  - traditional baselines:  results/svm/{lbp,hog}_metrics.json
  - deep learning val F1:   results/<name>/best_f1.json
  - deep learning test set: results/<name>/test_metrics.json (from src.evaluate)

Prints a table sorted by test Macro-F1 (falls back to val Macro-F1 if the test
metrics have not been generated yet).
"""
import json
import os

ROOT = os.path.join(os.path.dirname(__file__), "..")

# (display name, results dir, num_classes)
DEEP = [
    ("ResNet50 (baseline)", "baseline_resnet50", 38),
    ("ResNet50 + SE", "resnet50_se", 38),
    ("ResNet50 + CBAM", "resnet50_cbam", 38),
    ("EfficientNet-B3 (baseline)", "efficientnet_b3", 38),
    ("EfficientNet-B3 + CBAM", "efficientnet_b3_cbam", 38),
    ("Hybrid CNN+Transformer", "hybrid", 38),
    ("Tomato ResNet50 + CBAM", "tomato_resnet50_cbam", 10),
]

TRAD = [
    ("LBP + SVM", "lbp"),
    ("HOG + SVM", "hog"),
]


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main():
    rows = []

    for feat in ("lbp", "hog"):
        p = os.path.join(ROOT, "results", "svm", f"{feat}_metrics.json")
        if os.path.exists(p):
            m = load_json(p)
            rows.append({
                "name": f"{feat.upper()} + SVM",
                "val_f1": None,
                "test_f1": m.get("macro_f1"),
                "test_acc": m.get("accuracy"),
            })

    for name, d, _ in DEEP:
        dpath = os.path.join(ROOT, "results", d)
        val_f1 = None
        vf = os.path.join(dpath, "best_f1.json")
        if os.path.exists(vf):
            val_f1 = load_json(vf).get("best_macro_f1")

        test_f1 = test_acc = None
        tf = os.path.join(dpath, "test_metrics.json")
        if os.path.exists(tf):
            m = load_json(tf)["metrics"]
            test_f1 = m.get("macro_f1")
            test_acc = m.get("accuracy")

        rows.append({
            "name": name,
            "val_f1": val_f1,
            "test_f1": test_f1,
            "test_acc": test_acc,
        })

    # Sort by test Macro-F1 (primary) descending; missing values go last.
    rows.sort(key=lambda r: (r["test_f1"] is not None, r["test_f1"] or 0),
              reverse=True)

    print(f"{'Method':<26} {'Val Macro-F1':>13} {'Test Macro-F1':>13} {'Test Acc':>9}")
    print("-" * 64)
    for r in rows:
        val = f"{r['val_f1']:.4f}" if r["val_f1"] is not None else "     -"
        tst = f"{r['test_f1']:.4f}" if r["test_f1"] is not None else "     -"
        acc = f"{r['test_acc']:.4f}" if r["test_acc"] is not None else "     -"
        print(f"{r['name']:<26} {val:>13} {tst:>13} {acc:>9}")


if __name__ == "__main__":
    main()
