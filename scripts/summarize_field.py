"""Write a paired comparison from train_field's saved predictions."""
import json
from collections import Counter
from pathlib import Path

from src.inference import CHINESE_LABELS

OUT = Path("results/field_v2")
TEST = Path("data/PlantDoc/mapped/test")


def read(name):
    return json.loads((OUT / name).read_text(encoding="utf8"))


def main():
    result = read("comparison.json")
    best = read("validation.json")["best"]
    tags = ("old", "candidate")
    errors = [read(tag + "_errors.json") for tag in tags]
    counts = Counter(p.parent.name for p in TEST.glob("*/*")
                     if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    n = sum(counts.values())
    files = [{r["file"] for r in rows} for rows in errors]
    lines = [
        "# 真实照片识别对比",
        "",
        f"两版模型都从 38 类中选择第一名。PlantDoc 测试集有 {n} 张照片，涵盖 {len(counts)} 类。"
        "完整答对指作物和病害或健康状态都选对。",
        "",
        "| 模型 | 完整答对 | 只看作物的正确率 | 作物认错 | 作物对但状态错 | Macro-F1 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for tag, label, rows in zip(tags, ("原网页模型", "增强版"), errors):
        m = result[tag]["field"]
        wrong_crop = sum(r["true"].split("___")[0] != r["predicted"].split("___")[0]
                         for r in rows)
        if (n != m["n"] or n - len(rows) != round(n * m["accuracy"])
                or n - wrong_crop != round(n * m["crop_accuracy"])):
            raise ValueError(f"Inconsistent test counts for {tag}")
        lines.append(f"| {label} | {n-len(rows)}/{n}（{m['accuracy']:.2%}）"
                     f" | {m['crop_accuracy']:.2%} | {wrong_crop} | {len(rows)-wrong_crop}"
                     f" | {m['macro_f1']:.4f} |")
    mode = {"center": "中心裁剪", "full": "全图缩放"}[best["mode"]]
    lines.extend([
        "",
        f"增强版纠正了原来认错的 {len(files[0]-files[1])} 张，"
        f"也把原来认对的 {len(files[1]-files[0])} 张认错了。"
        f"两版都没答对的有 {len(files[0]&files[1])} 张。",
        "",
        "## 分类别看",
        "",
        "表中数字表示完整答对的张数。每类样本较少，不能直接推算手机实拍的成功率。",
        "",
        "| 照片标注 | 张数 | 原版答对 | 增强版答对 | 增强版最常见误判（并列取一种） |",
        "|---|---:|---:|---:|---|",
    ])
    misses = [Counter(row["true"] for row in rows) for rows in errors]
    for name, total in sorted(counts.items()):
        wrong = Counter(r["predicted"] for r in errors[1] if r["true"] == name)
        guess = "无"
        if wrong:
            pred, freq = wrong.most_common(1)[0]
            guess = f"{CHINESE_LABELS[pred]}（{freq} 张）"
        lines.append(f"| {CHINESE_LABELS[name]} | {total} | {total-misses[0][name]}"
                     f" | {total-misses[1][name]} | {guess} |")
    old, new = (result[tag]["lab"] for tag in tags)
    lines.extend([
        "",
        "## 评估方法和局限",
        "",
        f"- 用 {best['n']} 张验证图选出第 {best['epoch']} 轮权重和{mode}，随后才评估测试图。"
        "Macro-F1 对测试集中实际出现的每个类别等权计分。",
        "- 每轮使用 2,107 张真实训练图和同等数量的实验室训练图。增强版沿用原网页模型的 38 个类别。"
        "未知类别也会被分到已知类别，高分仍可能出错。",
        f"- 在原 PlantVillage 的 {old['n']:,} 张实验室测试图上，原版准确率为 {old['accuracy']:.2%}，"
        f"增强版为 {new['accuracy']:.2%}。原划分存在同一叶片跨集合的情况，仅作参考。",
        "",
    ])
    dest = OUT / "真实照片对比.md"
    dest.write_text("\n".join(lines), encoding="utf8")
    print(dest)


if __name__ == "__main__":
    main()
