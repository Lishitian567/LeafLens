# 叶鉴 LeafLens

**基于注意力机制与迁移学习的农作物叶片病害细粒度识别方法研究**  
计算机视觉课程 · 第 9 组　|　14 种作物　·　38 个分类标签　·　9 个可选模型

[在线体验](http://47.117.55.99:7860)　·　[实验补充材料 PDF](docs/supplement.pdf)　·　[模型下载](https://github.com/Lishitian567/LeafLens/releases/tag/v5.2)　·　[本地运行](weights/README.md)　·　[复现实验](data/README.md)　·　[原始指标](experiments/metrics.csv)

![叶鉴识别结果与关注区域](docs/diagnosis.png)

## 在实验室表现好的模型，能看懂田间照片吗？

在相同的 236 张 PlantDoc 测试照片上，原网页模型正确识别 119 张。我们让模型在每轮训练中看到等量的真实照片和实验室照片，再次微调后答对了 **161 张**。其中 54 张由错变对，12 张由对变错。最明显的变化是认错作物的照片从 74 张降到了 40 张。

![真实照片上两版模型的结果分布](docs/field.png)

| PlantDoc 自动识别 | 作物与状态均正确 | 只看作物 | Macro-F1 |
|---|---:|---:|---:|
| 第一轮 PlantDoc 微调版 | 50.42% | 68.64% | 0.4838 |
| 等量混合微调版 field_v2 | **68.22%** | **83.05%** | **0.6773** |

模型从全部 38 个标签里选第一名，Macro-F1 对测试集实际覆盖的 27 类等权统计。这里没有指定作物，也没有剔除困难图片。实验室测试准确率同期从 99.24% 降到 98.92%。[按类别查看错误与改进](experiments/field_v2/真实照片对比.md)

## 试一张叶片

1. 打开[演示站](http://47.117.55.99:7860)，可用 [番茄早疫病样图](src/web/media/29.jpg) 体验。公网演示使用 HTTP，请只上传不含个人信息的样图。拍照和剪贴板按钮可能受浏览器限制。
2. 先选自动识别和真实照片增强版；已知作物时可再指定作物，观察候选变化。番茄专用模型只覆盖 10 类。
3. 对照第一候选的热力图和图鉴。下面是 PlantDoc 番茄斑枯病样本的展示，红色表示对预测贡献较高的区域。Grad-CAM 无法给出病斑的准确边界。

| 输入 | Grad-CAM | 叠加 |
|:---:|:---:|:---:|
| ![原图](experiments/gradcam/original.png) | ![热图](experiments/gradcam/heat.png) | ![叠加图](experiments/gradcam/overlay.png) |

网页会提醒低置信度或拦截部分异常输入。236 张已知叶片中有 19 张也被拦截。高分仍可能误判，请结合拍摄环境与专业意见复核。[拒识记录](experiments/leaf_guard/evaluation.json) · [首页](docs/home.png) · [病害图鉴](docs/guide.png)

## 实验室对照与消融

PlantVillage 全量任务共 38 类，主指标为 Macro-F1。每个方法列出一次实验结果。

| 方法 | Macro-F1 | 准确率 |
|---|---:|---:|
| LBP + SVM | 0.4716 | 56.75% |
| HOG + SVM | 0.6563 | 72.00% |
| ResNet50 | 0.9948 | 99.59% |
| ResNet50 + SE | 0.9959 | 99.61% |
| ResNet50 + CBAM | 0.9933 | 99.44% |
| EfficientNet-B3 | 0.9912 | 99.34% |
| EfficientNet-B3 + CBAM | 0.9902 | 99.26% |
| CNN-Transformer | 0.9935 | 99.66% |

与 ResNet50 相比，加入 SE 后 Macro-F1 增加约 0.0011，加入 CBAM 后下降约 0.0015。单次结果不足以断言注意力模块在所有场景都有效。混合模型以预训练 ResNet50 提取特征，接入 CBAM 和 Transformer，受 GA-CCB 启发，结构有调整。该次训练计划 60 轮，在第 26 轮中断，测试使用第 18 轮保存的最佳验证权重。

**番茄单独实验**　ResNet50 + CBAM 在 10 类任务取得 Macro-F1 0.9840、准确率 98.77%。任务范围不同，单独报告。

> **划分限制**　原 PlantVillage 按文件名前缀划分，同一叶片的不同照片可能跨集合。实验室分数存在高估风险，仅用于原划分下比较。真实场景样本量也有限，不能推算任意手机照片的成功率。

## 从结果查到代码

| 想了解的问题 | 入口 |
|---|---|
| 各类别具体错在哪里？ | [SE 混淆矩阵](experiments/resnet50_se/confusion_matrix.png) · [真实照片错误清单](experiments/field_v2/candidate_errors.json) |
| 如何对照不同算法？ | [传统基线](src/baseline_svm.py) · [注意力机制](src/models/attention.py) · [混合模型](src/models/hybrid.py) · [参数](configs/) |
| 如何改善真实场景表现？ | [混合训练](scripts/train_field.py) · [验证记录](experiments/field_v2/validation.json) · [两版测试结果](experiments/field_v2/comparison.json) |
| 网页如何给出解释？ | [网页入口](src/app.py) · [图片检查](src/photo_guard.py) · [Grad-CAM](src/gradcam.py) · [测试](tests/) |

[数据、图片及参考项目署名](SOURCES.md)　·　[在线演示二维码](docs/demo.png)　·　[仓库二维码](docs/github.png)
