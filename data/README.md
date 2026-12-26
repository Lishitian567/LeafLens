# 从数据到结果

在项目根目录执行，先按[环境说明](../weights/README.md)安装依赖。原实验使用 Python 3.12、PyTorch 2.5.1、torchvision 0.20.1、CUDA 12.1 和 RTX 4050 Laptop 6 GB。复现训练需要匹配显卡的 PyTorch，field_v2 脚本要求 CUDA。首次训练需要联网获取预训练权重。不同设备和随机增强可能导致结果差异。

## 1　准备照片

请在全新数据目录操作。先获取 PlantVillage 彩色原图，再用随附的文件清单复制到训练、验证和测试目录。原始脚本 make_split.py 保留供核查，不要和 restore_split 连续运行。清单保存历史分组，无法消除同一叶片跨集合的风险。

```sh
git clone --filter=blob:none --no-checkout https://github.com/spMohanty/PlantVillage-Dataset.git data/PlantVillage-Dataset
git -C data/PlantVillage-Dataset sparse-checkout set raw/color
git -C data/PlantVillage-Dataset checkout 7f7ecc7e1eaca78107e3affe7cb5abd9427e139a
python -m data.restore_split
python -m data.make_tomato_subset
```

依次核对 38,015、8,145、8,145 张。下载 [PlantDoc 分类数据 ZIP](https://github.com/pratikkayal/PlantDoc-Dataset/archive/5467f6012d78d1c446145d5f582da6096f852ae8.zip) 到 data/PlantDoc.zip，使用下列命令处理长文件名和类别映射。不要手动解压到同名目录。

```sh
python -m scripts.extract_plantdoc
python -m scripts.prepare_plantdoc
```

## 2　对照实验

```sh
python -m src.baseline_svm --data-dir data/PlantVillage/split --feature lbp
python -m src.baseline_svm --data-dir data/PlantVillage/split --feature hog
python -m src.train --config configs/resnet50_se.yaml
python -m src.evaluate --config configs/resnet50_se.yaml --checkpoint results/resnet50_se/best.pth
```

将两条深度学习命令中的 resnet50_se 同时替换为 baseline_resnet50、resnet50_cbam、efficientnet_b3、efficientnet_b3_cbam、hybrid、tomato_resnet50_cbam 可逐项复现。原 Hybrid 训练中断，若只模拟当时预算可加 --epochs 26，但这会改变学习率调度，不能保证一致。已有全部权重时可在 Bash 下运行 bash scripts/run_evaluation.sh。

## 3　真实照片增强与网页

```sh
python -m src.train --config configs/finetune_plantdoc.yaml --init-from results/resnet50_se/best.pth
python -u -m scripts.train_field
python -m scripts.summarize_field
python -m scripts.build_leaf_guard
python -m scripts.eval_leaf_guard
```

增强阶段从第一轮 PlantDoc 微调结果开始。每轮各取 2,107 张 PlantDoc 和 PlantVillage 训练照片，共训练 12 轮。在 235 张验证照片上按 Macro-F1 选择轮次和变换，本次选中第 9 轮、中心裁剪。最终在独立列出的 236 张 PlantDoc 测试照片上比较。评估依据见 [comparison.json](../experiments/field_v2/comparison.json)。网页运行前还需完成其余模型训练及[准备缓存](../weights/README.md)。
