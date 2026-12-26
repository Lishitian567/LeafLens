# 数据和素材说明

- [PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset) · Mohanty、Hughes、Salathé，2016，*Using Deep Learning for Image-Based Plant Disease Detection*。图鉴 00–37.jpg 按 src/inference.py 的类别顺序选取，供网页缩放展示。随数据提供的 [README_HF.md](https://github.com/spMohanty/PlantVillage-Dataset/blob/7f7ecc7e1eaca78107e3affe7cb5abd9427e139a/README_HF.md) 标注 [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/)。原图及其衍生图片保留相应许可。
- [Cropped PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset) · Singh 等，*PlantDoc: A Dataset for Visual Plant Disease Detection*。[随分类数据提供的 CC BY 4.0 文本](docs/PlantDoc-LICENSE.txt)。横幅取自 Apple___healthy/img_000005.jpg，Grad-CAM 示例使用映射后测试集 Tomato___Septoria_leaf_spot/img_000003.jpg，经过裁剪、缩放或热力图叠加。网页截图含这些数据集的素材。原图片的第三方权利仍需尊重。
- [GA-CCB](https://github.com/Governeson/GA-CCB) 用于思路参考，本项目独立实现混合模型。骨干模型使用 [torchvision](https://github.com/pytorch/vision) 和 ImageNet 预训练参数。未随 Git 源码分发预训练模型。
- 病害图鉴的参考链接保存在 [guide.json](src/guide.json)。演示截图来自项目运行记录，线上页面可能更新。代码发布许可由项目组另行决定。
