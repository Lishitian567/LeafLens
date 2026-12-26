# 运行叶鉴

只看网页可直接访问 [在线演示](http://47.117.55.99:7860)。Git 源码不含模型。请从 [GitHub Releases](https://github.com/Lishitian567/LeafLens/releases/tag/v5.2) 选择所需文件，下载后可对照 [SHA256SUMS](SHA256SUMS) 校验。只加载来自可信来源的权重。

| 文件 | 用法 |
|---|---|
| LeafLens-weights.zip | 配合本仓库使用。解压到根目录，应看到 weights/field_v2.pth 等 9 个权重和 results/leaf_guard/reference.pt |
| [field_v2.pth](https://github.com/Lishitian567/LeafLens/releases/download/v5.2/field_v2.pth) | 单独用于命令行，放到 weights/ 下。只包含推理参数 |
| leaflens-5.2.zip | 独立部署包，自带模型和预训练缓存。解压后进入 leaflens-5.2，安装包内依赖，在 Linux 执行 bash start.sh 后打开 http://127.0.0.1:17860 |

## 源码运行

在项目根目录打开终端，建议 Python 3.12。先建虚拟环境，Windows PowerShell 的示例如下。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

只测试推荐模型时，放好单独权重后执行下面一行。

```sh
python -m src.predict src/web/media/29.jpg --config configs/resnet50_se.yaml --checkpoint weights/field_v2.pth
```

启动完整网页前先解压权重合集。下面第一行只需联网执行一次，用于准备图片检查和混合模型所需的 ImageNet 缓存。

```sh
python -c "from torchvision.models import ResNet50_Weights as W; W.IMAGENET1K_V2.get_state_dict(check_hash=True)"
python -m src.app
```

浏览器访问 http://127.0.0.1:7860 。Windows 一键启动脚本使用当前 PATH 中的 python，使用虚拟环境时建议在激活后的终端启动。没有权重可按[实验步骤](../data/README.md)重新训练。训练产生的 results 目录与发布的 experiments 记录分离。网页优先读取 weights 文件夹，如需测试新训练结果请移走同名推理权重。
