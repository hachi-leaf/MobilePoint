# MobilePoint

**简体中文** · [English](README.en.md)

MobilePoint 是一款基于 MobileNet 的轻量级局部特征提取网络。它沿用 SuperPoint 的双头结构，从单张灰度图中提取关键点及其 256 维描述子。

## 模型对比与下载

我们在 HPatches 的 110 个场景、550 对图像上对比了三款模型（PyTorch FP32）。每张图像缩放到 640×448，独立提取最多 500 个关键点。评测脚本再用双向最近邻法匹配两张图的描述子。

| 模型 | 参数量 | 匹配精确率 | 每对平均正确匹配数 | 下载 |
|---|---:|---:|---:|---|
| SuperPoint（原版） | 1,300,865 | 75.70% | 223.91 | [官方仓库](https://github.com/magicleap/SuperPointPretrainedNetwork) |
| MobilePoint-MNv3 | **779,873** | 75.94% | 224.03 | [PyTorch](models/MobilePoint-MNv3/mobilepoint_mnv3_1x1x448x640.pt) · [ONNX](models/MobilePoint-MNv3/mobilepoint_mnv3_1x1x448x640.onnx) · [X5 BIN](models/MobilePoint-MNv3/mobilepoint_mnv3_1x1x448x640.bin) |
| MobilePoint-MNv4 | 923,353 | **77.08%** | **228.72** | [PyTorch](models/MobilePoint-MNv4/mobilepoint_mnv4_1x1x448x640.pt) · [ONNX](models/MobilePoint-MNv4/mobilepoint_mnv4_1x1x448x640.onnx) · [X5 BIN](models/MobilePoint-MNv4/mobilepoint_mnv4_1x1x448x640.bin) |

**MNv3 参数最少，MNv4 的整体匹配精确率最高。** 与原版 SuperPoint 相比，MNv4 的参数量少 29%，平均每对图像多找到 4.81 个正确匹配。单看视角变化的场景，原版 SuperPoint 仍略占优势。

原版 SuperPoint 的数据来自我们用官方权重 `superpoint_v1.pth` 做的测试，并非摘自论文。表中只比较浮点模型，X5 量化仿真结果单独列出。本仓库不分发 SuperPoint 权重。

## 快速上手

需要 Python 3.10 或更高版本。按 [PyTorch 安装说明](https://pytorch.org/get-started/locally/) 安装匹配的 `torch` 和 `torchvision`，然后在仓库根目录运行：

```bash
python -m pip install -r requirements.txt
python detect.py --weights models/MobilePoint-MNv4/mobilepoint_mnv4_1x1x448x640.onnx --source photo.jpg --output runs/detect
```

把 `photo.jpg` 换成自己的图片。运行后，在 `runs/detect/` 中可以看到：

- `photo.png`：标出关键点的预览图。
- `photo.npz`：关键点坐标 `points_xy`、得分 `scores`、描述子 `descriptors`，以及缩放后的尺寸 `image_size_wh` 和原图尺寸 `original_size_wh`。

想用 PyTorch 推理，把 `--weights` 指向同名 `.pt` 文件即可。`.bin` 供 RDK X5 使用，不能用这个脚本直接运行。

关键点坐标对应 **640×448** 的图像。如果原图只做过缩放，用下面的公式还原坐标。若还做过裁剪、补边或畸变校正，还需还原相应的变换。

```text
x0 = (x + 0.5) * 原图宽度 / 640 - 0.5
y0 = (y + 0.5) * 原图高度 / 448 - 0.5
```

## 加载 PyTorch 模型

```python
import torch
from models import create_model, model_path

arch = 'mnv4'
model = create_model(arch, weights=model_path(arch)).eval()
with torch.inference_mode():
    semi, desc, raw_desc = model(torch.rand(1, 1, 448, 640))
```

将 `arch` 改为 `'mnv3'` 即可切换模型。`create_model` 只读取本地权重。`.pt` 只保存 `state_dict`，其中每个张量都与训练时选出的指数移动平均（EMA）权重一致。

[MNv3](models/mobilepoint_mnv3.py) 使用 MobileNetV3-Large 的前 7 个特征模块，输出 40 通道特征。[MNv4](models/mobilepoint_mnv4.py) 使用 MobileNetV4-Conv-Large 的前几层，输出 96 通道特征。两者的特征图宽高都是输入的 1/8，经 128 通道卷积后分别用于检测关键点和生成描述子。

PyTorch 返回三个张量：`semi` 是检测分数（未做 softmax），`desc` 是逐格做过 L2 归一化的描述子，`raw_desc` 是归一化前的描述子。

### 导出 ONNX

```bash
python export.py --arch mnv4
```

默认在 `runs/export/` 下生成固定输入尺寸的浮点 ONNX，不覆盖已有文件。导出时只保留两个输出，默认把描述子的 L2 归一化留给后处理。若希望在模型内完成这一步，添加 `--normalize`。

导出脚本不生成 X5 BIN。仓库里的 MNv3 ONNX 在编译前做过等价的通道缩放，因此重新导出的文件可能与它不同。

## 部署接口

| 张量 | 形状（NCHW） | 仓库中的 ONNX | X5 BIN |
|---|---|---|---|
| `image` | 1×1×448×640 | FP32，灰度 / 255 | S8，按输入 scale 量化 |
| `semi` | 1×65×56×80 | FP32 logits，最后一类为背景 | INT32，逐通道反量化 |
| `desc` | 1×256×56×80 | FP32，未归一化 | INT32，逐通道反量化后做 L2 |

先把图像转成灰度图，用 `INTER_AREA` 缩放到 640×448。**像素值只除以 255 一次**。两个 X5 模型的输入量化系数 `scale` 均为 `0.007874015718698502`，零点为 0。

```text
q = clip(round((gray / 255) / scale), -128, 127)
```

灰度 0 和 255 分别映射到 0 和 127。不要用 `gray - 128`。请从运行时读取输出张量的名称、形状、内存步长和各通道的量化系数，不要假定两个输出的顺序。

反量化后，按 [推理示例](detect.py) 处理两个输出：

- `semi`：对 65 类做 softmax，去掉背景类，将剩余 64 个分数排成 8×8 的像素块。
- `desc`：对每个网格位置的 256 维向量做 L2 归一化，在 `(x/8−0.5, y/8−0.5)` 处双线性插值，再对每个关键点的描述子做一次 L2 归一化。

### X5 量化仿真

两个模型都用同一批 32 张灰度图做混合精度量化校准。下表用 Oxford 的 40 对图像比较浮点模型和配套量化模型，**在 x86 上仿真，未用 X5 实机测量这组精度**。这些图像也用于选择量化方案。

| 模型 | 浮点 | 量化仿真 | 描述子平均余弦相似度 |
|---|---:|---:|---:|
| MobilePoint-MNv3 | 70.24% / 209.38 | 69.83% / 202.33 | 0.9460 |
| MobilePoint-MNv4 | 72.27% / 217.60 | **71.61% / 214.95** | 0.9968 |

中间两列都按“匹配精确率 / 每对图像的平均正确匹配数”列出。最后一列用浮点模型检出的关键点，在相同位置比较量化前后描述子的相似度。

请从运行时读取模型名。MNv3 的 BIN 只改了文件名，内部名称仍是 `mobilepoint_1x1x448x640`；MNv4 的内部名称是 `mobilepoint_mnv4_1x1x448x640`。

## 匹配评测

将 HPatches 按光照变化和视角变化分开看，结果如下。每格为**匹配精确率 / 每对图像的平均正确匹配数**。

| 场景 | SuperPoint（原版） | MobilePoint-MNv3 | MobilePoint-MNv4 |
|---|---:|---:|---:|
| 光照变化，275 对 | 76.20% / 242.77 | 78.82% / 253.01 | **79.05% / 253.10** |
| 视角变化，275 对 | **75.12% / 205.05** | 72.51% / 195.05 | 74.77% / 204.33 |

### 如何复测 MobilePoint

准备 [HPatches 图像序列](https://github.com/hpatches/hpatches-dataset) 或 Oxford 仿射图像集，将命令中的路径换成本地数据目录。仓库不包含数据集。以下命令用于评测 MobilePoint，不会下载或运行原版 SuperPoint。

```bash
python val.py --weights models/MobilePoint-MNv4/mobilepoint_mnv4_1x1x448x640.pt --dataset hpatches --data /path/to/hpatches-sequences-release --output runs/hpatches.json
python val.py --weights models/MobilePoint-MNv4/mobilepoint_mnv4_1x1x448x640.onnx --dataset oxford --data /path/to/oxford
```

### 如何判定匹配正确

1. 每张图独立选点。先做半径为 4 像素的非极大值抑制（NMS），再去掉距边缘不足 4 像素的点。最多保留 500 个点，不另设分数阈值。
2. 按描述子的余弦相似度寻找最近邻。只有两点互为最近邻时才配对，不做比值筛选。
3. 匹配完成后，才用数据集提供的单应矩阵将第一张图的点投影到第二张图。投影位置与匹配点相距不超过 3 像素，就算匹配正确。

**匹配精确率**是正确匹配总数除以匹配总数。**平均每对正确匹配数**是正确匹配总数除以图像对数，匹配失败的图像对也计入分母。

HPatches 原有 116 个场景。我们剔除了与 Oxford 重合的 5 个场景和重复的 `i_table`，保留的场景见 [评测清单](val.py)。不同浮点后端的舍入方式和同分点排序可能使个别图像对的结果略有差异。两版 MobilePoint 的训练方法也不同，不能把结果差异完全归因于主干网络。

## 微调

[MNv3 训练配置](data/hyps/hyp.mnv3.yaml) 和 [MNv4 训练配置](data/hyps/hyp.mnv4.yaml) 记录了各阶段的训练参数，以及最终选用的是哪一步保存的权重。`train.py` 从现有权重开始，只执行最后一个微调阶段，不包含合成图预训练、伪标签生成和前期对照实验。

用一个包含 JPG 或 PNG 图片的目录，在 CPU 上试跑一步：

```bash
python train.py --arch mnv4 --data /path/to/images --steps 1 --batch-size 1 --workers 0 --device cpu --name quick
```

正式微调时，训练集和验证集不要使用相同图片。MNv3 至少需要 192 张验证图，MNv4 至少需要 448 张。

```bash
python train.py --arch mnv4 --data /path/to/train2014 --val /path/to/val2017 --device cuda --name mnv4
python train.py --arch mnv3 --data /path/to/train2014 --val /path/to/val2017 --teacher /path/to/SuperPoint --device cuda --name mnv3
```

- **MNv4** 默认使用本仓库的 MNv3 作为教师，训练时不更新教师的权重。
- **MNv3** 使用 [rpautrat/SuperPoint](https://github.com/rpautrat/SuperPoint) 社区实现作为教师，与首页对比的原版模型不同。请按其许可自行准备可信的本地代码和 `weights/superpoint_v6_from_tf.pth`，用 `--teacher` 指定该项目的根目录。

`steps: 0` 表示当验证成绩不再改善时自动停止。如果不提供验证集，请用 `--steps` 指定正整数。

训练结果保存在 `runs/train/<name>/weights/`。`last.pt` 保存 EMA 权重和优化器状态；只有启用验证才会生成 `best.pt`。训练中断后，沿用原参数并加上 `--resume`，不要同时指定 `--weights`。恢复训练时会重新打乱图片顺序。更多选项见 `python train.py --help`。

## 相关工作

本项目使用 [PyTorch / torchvision](https://github.com/pytorch/vision)，参考 [MobileNetV3](https://arxiv.org/abs/1905.02244)、[MobileNetV4](https://arxiv.org/abs/2404.10518) 和 [SuperPoint](https://arxiv.org/abs/1712.07629)。MNv4 合成阶段使用 [timm](https://github.com/huggingface/pytorch-image-models) 主干初始化。训练图像来自 [COCO](https://cocodataset.org/)。目录组织参考 [YOLOv5 v7.0](https://github.com/ultralytics/yolov5/tree/v7.0)，未引入其模型或训练实现。数据、第三方模型及工具链按各自的许可条款使用。

项目代码采用 [MIT 许可证](LICENSE)。
