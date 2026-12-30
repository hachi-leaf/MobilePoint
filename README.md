# MobilePoint

**简体中文** · [English](README.en.md)

MobilePoint 是一个轻量级局部特征提取网络。它以 MobileNet 为主干，沿用 SuperPoint 的双头结构，从单张灰度图中提取关键点及其 256 维描述子。

## 模型与权重

三款模型均使用 PyTorch FP32，在 HPatches 的 110 个场景、550 对图像上测试。输入尺寸为 640×448，每张图最多提取 500 个关键点。

| 模型 | 参数量 | 匹配精确率 | 平均正确匹配数 / 图像对 | 下载 |
|---|---:|---:|---:|---|
| SuperPoint（原版） | 1,300,865 | 75.70% | 223.91 | [官方仓库](https://github.com/magicleap/SuperPointPretrainedNetwork) |
| MobilePoint-MNv3 | **779,873** | 75.94% | 224.03 | [PyTorch](models/MobilePoint-MNv3/mobilepoint_mnv3_1x1x448x640.pt) · [ONNX](models/MobilePoint-MNv3/mobilepoint_mnv3_1x1x448x640.onnx) · [BIN](models/MobilePoint-MNv3/mobilepoint_mnv3_1x1x448x640.bin) |
| MobilePoint-MNv4 | 923,353 | **77.08%** | **228.72** | [PyTorch](models/MobilePoint-MNv4/mobilepoint_mnv4_1x1x448x640.pt) · [ONNX](models/MobilePoint-MNv4/mobilepoint_mnv4_1x1x448x640.onnx) · [BIN](models/MobilePoint-MNv4/mobilepoint_mnv4_1x1x448x640.bin) |

SuperPoint 使用官方权重 `superpoint_v1.pth` 复测。仓库只提供 MobilePoint 权重。

## 提取关键点

使用 Python 3.10 或更高版本。按 [PyTorch 安装指南](https://pytorch.org/get-started/locally/) 安装匹配的 `torch` 和 `torchvision`，在仓库根目录运行：

```bash
python -m pip install -r requirements.txt
python detect.py --weights models/MobilePoint-MNv4/mobilepoint_mnv4_1x1x448x640.onnx --source photo.jpg --output runs/detect
```

`detect.py` 支持 `.pt` 和 `.onnx`。上面的命令会生成关键点预览图 `runs/detect/photo.png`，并将特征保存到 `runs/detect/photo.npz`。

```python
import numpy as np

with np.load('runs/detect/photo.npz') as f:
    xy = f['points_xy']             # (N, 2)
    scores = f['scores']            # (N,)
    descriptors = f['descriptors']  # (N, 256)
    xy_original = (xy + 0.5) * f['original_size_wh'] / f['image_size_wh'] - 0.5
```

`xy` 是 640×448 图像上的像素坐标。`xy_original` 将坐标映射回原图，仅适用于直接缩放的情况。

## 模型接口

[MNv3](models/mobilepoint_mnv3.py) 取 MobileNetV3-Large 的前 7 个特征模块，输出 40 通道特征。[MNv4](models/mobilepoint_mnv4.py) 取 MobileNetV4-Conv-Large 下采样 8 倍后的特征，输出 96 通道。两版都用一层卷积将通道数调整到 128，再分别送入关键点检测头和描述子头。

### PyTorch

```python
import torch
from detect import decode, read_image
from models import create_model, model_path

arch = 'mnv4'  # 'mnv3' / 'mnv4'
model = create_model(arch, weights=model_path(arch)).eval()
gray, _ = read_image('photo.jpg')
image = torch.from_numpy(gray)[None, None].float() / 255
with torch.inference_mode():
    semi, desc, raw_desc = model(image)
    xy, scores, descriptors = decode(semi, desc)
```

`semi` 是检测分数，`desc` 是逐格做过 L2 归一化的描述子，`raw_desc` 是归一化前的描述子。`decode` 从特征图中选出关键点，返回坐标、得分和对应的描述子。

### ONNX

```bash
python export.py --arch mnv4
```

导出目录为 `runs/export/`。默认导出的 `desc` 对应 PyTorch 的 **`raw_desc`**。如需在模型内做 L2 归一化，导出时加上 `--normalize`。

| 张量 | 形状（NCHW） | 含义 |
|---|---|---|
| `image` | 1×1×448×640 | 灰度图，FP32，像素值除以 255 |
| `semi` | 1×65×56×80 | 每个 8×8 区域内 64 个位置的 logits，最后一项为背景 |
| `desc` | 1×256×56×80 | 每个网格位置的 256 维描述子 |

[后处理](detect.py) 对 `semi` 的 65 个通道做 softmax，去掉背景后重排为像素级得分图。对于未归一化的 `desc`，先逐格做 L2 归一化，再在 `(x/8−0.5, y/8−0.5)` 处双线性插值，最后对每个关键点的描述子做一次 L2 归一化。

## 匹配评测

表中数值为「匹配精确率 / 平均正确匹配数」。

| HPatches 子集 | SuperPoint（原版） | MobilePoint-MNv3 | MobilePoint-MNv4 |
|---|---:|---:|---:|
| 光照变化，275 对 | 76.20% / 242.77 | 78.82% / 253.01 | **79.05% / 253.10** |
| 视角变化，275 对 | **75.12% / 205.05** | 72.51% / 195.05 | 74.77% / 204.33 |

[评测脚本](val.py) 对每张图独立提取特征。非极大值抑制半径为 4 像素，去掉边缘 4 像素后保留得分最高的 500 个点，不另设分数阈值。

用余弦相似度匹配描述子，只保留互为最近邻的点对。匹配完成后，用真值单应矩阵计算正向投影误差，误差不超过 3 像素即为正确匹配。精确率按所有匹配汇总计算；平均正确匹配数包含匹配失败的图像对。

[HPatches](https://github.com/hpatches/hpatches-dataset) 的 116 个场景中，5 个与 Oxford 重合，另有 `i_table` 与 `i_objects` 重复。评测排除这 5 个场景及 `i_table`。可用以下命令复测 MobilePoint：

```bash
python val.py --weights models/MobilePoint-MNv4/mobilepoint_mnv4_1x1x448x640.pt --dataset hpatches --data /path/to/hpatches-sequences-release --output runs/hpatches.json
python val.py --weights models/MobilePoint-MNv4/mobilepoint_mnv4_1x1x448x640.onnx --dataset oxford --data /path/to/oxford
```

## 微调

`train.py` 从已发布的权重开始微调。配置文件记录了各阶段的超参数，脚本只执行最后一个阶段：[MNv3 的 `pinpoint`](data/hyps/hyp.mnv3.yaml) 或 [MNv4 的 `refine`](data/hyps/hyp.mnv4.yaml)。

MNv4 默认使用仓库中的 MNv3 作为教师模型。只需一个包含 JPG 或 PNG 图像的目录，就能在 CPU 上试跑一步：

```bash
python train.py --arch mnv4 --data /path/to/images --steps 1 --batch-size 1 --workers 0 --device cpu --name quick
```

微调 MNv3 需要另行准备 [rpautrat/SuperPoint](https://github.com/rpautrat/SuperPoint) 社区实现及 `weights/superpoint_v6_from_tf.pth`。`--teacher` 指向该项目的根目录。这个教师模型与表中的原版 SuperPoint 不同。

```bash
python train.py --arch mnv4 --data /path/to/train2014 --val /path/to/val2017 --device cuda --name mnv4
python train.py --arch mnv3 --data /path/to/train2014 --val /path/to/val2017 --teacher /path/to/SuperPoint --device cuda --name mnv3
```

训练集与验证集不能重叠。MNv3 至少需要 192 张验证图，MNv4 至少需要 448 张。`steps: 0` 表示根据验证成绩自动早停；如果不提供验证集，须指定正数 `--steps`。

权重保存在 `runs/train/<name>/weights/`。`last.pt` 包含 EMA 权重和优化器状态，启用验证后还会保存 `best.pt`。中断后用原配置加 `--resume` 继续训练，不要同时传入 `--weights`。恢复时会重新打乱图像顺序。

## 参考与许可

- 网络结构：[SuperPoint](https://arxiv.org/abs/1712.07629)、[MobileNetV3](https://arxiv.org/abs/1905.02244)、[MobileNetV4](https://arxiv.org/abs/2404.10518)
- 主干初始化：[torchvision](https://github.com/pytorch/vision)、[timm](https://github.com/huggingface/pytorch-image-models)；训练图像：[COCO](https://cocodataset.org/)

项目代码采用 [MIT 许可证](LICENSE)。第三方模型和数据集遵循各自的许可条款。
