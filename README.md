# MobilePoint

**简体中文** · [English](README.en.md)

MobilePoint 是基于 MobileNet 的轻量级局部特征提取网络。它从**单张灰度图**中检测关键点，并为每个点生成一个 **256 维描述子**。

![MNv4 在摄影师、相机和三脚架上检测到关键点。右侧放大了相机边缘的一个点，并显示它的描述子。](data/images/keypoints.png)

MNv4 检出了 500 个关键点，左图只圈出 36 个。<br>
右图放大了相机边缘的点 **(405, 151)**。下方的 256 个色块就是它的描述子，每格对应一个数值。

[提取关键点](#提取关键点) · [下载模型](#模型与权重) · [查看匹配效果](#匹配示例) · [微调](#微调)

## 提取关键点

使用 Python 3.10 或更高版本。按 [PyTorch 安装指南](https://pytorch.org/get-started/locally/) 安装匹配的 `torch` 和 `torchvision`，在仓库根目录运行：

```bash
python -m pip install -r requirements.txt
python detect.py --weights models/MobilePoint-MNv4/mobilepoint_mnv4_1x1x448x640.onnx --source data/images/camera.png --output runs/detect
```

打开 `runs/detect/camera.png` 查看全部关键点。要用自己的照片，把 `--source` 后的路径换掉即可。

![左边是输入的灰度照片，右边是关键点得分热图。相机和三脚架轮廓处有许多亮点，天空和草地大部分区域较暗。](data/images/scores.png)

右图越亮，关键点得分越高。为了看清细节，图中放大了亮点，未改变模型得分。

<details>
<summary>读取坐标、得分和描述子</summary>

```python
import numpy as np

with np.load('runs/detect/camera.npz') as f:
    xy = f['points_xy']             # (N, 2)
    scores = f['scores']            # (N,)
    descriptors = f['descriptors']  # (N, 256)
    xy_original = (xy + 0.5) * f['original_size_wh'] / f['image_size_wh'] - 0.5
```

`xy` 是 640×448 图像上的像素坐标。`xy_original` 是原图坐标，换算公式仅适用于直接缩放的情况。

</details>

## 模型与权重

`detect.py` 可直接使用 PyTorch 或 ONNX。下表是三款模型在同一批 HPatches 图像上的 PyTorch FP32 结果，共 110 个场景、550 对图像。

| 模型 | 参数量 | 匹配精确率 | 每对平均正确匹配数 | 下载 |
|---|---:|---:|---:|---|
| SuperPoint（原版） | 1,300,865 | 75.70% | 223.91 | [官方仓库](https://github.com/magicleap/SuperPointPretrainedNetwork) |
| MobilePoint-MNv3 | **779,873** | 75.94% | 224.03 | [PyTorch](models/MobilePoint-MNv3/mobilepoint_mnv3_1x1x448x640.pt) · [ONNX](models/MobilePoint-MNv3/mobilepoint_mnv3_1x1x448x640.onnx) · [BIN](models/MobilePoint-MNv3/mobilepoint_mnv3_1x1x448x640.bin) |
| MobilePoint-MNv4 | 923,353 | **77.08%** | **228.72** | [PyTorch](models/MobilePoint-MNv4/mobilepoint_mnv4_1x1x448x640.pt) · [ONNX](models/MobilePoint-MNv4/mobilepoint_mnv4_1x1x448x640.onnx) · [BIN](models/MobilePoint-MNv4/mobilepoint_mnv4_1x1x448x640.bin) |

SuperPoint 使用官方权重 `superpoint_v1.pth` 复测。仓库只提供 MobilePoint 权重。

## 匹配示例

右图由左图做透视变换得到。MNv4 分别提取两张图的特征，再由[评测脚本](val.py)匹配描述子。

![两幅图中有七条实线连接相同位置。唯一的虚线从左图的背景连到右图摄影师的头发，是一次错配。](data/images/matches.png)

**● 实线**：匹配正确。**× 虚线**：匹配错误。<br>
这对图像有 386 个匹配，其中 354 个正确。图中只画了 8 个，示例不计入 HPatches 成绩。

### HPatches 分组结果

每格为「匹配精确率 / 平均正确匹配数」。

| 场景 | SuperPoint（原版） | MobilePoint-MNv3 | MobilePoint-MNv4 |
|---|---:|---:|---:|
| 光照变化，275 对 | 76.20% / 242.77 | 78.82% / 253.01 | **79.05% / 253.10** |
| 视角变化，275 对 | **75.12% / 205.05** | 72.51% / 195.05 | 74.77% / 204.33 |

<details>
<summary>评测方法和复测命令</summary>

每张图缩放到 640×448。非极大值抑制半径为 4 像素，去掉边缘 4 像素后，按得分最多保留 500 个点，不另设分数阈值。

用余弦相似度匹配描述子，只保留互为最近邻的点对。匹配完成后，用真值单应矩阵计算正向投影误差，误差不超过 3 像素即为正确匹配。

精确率按所有匹配汇总计算。平均正确匹配数包含匹配失败的图像对。

[HPatches](https://github.com/hpatches/hpatches-dataset) 原有 116 个场景。评测排除了与 Oxford 重合的 5 个场景，以及和 `i_objects` 重复的 `i_table`。

```bash
python val.py --weights models/MobilePoint-MNv4/mobilepoint_mnv4_1x1x448x640.pt --dataset hpatches --data /path/to/hpatches-sequences-release --output runs/hpatches.json
python val.py --weights models/MobilePoint-MNv4/mobilepoint_mnv4_1x1x448x640.onnx --dataset oxford --data /path/to/oxford
```

</details>

## 模型接口

MobilePoint 沿用 SuperPoint 的双头结构。主干网络输出的特征图宽高是输入的 1/8，经 128 通道卷积后分别送入关键点检测头和描述子头。

- [MNv3](models/mobilepoint_mnv3.py)：MobileNetV3-Large 前 7 个特征模块，输出 40 通道。
- [MNv4](models/mobilepoint_mnv4.py)：MobileNetV4-Conv-Large 的前段，输出 96 通道。

<details>
<summary>用 PyTorch 提取单张图像的特征</summary>

```python
import torch
from detect import decode, read_image
from models import create_model, model_path

arch = 'mnv4'  # 'mnv3' / 'mnv4'
model = create_model(arch, weights=model_path(arch)).eval()
gray, _ = read_image('data/images/camera.png')
image = torch.from_numpy(gray)[None, None].float() / 255
with torch.inference_mode():
    semi, desc, raw_desc = model(image)
    xy, scores, descriptors = decode(semi, desc)
```

`semi` 是检测分数，`desc` 是逐格做过 L2 归一化的描述子，`raw_desc` 是归一化前的描述子。`decode` 从特征图中选出关键点，返回坐标、得分和对应的描述子。

</details>

<details>
<summary>导出 ONNX，查看输入输出和后处理</summary>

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

</details>

## 微调

`train.py` 只执行最后一个微调阶段。各阶段的参数见 [MNv3 配置](data/hyps/hyp.mnv3.yaml) 和 [MNv4 配置](data/hyps/hyp.mnv4.yaml)。

<details>
<summary>准备训练图像、选择教师模型和恢复训练</summary>

MNv4 的 `refine` 阶段默认用仓库中的 MNv3 作为教师模型。用一个包含 JPG 或 PNG 图像的目录，在 CPU 上试跑一步：

```bash
python train.py --arch mnv4 --data /path/to/images --steps 1 --batch-size 1 --workers 0 --device cpu --name quick
```

MNv3 的 `pinpoint` 阶段需要 [rpautrat/SuperPoint](https://github.com/rpautrat/SuperPoint) 社区实现及 `weights/superpoint_v6_from_tf.pth`。`--teacher` 指向该项目的根目录。这个教师模型与表中的原版 SuperPoint 不同。

```bash
python train.py --arch mnv4 --data /path/to/train2014 --val /path/to/val2017 --device cuda --name mnv4
python train.py --arch mnv3 --data /path/to/train2014 --val /path/to/val2017 --teacher /path/to/SuperPoint --device cuda --name mnv3
```

训练集与验证集不能重叠。MNv3 至少需要 192 张验证图，MNv4 至少需要 448 张。`steps: 0` 表示根据验证成绩自动早停；如果不提供验证集，须指定正数 `--steps`。

权重保存在 `runs/train/<name>/weights/`。`last.pt` 包含 EMA 权重和优化器状态，启用验证后还会保存 `best.pt`。中断后用原配置加 `--resume` 继续训练，不要同时传入 `--weights`。恢复时会重新打乱图像顺序。

</details>

## 参考与许可

- 网络结构：[SuperPoint](https://arxiv.org/abs/1712.07629)、[MobileNetV3](https://arxiv.org/abs/1905.02244)、[MobileNetV4](https://arxiv.org/abs/2404.10518)
- 主干初始化：[torchvision](https://github.com/pytorch/vision)、[timm](https://github.com/huggingface/pytorch-image-models)；训练图像：[COCO](https://cocodataset.org/)
- [示例照片](data/images/camera.png)：Lav Varshney，[scikit-image `camera`](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.camera)，[CC0](https://creativecommons.org/publicdomain/zero/1.0/)，已裁剪。

项目代码采用 [MIT 许可证](LICENSE)。第三方模型和数据集遵循各自的许可条款。
