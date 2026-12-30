# MobilePoint

A feature point extraction network based on the SuperPoint concept, using MobileNet as the backbone, with an optimized training strategy.

MobilePoint 从一张灰度图中提取关键点和 256 维局部描述子。两版共享同一套输入、后处理和评测代码。**优先选 MobilePoint-MNv4 做匹配，MNv3 用于已有系统复现与对照。**

| 模型 | 参数量 | HPatches 精确率 | 正确匹配 / 对 | 文件 |
|---|---:|---:|---:|---|
| MobilePoint-MNv3 | 779,873 | 75.94% | 224.03 | [PyTorch](models/MobilePoint-MNv3/mobilepoint_mnv3_1x1x448x640.pt) · [ONNX](models/MobilePoint-MNv3/mobilepoint_mnv3_1x1x448x640.onnx) · [X5 BIN](models/MobilePoint-MNv3/mobilepoint_mnv3_1x1x448x640.bin) |
| MobilePoint-MNv4 | 923,353 | **77.08%** | **228.72** | [PyTorch](models/MobilePoint-MNv4/mobilepoint_mnv4_1x1x448x640.pt) · [ONNX](models/MobilePoint-MNv4/mobilepoint_mnv4_1x1x448x640.onnx) · [X5 BIN](models/MobilePoint-MNv4/mobilepoint_mnv4_1x1x448x640.bin) |

上表为 PyTorch FP32，在固定的 110 个 HPatches 场景、550 对图像上评测。不是 X5 运行结果。主干和训练配方都不同，不能把差异全部归因于网络结构。

## 先跑一张图

使用 Python 3.10 或更新版本。请先根据 [PyTorch 安装说明](https://pytorch.org/get-started/locally/) 选择相互兼容的 `torch` 和 `torchvision`，再在仓库根目录运行：

```bash
python -m pip install -r requirements.txt
python detect.py --weights models/MobilePoint-MNv4/mobilepoint_mnv4_1x1x448x640.onnx --source photo.jpg --output runs/detect
```

将 `photo.jpg` 换成自己的图片。输出 `photo.png` 和 `photo.npz`。后者包含 `points_xy`、`scores`、`descriptors`、`image_size_wh` 和 `original_size_wh`。把 `--weights` 改为同名 `.pt` 即可使用 PyTorch。脚本不在电脑上执行 X5 的 `.bin`。

坐标基于 **640×448** 输入图。要还原到原图，使用 `x0=(x+0.5)*原宽/640-0.5`、`y0=(y+0.5)*原高/448-0.5`。实际相机若有裁剪、补边或畸变校正，需要另行应用相应变换。

## 使用原始 PyTorch 网络

```python
import torch
from models import create_model, model_path

arch = 'mnv4'  # 或 'mnv3'
model = create_model(arch, weights=model_path(arch)).eval()
with torch.inference_mode():
    semi, desc, raw_desc = model(torch.rand(1, 1, 448, 640))
```

- [MNv3](models/mobilepoint_mnv3.py) 使用 MobileNetV3-Large 前 7 个特征模块，输出 40 通道；[MNv4](models/mobilepoint_mnv4.py) 使用 MobileNetV4-Conv-Large 到步长 8 的有效前段，输出 96 通道。两者都接 128 通道适配层和双头。
- `.pt` 仅保存 `state_dict`，与训练选出的 EMA 权重逐张量一致。`create_model` 不自动下载模型。原始 PyTorch 接口返回检测 logits、逐格 L2 归一化描述子、未归一化描述子。
- `python export.py --arch mnv4` 导出固定尺寸的双输出 ONNX，默认写入 `runs/export/`，不会覆盖已有文件。`--normalize` 可显式保留网格 L2。导出的是浮点网络，不会生成 X5 BIN。MNv3 随包的部署图在编译前做过等价通道均衡；重新导出的计算图不要求字节相同。

## 部署接口

| 张量 | 形状 NCHW | 随包 ONNX | X5 BIN |
|---|---|---|---|
| `image` | 1×1×448×640 | FP32，灰度 / 255 | S8，按输入 scale 量化 |
| `semi` | 1×65×56×80 | FP32 logits，最后一类为背景 | INT32，逐通道反量化 |
| `desc` | 1×256×56×80 | FP32，未归一化 | INT32，逐通道反量化后做 L2 |

输入先转灰度，再以 `INTER_AREA` 缩至 640×448，除以 255 **一次**。两个交付 BIN 的输入 scale 均为 `0.007874015718698502`，零点为 0。按 `q=clip(round((gray/255)/scale),-128,127)` 转为有符号 8 位，灰度 0 和 255 对应 0 和 127。不要使用 `gray-128`。部署时按模型实际名称、形状和对齐步长识别输出，不依赖输出顺序；各通道的反量化 scale 从运行时张量属性获取。

`semi` 先对全部 65 类做 softmax，去掉背景后按 8×8 重排。`desc` **先在每个网格单元沿 256 维做 L2，再在 `(x/8−0.5, y/8−0.5)` 采样，最后对每个点再做 L2**。这些操作已包含在 [推理示例](detect.py) 中。

### X5 量化精度

以下是编译时配套量化图在 x86 上的模拟结果，不是板端 BIN 实测。使用同一批 32 张灰度校准图，两版均为混合精度；Oxford 40 对用于方案对比，不作为盲测。

| 模型 | Oxford 浮点 | Oxford 量化仿真 | 同一浮点位置的描述子平均余弦 |
|---|---:|---:|---:|
| MobilePoint-MNv3 | 70.24% / 209.38 | 69.83% / 202.33 | 0.9460 |
| MobilePoint-MNv4 | 72.27% / 217.60 | **71.61% / 214.95** | 0.9968 |

每格为精确率 / 每对正确匹配数。MNv3 保留原已验证二进制，仅改文件名，其模型内部标识仍为 `mobilepoint_1x1x448x640`。MNv4 使用 `mobilepoint_mnv4_1x1x448x640`。请从运行时读取模型标识，不要仅凭文件名推导。

## 评测

准备 [HPatches 图像序列](https://github.com/hpatches/hpatches-dataset) 或 Oxford 仿射图像集，将下面的目录改为本机路径。仓库不包含原始数据。

```bash
python val.py --weights models/MobilePoint-MNv4/mobilepoint_mnv4_1x1x448x640.pt --dataset hpatches --data /path/to/hpatches-sequences-release --output runs/hpatches.json
python val.py --weights models/MobilePoint-MNv4/mobilepoint_mnv4_1x1x448x640.onnx --dataset oxford --data /path/to/oxford
```

每图取最多 500 个局部极大值，NMS 半径 4，边缘去 4 像素，不再设分数阈值。按余弦双向最近邻配对，正向投影误差 ≤3 像素计为正确；真值不参与选点和匹配。精确率是总正确数除以总匹配数，平均正确数计入所有失败图对。HPatches 排除与 Oxford 重合的 5 组及内部重复的 `i_table`，详见 [评测清单](val.py)。浮点后端的舍入与并列点排序可能造成个别图对计数差异。

| HPatches 子集 | MNv3 | MNv4 |
|---|---:|---:|
| 光照变化，275 对 | 78.82% / 253.01 | 79.05% / 253.10 |
| 视角变化，275 对 | 72.51% / 195.05 | **74.77% / 204.33** |

## 微调

[MNv3 配方](data/hyps/hyp.mnv3.yaml) 和 [MNv4 配方](data/hyps/hyp.mnv4.yaml) 保留各阶段的实际训练选项与选中步数。`train.py` 从发布权重继续**末阶段图对微调**，不等同于复跑前序合成预训练、伪标签生成和全部消融实验。`steps: 0` 代表按验证平台期停止，不是零步训练。

```bash
# 最小验证：使用目录内的一张或多张 JPG/PNG，执行一次参数更新
python train.py --arch mnv4 --data /path/to/images --steps 1 --batch-size 1 --workers 0 --device cpu --name quick

# 使用分开的训练和验证图像目录
python train.py --arch mnv4 --data /path/to/train2014 --val /path/to/val2017 --device cuda --name mnv4
python train.py --arch mnv3 --data /path/to/train2014 --val /path/to/val2017 --teacher /path/to/SuperPoint --device cuda --name mnv3
```

MNv4 默认用随包 MNv3 作冻结教师。MNv3 需自行按许可准备可信的 [rpautrat/SuperPoint](https://github.com/rpautrat/SuperPoint) 社区实现及其 `weights/superpoint_v6_from_tf.pth`。数据集和外部教师不随包提供。验证集与训练集不得重合；MNv3 至少需要 192 张验证图，MNv4 至少 448 张。无验证集时须显式指定正数 `--steps`。更多参数见 `python train.py --help`。

训练结果写入 `runs/train/<name>/weights/`。`last.pt` 含 EMA 和优化器状态，启用验证后才保存 `best.pt`。中断后使用相同训练参数并追加 `--resume`，不要同时指定 `--weights`。恢复时重新排列图像顺序。

## 相关工作

本项目使用 [PyTorch / torchvision](https://github.com/pytorch/vision)，参考 [MobileNetV3](https://arxiv.org/abs/1905.02244)、[MobileNetV4](https://arxiv.org/abs/2404.10518) 和 [SuperPoint](https://arxiv.org/abs/1712.07629)。MNv4 合成阶段使用 [timm](https://github.com/huggingface/pytorch-image-models) 主干初始化。训练图像来自 [COCO](https://cocodataset.org/)。目录组织参考 [YOLOv5 v7.0](https://github.com/ultralytics/yolov5/tree/v7.0)，未引入其模型或训练实现。数据、第三方模型及工具链按各自的许可条款使用。

项目代码采用 [MIT 许可证](LICENSE)。
