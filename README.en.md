# MobilePoint

[简体中文](README.md) · **English**

MobilePoint is a lightweight local feature extractor built on MobileNet. It uses SuperPoint’s two-head architecture to detect keypoints and compute 256-dimensional descriptors from a single grayscale image.

## Models and downloads

We evaluated all three models in PyTorch FP32 on the same 550 image pairs from 110 HPatches scenes. Each model processes one 640×448 image at a time. The evaluation script keeps up to 500 keypoints per image and matches descriptors across each pair using mutual nearest neighbors.

| Model | Parameters | Match precision | Correct matches per pair | Downloads |
|---|---:|---:|---:|---|
| SuperPoint (original) | 1,300,865 | 75.70% | 223.91 | [Official repository](https://github.com/magicleap/SuperPointPretrainedNetwork) |
| MobilePoint-MNv3 | **779,873** | 75.94% | 224.03 | [PyTorch](models/MobilePoint-MNv3/mobilepoint_mnv3_1x1x448x640.pt) · [ONNX](models/MobilePoint-MNv3/mobilepoint_mnv3_1x1x448x640.onnx) · [X5 BIN](models/MobilePoint-MNv3/mobilepoint_mnv3_1x1x448x640.bin) |
| MobilePoint-MNv4 | 923,353 | **77.08%** | **228.72** | [PyTorch](models/MobilePoint-MNv4/mobilepoint_mnv4_1x1x448x640.pt) · [ONNX](models/MobilePoint-MNv4/mobilepoint_mnv4_1x1x448x640.onnx) · [X5 BIN](models/MobilePoint-MNv4/mobilepoint_mnv4_1x1x448x640.bin) |

**MNv3 has the fewest parameters. MNv4 has the highest overall match precision.** Compared with the original SuperPoint, MNv4 uses 29% fewer parameters and finds 4.81 more correct matches per pair on average. SuperPoint still has a slight edge on the viewpoint subset.

The SuperPoint results are our measurements with the official `superpoint_v1.pth` checkpoint, not numbers from the paper. We do not redistribute those weights. The X5 quantization results are reported separately below.

## Quick start

Use Python 3.10 or later. Follow the [PyTorch installation guide](https://pytorch.org/get-started/locally/) to install compatible versions of `torch` and `torchvision`. From the repository root, run:

```bash
python -m pip install -r requirements.txt
python detect.py --weights models/MobilePoint-MNv4/mobilepoint_mnv4_1x1x448x640.onnx --source photo.jpg --output runs/detect
```

Replace `photo.jpg` with your image. The script writes two files to `runs/detect/`:

- `photo.png` shows the detected keypoints.
- `photo.npz` contains `points_xy`, `scores`, `descriptors`, the resized image dimensions `image_size_wh` and the original dimensions `original_size_wh`.

For PyTorch inference, pass the matching `.pt` file to `--weights`. The `.bin` files are for the RDK X5 and cannot be run by this script.

Keypoint coordinates refer to the **640×448** input image. If resizing was the only geometric transformation, map them back to the original image as follows. Account separately for any cropping, padding or lens correction.

```text
x0 = (x + 0.5) * original_width  / 640 - 0.5
y0 = (y + 0.5) * original_height / 448 - 0.5
```

## Load a PyTorch model

```python
import torch
from models import create_model, model_path

arch = 'mnv4'
model = create_model(arch, weights=model_path(arch)).eval()
with torch.inference_mode():
    semi, desc, raw_desc = model(torch.rand(1, 1, 448, 640))
```

Set `arch` to `'mnv3'` to switch models. `create_model` loads local weights without downloading anything. Each `.pt` file contains only the `state_dict` of the selected exponential moving average (EMA) model.

[MNv3](models/mobilepoint_mnv3.py) uses the first seven feature blocks of MobileNetV3-Large and produces 40 channels. [MNv4](models/mobilepoint_mnv4.py) uses the early stages of MobileNetV4-Conv-Large and produces 96 channels. Both backbones produce feature maps at 1/8 of the input resolution. A 128-channel convolution feeds the two heads.

The PyTorch model returns `semi` (detection logits), `desc` (descriptors normalized at each grid cell) and `raw_desc` (descriptors before normalization).

### Export to ONNX

```bash
python export.py --arch mnv4
```

The exporter writes a fixed-shape FP32 model to `runs/export/` and refuses to overwrite existing files. It exports two outputs and leaves per-cell L2 normalization to postprocessing by default. Use `--normalize` to include that step in the graph.

This command does not build X5 binaries. The bundled MNv3 ONNX uses equivalent channel rescaling for quantization, so a fresh export may differ from the bundled graph.

## Deployment interface

| Tensor | Shape (NCHW) | Bundled ONNX | X5 BIN |
|---|---|---|---|
| `image` | 1×1×448×640 | FP32, grayscale / 255 | S8, quantized with the input scale |
| `semi` | 1×65×56×80 | FP32 logits, background last | INT32, dequantize per channel |
| `desc` | 1×256×56×80 | FP32, unnormalized | INT32, dequantize per channel before L2 normalization |

Convert to grayscale and resize to 640×448 with `INTER_AREA`. **Divide by 255 only once.** Both X5 binaries use an input `scale` of `0.007874015718698502` and a zero point of 0.

```text
q = clip(round((gray / 255) / scale), -128, 127)
```

Grayscale values 0 and 255 map to 0 and 127. Do not use `gray - 128`. Query the runtime for tensor names, shapes, memory strides and per-channel scales. Do not assume a fixed output order.

After dequantization, follow the postprocessing in [detect.py](detect.py):

- `semi`: apply softmax over all 65 classes, discard the background class, then rearrange the other 64 scores into an 8×8 pixel block.
- `desc`: L2-normalize each 256-dimensional grid vector, sample bilinearly at `(x/8−0.5, y/8−0.5)`, then L2-normalize the descriptor at each keypoint.

### X5 quantization simulation

Both mixed-precision models used the same 32 grayscale calibration images. We compared the floating-point and quantized graphs on 40 Oxford image pairs. **These are x86 simulations, not on-device accuracy measurements.** We also used the Oxford pairs to select the quantization configuration.

| Model | FP32 | Quantized simulation | Mean descriptor cosine similarity |
|---|---:|---:|---:|
| MobilePoint-MNv3 | 70.24% / 209.38 | 69.83% / 202.33 | 0.9460 |
| MobilePoint-MNv4 | 72.27% / 217.60 | **71.61% / 214.95** | 0.9968 |

Both middle columns report **match precision / correct matches per pair**. The last column compares floating-point and quantized descriptors at the same keypoints detected by the floating-point model.

Read the model name from the runtime. The MNv3 binary was renamed on disk, but its internal name remains `mobilepoint_1x1x448x640`. MNv4 uses `mobilepoint_mnv4_1x1x448x640`.

## Matching benchmarks

The two HPatches subsets show how the models handle different types of change. Each cell reports **match precision / correct matches per pair**.

| Subset | SuperPoint (original) | MobilePoint-MNv3 | MobilePoint-MNv4 |
|---|---:|---:|---:|
| Illumination, 275 pairs | 76.20% / 242.77 | 78.82% / 253.01 | **79.05% / 253.10** |
| Viewpoint, 275 pairs | **75.12% / 205.05** | 72.51% / 195.05 | 74.77% / 204.33 |

### Evaluate MobilePoint

Provide the [HPatches image sequences](https://github.com/hpatches/hpatches-dataset) or the Oxford affine dataset and replace the paths below. The repository does not include the datasets. These commands evaluate MobilePoint only; they do not download or run the original SuperPoint.

```bash
python val.py --weights models/MobilePoint-MNv4/mobilepoint_mnv4_1x1x448x640.pt --dataset hpatches --data /path/to/hpatches-sequences-release --output runs/hpatches.json
python val.py --weights models/MobilePoint-MNv4/mobilepoint_mnv4_1x1x448x640.onnx --dataset oxford --data /path/to/oxford
```

### What counts as a correct match?

1. Detect keypoints independently in each image. Apply non-maximum suppression with a 4-pixel radius, discard a 4-pixel border and keep up to 500 points without an additional score threshold.
2. Match descriptors by cosine similarity. Keep mutual nearest neighbors without a ratio test.
3. Only after matching, project the point in the first image into the second using the ground-truth homography. A match is correct when the projected point is within 3 pixels of its partner.

**Match precision** is the total number of correct matches divided by the total number of matches. **Correct matches per pair** divides the same numerator by the number of image pairs, including pairs with no correct matches.

Of the 116 HPatches scenes, we excluded five that overlap with Oxford and one duplicate, `i_table`. See the [scene list](val.py). Floating-point rounding and tie-breaking can cause small differences between inference backends. The two MobilePoint variants also use different training procedures, so the comparison does not isolate the effect of the backbone.

## Fine-tuning

The [MNv3 configuration](data/hyps/hyp.mnv3.yaml) and [MNv4 configuration](data/hyps/hyp.mnv4.yaml) record each stage's hyperparameters and selected checkpoint step. `train.py` starts from existing weights and runs only the final fine-tuning stage. It does not repeat synthetic pretraining, pseudo-label generation or earlier ablations.

For a one-step CPU check, point `--data` to a directory containing one or more JPG or PNG images:

```bash
python train.py --arch mnv4 --data /path/to/images --steps 1 --batch-size 1 --workers 0 --device cpu --name quick
```

For longer runs, keep training and validation images separate. MNv3 requires at least 192 validation images and MNv4 requires at least 448.

```bash
python train.py --arch mnv4 --data /path/to/train2014 --val /path/to/val2017 --device cuda --name mnv4
python train.py --arch mnv3 --data /path/to/train2014 --val /path/to/val2017 --teacher /path/to/SuperPoint --device cuda --name mnv3
```

- **MNv4** uses the bundled MNv3 model as a frozen teacher by default.
- **MNv3** uses the [rpautrat/SuperPoint](https://github.com/rpautrat/SuperPoint) community implementation, not the original SuperPoint baseline in the table. Obtain a trusted checkout and `weights/superpoint_v6_from_tf.pth` under the applicable license. Pass the checkout root to `--teacher`.

With `steps: 0`, training stops when validation performance plateaus. Without a validation set, specify a positive `--steps` value.

Checkpoints go to `runs/train/<name>/weights/`. `last.pt` includes EMA weights and optimizer state. Training with validation also saves `best.pt`. To resume an interrupted run, reuse the same settings and add `--resume` without `--weights`. The image order is reshuffled on resume. See `python train.py --help` for all options.

## References and license

MobilePoint uses [PyTorch / torchvision](https://github.com/pytorch/vision) and builds on [MobileNetV3](https://arxiv.org/abs/1905.02244), [MobileNetV4](https://arxiv.org/abs/2404.10518) and [SuperPoint](https://arxiv.org/abs/1712.07629). We initialized the MNv4 backbone with [timm](https://github.com/huggingface/pytorch-image-models) for synthetic pretraining and used images from [COCO](https://cocodataset.org/). The directory layout follows [YOLOv5 v7.0](https://github.com/ultralytics/yolov5/tree/v7.0) without importing its model or training code. Third-party models, datasets and tools retain their own license terms.

The project code is available under the [MIT License](LICENSE).
