# MobilePoint

[简体中文](README.md) · **English**

MobilePoint is a lightweight local feature extractor. It pairs a MobileNet backbone with SuperPoint-style detection and descriptor heads to extract keypoints and 256-dimensional descriptors from a single grayscale image.

## Models and weights

We evaluated all three models in PyTorch FP32 on the same 550 image pairs from 110 HPatches scenes, using 640×448 images and up to 500 keypoints per image.

| Model | Parameters | Match precision | Correct matches per pair | Downloads |
|---|---:|---:|---:|---|
| SuperPoint (original) | 1,300,865 | 75.70% | 223.91 | [Official repository](https://github.com/magicleap/SuperPointPretrainedNetwork) |
| MobilePoint-MNv3 | **779,873** | 75.94% | 224.03 | [PyTorch](models/MobilePoint-MNv3/mobilepoint_mnv3_1x1x448x640.pt) · [ONNX](models/MobilePoint-MNv3/mobilepoint_mnv3_1x1x448x640.onnx) · [BIN](models/MobilePoint-MNv3/mobilepoint_mnv3_1x1x448x640.bin) |
| MobilePoint-MNv4 | 923,353 | **77.08%** | **228.72** | [PyTorch](models/MobilePoint-MNv4/mobilepoint_mnv4_1x1x448x640.pt) · [ONNX](models/MobilePoint-MNv4/mobilepoint_mnv4_1x1x448x640.onnx) · [BIN](models/MobilePoint-MNv4/mobilepoint_mnv4_1x1x448x640.bin) |

We measured the SuperPoint baseline with the official `superpoint_v1.pth` checkpoint. Only MobilePoint weights are included here.

## Extract keypoints

Use Python 3.10 or later. Install compatible versions of `torch` and `torchvision` using the [PyTorch installation guide](https://pytorch.org/get-started/locally/), then run these commands from the repository root:

```bash
python -m pip install -r requirements.txt
python detect.py --weights models/MobilePoint-MNv4/mobilepoint_mnv4_1x1x448x640.onnx --source photo.jpg --output runs/detect
```

`detect.py` accepts `.pt` and `.onnx` files. The command draws keypoints on `runs/detect/photo.png` and saves the features to `runs/detect/photo.npz`.

```python
import numpy as np

with np.load('runs/detect/photo.npz') as f:
    xy = f['points_xy']             # (N, 2)
    scores = f['scores']            # (N,)
    descriptors = f['descriptors']  # (N, 256)
    xy_original = (xy + 0.5) * f['original_size_wh'] / f['image_size_wh'] - 0.5
```

`xy` contains pixel coordinates in the 640×448 image. The mapping to `xy_original` assumes resizing was the only geometric transformation.

## Model API

[MNv3](models/mobilepoint_mnv3.py) uses the first seven feature blocks of MobileNetV3-Large and produces 40 channels. [MNv4](models/mobilepoint_mnv4.py) takes 96 channels from the stride-8 stage of MobileNetV4-Conv-Large. Both models project these features to 128 channels before the detection and descriptor heads.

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

The network returns dense maps: `semi` contains detection logits, `desc` contains L2-normalized descriptors at each grid cell, and `raw_desc` contains the descriptors before normalization. `decode` selects keypoints and returns their coordinates, scores and descriptors.

### ONNX

```bash
python export.py --arch mnv4
```

The exporter writes to `runs/export/`. By default, the ONNX output `desc` corresponds to PyTorch’s **`raw_desc`**. Pass `--normalize` to include per-cell L2 normalization in the graph.

| Tensor | Shape (NCHW) | Contents |
|---|---|---|
| `image` | 1×1×448×640 | FP32 grayscale, pixel values divided by 255 |
| `semi` | 1×65×56×80 | Logits for 64 positions in each 8×8 patch and one background class |
| `desc` | 1×256×56×80 | One 256-dimensional descriptor per grid cell |

[Postprocessing](detect.py) applies softmax across the 65 channels of `semi`, drops the background class and rearranges the scores into a full-resolution heatmap. For raw descriptors, L2-normalize each grid vector before bilinear sampling at `(x/8−0.5, y/8−0.5)`. L2-normalize the sampled descriptor at each keypoint.

## Matching benchmarks

Each cell reports match precision and the average number of correct matches per image pair.

| HPatches subset | SuperPoint (original) | MobilePoint-MNv3 | MobilePoint-MNv4 |
|---|---:|---:|---:|
| Illumination, 275 pairs | 76.20% / 242.77 | 78.82% / 253.01 | **79.05% / 253.10** |
| Viewpoint, 275 pairs | **75.12% / 205.05** | 72.51% / 195.05 | 74.77% / 204.33 |

[Evaluation](val.py) extracts features independently from each image. We apply non-maximum suppression with a 4-pixel radius, discard a 4-pixel border and keep up to 500 points by score, without a score threshold.

We match descriptors by mutual nearest neighbors using cosine similarity. A match is correct if the forward reprojection error under the ground-truth homography is at most 3 pixels. Precision is the fraction of all matches that are correct. The per-pair average includes pairs with no correct matches.

Of the 116 [HPatches](https://github.com/hpatches/hpatches-dataset) scenes, we exclude five that overlap with Oxford and `i_table`, a duplicate of `i_objects`. To evaluate MobilePoint on either dataset:

```bash
python val.py --weights models/MobilePoint-MNv4/mobilepoint_mnv4_1x1x448x640.pt --dataset hpatches --data /path/to/hpatches-sequences-release --output runs/hpatches.json
python val.py --weights models/MobilePoint-MNv4/mobilepoint_mnv4_1x1x448x640.onnx --dataset oxford --data /path/to/oxford
```

## Fine-tuning

`train.py` fine-tunes the released weights. The configuration files record all training stages, but the script runs only the last one: [`pinpoint` for MNv3](data/hyps/hyp.mnv3.yaml) or [`refine` for MNv4](data/hyps/hyp.mnv4.yaml).

MNv4 uses the bundled MNv3 as its frozen teacher. To try one CPU training step, point `--data` to a directory containing JPG or PNG images:

```bash
python train.py --arch mnv4 --data /path/to/images --steps 1 --batch-size 1 --workers 0 --device cpu --name quick
```

MNv3 requires a separate checkout of [rpautrat/SuperPoint](https://github.com/rpautrat/SuperPoint) with `weights/superpoint_v6_from_tf.pth`. Pass the checkout root to `--teacher`. This community implementation differs from the original SuperPoint baseline above.

```bash
python train.py --arch mnv4 --data /path/to/train2014 --val /path/to/val2017 --device cuda --name mnv4
python train.py --arch mnv3 --data /path/to/train2014 --val /path/to/val2017 --teacher /path/to/SuperPoint --device cuda --name mnv3
```

Keep training and validation images separate. Validation requires at least 192 images for MNv3 or 448 for MNv4. With `steps: 0`, training stops when validation performance plateaus. Without a validation set, pass a positive `--steps` value.

Checkpoints go to `runs/train/<name>/weights/`. `last.pt` includes the EMA weights and optimizer state. Runs with validation also save `best.pt`. To resume an interrupted run, use the same settings with `--resume` and omit `--weights`. The image order is reshuffled on resume.

## References and license

- Architecture: [SuperPoint](https://arxiv.org/abs/1712.07629), [MobileNetV3](https://arxiv.org/abs/1905.02244), [MobileNetV4](https://arxiv.org/abs/2404.10518)
- Backbone initialization: [torchvision](https://github.com/pytorch/vision), [timm](https://github.com/huggingface/pytorch-image-models). Training images: [COCO](https://cocodataset.org/).

The project code is available under the [MIT License](LICENSE). Third-party models and datasets retain their own license terms.
