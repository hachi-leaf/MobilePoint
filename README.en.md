# MobilePoint

[简体中文](README.md) · **English**

MobilePoint is a lightweight local feature extractor built on MobileNet. It detects keypoints in **one grayscale image** and computes a **256-dimensional descriptor** for each point.

![MNv4 detects keypoints on a photographer, a camera and a tripod. The inset magnifies one point on the camera and shows its descriptor.](data/images/keypoints.png)

Circles mark 36 of the 500 keypoints detected by MNv4.<br>
The inset shows the point at **(405, 151)** on the edge of the camera. Each tile below it represents one value in that point’s descriptor.

[Extract keypoints](#extract-keypoints) · [Download models](#models-and-weights) · [See matches](#matching-example) · [Fine-tune](#fine-tuning)

## Extract keypoints

Use Python 3.10 or later. Install compatible versions of `torch` and `torchvision` using the [PyTorch installation guide](https://pytorch.org/get-started/locally/), then run these commands from the repository root:

```bash
python -m pip install -r requirements.txt
python detect.py --weights models/MobilePoint-MNv4/mobilepoint_mnv4_1x1x448x640.onnx --source data/images/camera.png --output runs/detect
```

Open `runs/detect/camera.png` to see all the keypoints. To try your own photo, change `--source`.

![The grayscale input is on the left. On the right, the score map shows bright peaks along the camera and tripod, with few peaks in the sky or grass.](data/images/scores.png)

Brighter pixels indicate higher keypoint scores. We enlarged the peaks for display only.

<details>
<summary>Read coordinates, scores and descriptors</summary>

```python
import numpy as np

with np.load('runs/detect/camera.npz') as f:
    xy = f['points_xy']             # (N, 2)
    scores = f['scores']            # (N,)
    descriptors = f['descriptors']  # (N, 256)
    xy_original = (xy + 0.5) * f['original_size_wh'] / f['image_size_wh'] - 0.5
```

`xy` contains pixel coordinates in the 640×448 image. The mapping to `xy_original` assumes resizing was the only geometric transformation.

</details>

## Models and weights

`detect.py` accepts PyTorch and ONNX files. We evaluated all three models in PyTorch FP32 on the same 550 pairs from 110 HPatches scenes.

| Model | Parameters | Match precision | Correct matches per pair | Downloads |
|---|---:|---:|---:|---|
| SuperPoint (original) | 1,300,865 | 75.70% | 223.91 | [Official repository](https://github.com/magicleap/SuperPointPretrainedNetwork) |
| MobilePoint-MNv3 | **779,873** | 75.94% | 224.03 | [PyTorch](models/MobilePoint-MNv3/mobilepoint_mnv3_1x1x448x640.pt) · [ONNX](models/MobilePoint-MNv3/mobilepoint_mnv3_1x1x448x640.onnx) · [BIN](models/MobilePoint-MNv3/mobilepoint_mnv3_1x1x448x640.bin) |
| MobilePoint-MNv4 | 923,353 | **77.08%** | **228.72** | [PyTorch](models/MobilePoint-MNv4/mobilepoint_mnv4_1x1x448x640.pt) · [ONNX](models/MobilePoint-MNv4/mobilepoint_mnv4_1x1x448x640.onnx) · [BIN](models/MobilePoint-MNv4/mobilepoint_mnv4_1x1x448x640.bin) |

We measured the SuperPoint baseline with the official `superpoint_v1.pth` checkpoint. Only MobilePoint weights are included here.

## Matching example

The right image is a perspective warp of the left one. MNv4 extracts features independently from each image. The [evaluation script](val.py) then matches the descriptors.

![Seven solid lines connect corresponding points. The dashed line incorrectly links the background on the left to the photographer’s hair on the right.](data/images/matches.png)

**● Solid line:** correct match. **× Dashed line:** incorrect match.<br>
Of 386 matches, 354 were correct. The figure shows just 8 of them. This example is separate from the HPatches benchmark.

### HPatches results by subset

Each cell reports match precision and the average number of correct matches per image pair.

| Subset | SuperPoint (original) | MobilePoint-MNv3 | MobilePoint-MNv4 |
|---|---:|---:|---:|
| Illumination, 275 pairs | 76.20% / 242.77 | 78.82% / 253.01 | **79.05% / 253.10** |
| Viewpoint, 275 pairs | **75.12% / 205.05** | 72.51% / 195.05 | 74.77% / 204.33 |

<details>
<summary>Evaluation protocol and commands</summary>

Resize each image to 640×448. Apply non-maximum suppression with a 4-pixel radius, discard a 4-pixel border and keep up to 500 points by score, without a score threshold.

Match descriptors by mutual nearest neighbors using cosine similarity. A match is correct if the forward reprojection error under the ground-truth homography is at most 3 pixels.

Precision is the fraction of all matches that are correct. The per-pair average includes pairs with no correct matches.

Of the 116 [HPatches](https://github.com/hpatches/hpatches-dataset) scenes, we exclude five that overlap with Oxford and `i_table`, a duplicate of `i_objects`.

```bash
python val.py --weights models/MobilePoint-MNv4/mobilepoint_mnv4_1x1x448x640.pt --dataset hpatches --data /path/to/hpatches-sequences-release --output runs/hpatches.json
python val.py --weights models/MobilePoint-MNv4/mobilepoint_mnv4_1x1x448x640.onnx --dataset oxford --data /path/to/oxford
```

</details>

## Model API

MobilePoint uses a MobileNet backbone with SuperPoint-style detection and descriptor heads. A convolution projects the stride-8 feature map to 128 channels before the two heads.

- [MNv3](models/mobilepoint_mnv3.py): the first seven feature blocks of MobileNetV3-Large, with 40 output channels.
- [MNv4](models/mobilepoint_mnv4.py): the early stages of MobileNetV4-Conv-Large, with 96 output channels.

<details>
<summary>Extract features from one image with PyTorch</summary>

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

`semi` contains detection logits, `desc` contains L2-normalized descriptors at each grid cell, and `raw_desc` contains the descriptors before normalization. `decode` selects keypoints and returns their coordinates, scores and descriptors.

</details>

<details>
<summary>Export to ONNX and interpret the outputs</summary>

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

</details>

## Fine-tuning

`train.py` runs only the final fine-tuning stage. The [MNv3 configuration](data/hyps/hyp.mnv3.yaml) and [MNv4 configuration](data/hyps/hyp.mnv4.yaml) record the hyperparameters for all stages.

<details>
<summary>Prepare images, choose a teacher and resume training</summary>

The MNv4 `refine` stage uses the bundled MNv3 as its frozen teacher. To try one CPU training step, point `--data` to a directory containing JPG or PNG images:

```bash
python train.py --arch mnv4 --data /path/to/images --steps 1 --batch-size 1 --workers 0 --device cpu --name quick
```

The MNv3 `pinpoint` stage requires a separate checkout of [rpautrat/SuperPoint](https://github.com/rpautrat/SuperPoint) with `weights/superpoint_v6_from_tf.pth`. Pass the checkout root to `--teacher`. This community implementation differs from the original SuperPoint baseline above.

```bash
python train.py --arch mnv4 --data /path/to/train2014 --val /path/to/val2017 --device cuda --name mnv4
python train.py --arch mnv3 --data /path/to/train2014 --val /path/to/val2017 --teacher /path/to/SuperPoint --device cuda --name mnv3
```

Keep training and validation images separate. Validation requires at least 192 images for MNv3 or 448 for MNv4. With `steps: 0`, training stops when validation performance plateaus. Without a validation set, pass a positive `--steps` value.

Checkpoints go to `runs/train/<name>/weights/`. `last.pt` includes the EMA weights and optimizer state. Runs with validation also save `best.pt`. To resume an interrupted run, use the same settings with `--resume` and omit `--weights`. The image order is reshuffled on resume.

</details>

## References and license

- Architecture: [SuperPoint](https://arxiv.org/abs/1712.07629), [MobileNetV3](https://arxiv.org/abs/1905.02244), [MobileNetV4](https://arxiv.org/abs/2404.10518)
- Backbone initialization: [torchvision](https://github.com/pytorch/vision), [timm](https://github.com/huggingface/pytorch-image-models). Training images: [COCO](https://cocodataset.org/).
- [Sample photo](data/images/camera.png): cropped from Lav Varshney’s [scikit-image `camera`](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.camera), [CC0](https://creativecommons.org/publicdomain/zero/1.0/).

The project code is available under the [MIT License](LICENSE). Third-party models and datasets retain their own license terms.
