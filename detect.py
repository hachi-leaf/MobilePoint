"""Extract MobilePoint features on CPU and save a keypoint image and a NumPy archive."""

import argparse
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F


SIZE = (640, 448)  # width, height


class Features(NamedTuple):
    points_xy: np.ndarray  # N x 2, in resized image pixels
    scores: np.ndarray  # N
    descriptors: np.ndarray  # N x 256


def read_image(path):
    """Decode directly to grayscale, including on systems with non-ASCII paths."""
    data = np.fromfile(path, dtype=np.uint8)
    gray = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE) if data.size else None
    if gray is None:
        raise ValueError(f"Cannot decode image: {path}")
    return cv2.resize(gray, SIZE, interpolation=cv2.INTER_AREA), gray.shape[::-1]


def decode(logits, desc):
    """Select local maxima and sample the unit-length descriptor grid."""
    # The background class participates in the softmax, not in the heatmap.
    heat = F.pixel_shuffle(logits.softmax(1)[:, :64], 8)[0, 0]
    if not torch.isfinite(heat).all():
        raise ValueError("Non-finite detector scores")
    peaks = heat == torch.from_numpy(cv2.dilate(heat.numpy(), np.ones((9, 9), np.uint8)))
    peaks[:4] = peaks[-4:] = False
    peaks[:, :4] = peaks[:, -4:] = False
    scores, ids = heat.masked_fill(~peaks, 0).flatten().topk(500)
    keep = scores > 0
    ids = ids[keep]
    xy = torch.stack((ids % SIZE[0], ids // SIZE[0]), dim=1).float()

    # With align_corners=False these coordinates sample (x/8 - 0.5, y/8 - 0.5).
    grid = xy / (xy.new_tensor(SIZE) / 2) - 1
    samples = F.grid_sample(desc, grid[None, None], mode="bilinear", align_corners=False)
    features = F.normalize(samples[0, :, 0].T, dim=1)
    if not torch.isfinite(features).all():
        raise ValueError("Non-finite descriptors")
    return Features(xy.numpy(), scores[keep].numpy(), features.numpy())


class Detector:
    """Share the same CPU postprocessing between PyTorch and ONNX Runtime."""

    def __init__(self, weights, arch=None, threads=4):
        weights = Path(weights)
        if not weights.is_file():
            raise FileNotFoundError(f"Weights not found: {weights}")
        if threads < 1:
            raise ValueError("--threads must be positive")
        cv2.setNumThreads(1)
        torch.set_num_threads(threads)
        self.session = None
        if weights.suffix.lower() == ".pt":
            from models import create_model

            if arch is None:
                names = [name for name in ("mnv3", "mnv4") if name in weights.stem.lower()]
                if len(names) != 1:
                    raise ValueError("Cannot infer architecture from filename; use --arch mnv3 or --arch mnv4")
                arch = names[0]
            self.model = create_model(arch, weights=weights).eval().to(memory_format=torch.channels_last)
        elif weights.suffix.lower() == ".onnx":
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.intra_op_num_threads = threads
            options.inter_op_num_threads = 1
            self.session = ort.InferenceSession(str(weights), options, providers=["CPUExecutionProvider"])
        else:
            raise ValueError("Expected .pt or .onnx weights")

    @torch.inference_mode()
    def __call__(self, image):
        """Extract features from a resized uint8 image returned by read_image."""
        if image.shape != SIZE[::-1] or image.dtype != np.uint8:
            raise ValueError("Expected a 640x448 uint8 grayscale image")
        x = torch.from_numpy(image)[None, None]
        x = x.to(dtype=torch.float32, memory_format=torch.channels_last).div_(255)
        if self.session is None:
            logits, desc = self.model(x)[:2]
        else:
            semi, raw = self.session.run(["semi", "desc"], {"image": x.numpy()})
            # The exported model omits the per-cell L2 step. Restore it before interpolation.
            logits, desc = torch.from_numpy(semi), F.normalize(torch.from_numpy(raw), dim=1)
        return decode(logits, desc)


def model_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--weights", type=Path, required=True, help="MobilePoint .pt or .onnx file")
    parser.add_argument("--arch", choices=("mnv3", "mnv4"), help="Override the architecture for a renamed .pt file")
    parser.add_argument("--threads", type=int, default=4, help="CPU threads (default: 4)")
    return parser


def main():
    parser = model_parser(__doc__)
    parser.add_argument("--source", required=True, type=Path, help="Input image")
    parser.add_argument("--output", type=Path, default=Path("runs/detect"), help="Directory for PNG and NPZ files")
    args = parser.parse_args()
    preview = args.output / f"{args.source.stem}.png"
    if preview.resolve() == args.source.resolve():
        parser.error("Choose an output directory that will not overwrite the source image")
    image, original_size = read_image(args.source)
    detector = Detector(args.weights, args.arch, args.threads)
    features = detector(image)
    canvas = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    for x, y in features.points_xy.astype(int):
        cv2.circle(canvas, (x, y), 3, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(canvas, (x, y), 2, (80, 255, 160), -1, cv2.LINE_AA)
    args.output.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".png", canvas)
    if not ok:
        raise OSError(f"Cannot encode preview: {preview}")
    encoded.tofile(preview)
    archive = preview.with_suffix(".npz")
    np.savez_compressed(archive, **features._asdict(), image_size_wh=SIZE, original_size_wh=original_size)
    print(f"{len(features.points_xy)} keypoints: {preview}, {archive}")


if __name__ == "__main__":
    main()
