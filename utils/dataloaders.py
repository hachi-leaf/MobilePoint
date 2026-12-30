"""Unlabeled training images and the deterministic two-view development split."""

from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, get_worker_info

from .augmentations import jpeg, training_pair


VAL_SIZE = (640, 448)


def image_files(root):
    suffixes = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}
    files = sorted(p for p in Path(root).iterdir() if p.suffix.lower() in suffixes and p.is_file())
    if not files:
        raise ValueError(f'No training or validation images in {root}')
    return files


def read_gray(path):
    data = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE) if data.size else None
    if image is None:
        raise ValueError(f'Cannot decode image: {path}')
    return image


class ImagePairs(Dataset):
    def __init__(self, root, seed):
        self.files = image_files(root)
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.worker_seed = None

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        worker = get_worker_info()
        if worker and worker.seed != self.worker_seed:
            cv2.setNumThreads(1)
            self.worker_seed = worker.seed
            self.rng = np.random.default_rng([self.seed, worker.seed])
        pair = training_pair(read_gray(self.files[index]), self.rng)
        return tuple(torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)) for x in pair)


def _primary(image, index, resize):
    """Cycle through light, view, blur, scale, compressed light and alternate view."""
    rng = np.random.default_rng(40578 + index)
    w, h = VAL_SIZE
    src = cv2.resize(image, VAL_SIZE, interpolation=cv2.INTER_AREA)
    matrix = np.eye(3)
    kind = index % 6
    if kind in (0, 4):
        x, y = np.mgrid[-1:1:complex(h), -1:1:complex(w)].astype(np.float32)
        lut = (np.arange(256) / 255) ** rng.uniform(0.65, 2) * rng.uniform(0.45, 1.35)
        gain = 1 + rng.uniform(-0.45, 0.45) * x + rng.uniform(-0.45, 0.45) * y
        dst = lut[src] * 255 * gain + rng.uniform(-12, 12) + rng.normal(0, 2.5, src.shape)
        dst = np.clip(dst, 0, 255).astype(np.uint8)
        if kind == 4:
            dst = jpeg(dst, rng.integers(22, 65))
    elif kind == 2:
        dst = cv2.GaussianBlur(src, (0, 0), rng.uniform(1.2, 3.7))
    else:
        if kind in (1, 5):
            unit = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
            a, b = rng.uniform(0.03, 0.32), rng.uniform(0.05, 0.20)
            quad = np.float32([[a, b], [1 - a * 0.4, -b * 0.8], [1 + a * 0.2, 1 + b], [a * 0.8, 1 - b]])
            quad = 1.0 - quad[[2, 3, 0, 1]]
            if kind == 5:
                quad = quad[:, ::-1][[0, 3, 2, 1]]
            size = np.float32(VAL_SIZE)
            matrix = cv2.getPerspectiveTransform(unit * size, quad * size)
            angle, scale = rng.uniform(-22, 22), rng.uniform(1.05, 1.36)
        else:
            angle, scale = rng.uniform(-60, 60), rng.uniform(1.12, 1.75)
        rotation = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
        matrix = np.vstack((rotation, [0, 0, 1])) @ matrix
        dst = cv2.warpPerspective(image, matrix @ resize, VAL_SIZE, borderMode=cv2.BORDER_REPLICATE)
        dst = np.clip(dst.astype(np.float32) * rng.uniform(0.7, 1.2) + rng.uniform(-10, 10), 0, 255).astype(np.uint8)
    return np.stack((src, dst)), matrix


def _secondary(image, index, resize):
    """Second MNv4 split: include subcell displacements in non-viewpoint pairs."""
    rng = np.random.default_rng(751269 + index)
    w, h = VAL_SIZE
    src = cv2.resize(image, VAL_SIZE, interpolation=cv2.INTER_AREA)
    matrix = np.eye(3)
    kind = index % 6
    if kind in (1, 5):
        corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        warped = corners + rng.uniform(-1, 1, (4, 2)) * [0.2 * w, 0.2 * h]
        matrix = cv2.getPerspectiveTransform(corners, warped.astype(np.float32))
        if kind == 5:
            matrix = np.linalg.inv(matrix)
    elif kind == 3:
        matrix[:2] = cv2.getRotationMatrix2D((319.5, 223.5), rng.uniform(-70, 70), rng.uniform(0.8, 1.6))
    else:
        matrix[:2] = cv2.getRotationMatrix2D((319.5, 223.5), rng.uniform(-4, 4), rng.uniform(1.015, 1.1))
        matrix[:2, 2] += rng.uniform(-8, 8, 2)
    dst = cv2.warpPerspective(image, matrix @ resize, VAL_SIZE, borderMode=cv2.BORDER_REFLECT_101)
    if kind == 2:
        dst = cv2.GaussianBlur(dst, (0, 0), rng.uniform(0.6, 3.7))
    elif kind == 4:
        dst = jpeg(dst, rng.integers(15, 60))
    elif kind == 0:
        dst = 255 * (dst.astype(np.float32) / 255) ** rng.uniform(0.65, 2) * rng.uniform(0.45, 1.3)
        dst = np.clip(dst, 0, 255).astype(np.uint8)
    return np.stack((src, dst)), matrix


def validation_pairs(root, train_files, arch):
    """The original split uses sorted COCO val2017 files, disjoint from train2014."""
    files = image_files(root)
    required = 448 if arch == 'mnv4' else 192
    if len(files) < required:
        raise ValueError(f'{arch} requires at least {required} validation images; got {len(files)}')
    train_ids = {p.stem.removeprefix('COCO_train2014_') for p in train_files}
    if any(p.stem in train_ids for p in files):
        raise ValueError('Training and validation image IDs must not overlap')

    order = np.random.default_rng(8001).permutation(len(files))
    splits = [(_primary, order[:192])]
    if arch == 'mnv4':
        splits.append((_secondary, order[256:448]))
    images = np.empty((192 * len(splits), 2, *VAL_SIZE[::-1]), dtype=np.uint8)
    matrices = np.empty((len(images), 3, 3), dtype=np.float32)
    for split, (render, indices) in enumerate(splits):
        for i, j in enumerate(indices):
            image = read_gray(files[j])
            sx, sy = VAL_SIZE[0] / image.shape[1], VAL_SIZE[1] / image.shape[0]
            resize = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]])
            row = split * 192 + i
            images[row], matrices[row] = render(image, i, resize)
    return torch.from_numpy(images), torch.from_numpy(matrices)
