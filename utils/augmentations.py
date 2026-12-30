"""Render two overlapping 320 x 240 crops directly from one grayscale image."""

import math

import cv2
import numpy as np


SIZE = (320, 240)  # width, height
CENTER = (159.5, 119.5)
CORNERS = np.float32([[0, 0], [319, 0], [319, 239], [0, 239]])
LEVELS = np.linspace(0, 1, 256, dtype=np.float32)
X = np.linspace(-1, 1, SIZE[0], dtype=np.float32)[None, :]
Y = np.linspace(-1, 1, SIZE[1], dtype=np.float32)[:, None]


def _jitter(rng):
    center = np.float32(SIZE) / 2
    base = np.float32([[24, 18], [296, 18], [296, 222], [24, 222]])
    angle = rng.uniform(-math.pi / 3, math.pi / 3)
    scale = rng.uniform(0.8, 1.2)
    c, s = math.cos(angle), math.sin(angle)
    dst = (base - center) @ np.float32([[c, s], [-s, c]]) * scale + center
    dst += np.float32(rng.uniform(-0.02, 0.02, (4, 2)) * SIZE)
    return cv2.getPerspectiveTransform(base, dst)


def _project(tilt, roll, scale, axis, focal, shift):
    # The direction n on the image plane shortens by cos(tilt) and gains depth.
    n = np.array([math.cos(axis), math.sin(axis)])
    t, r = math.radians(tilt), math.radians(roll)
    rotation = np.array([[math.cos(r), -math.sin(r)], [math.sin(r), math.cos(r)]])
    plane = np.eye(3)
    plane[:2, :2] = scale * rotation @ (np.eye(2) + (math.cos(t) - 1) * np.outer(n, n))
    plane[2, :2] = n * math.sin(t) / focal
    before, after = np.eye(3), np.eye(3)
    before[:2, 2], after[:2, 2] = -np.array(CENTER), CENTER + shift
    return after @ plane @ before


def _overlap(matrix):
    if (CORNERS @ matrix[2, :2] + matrix[2, 2]).min() < 0.08:
        return False
    quad = cv2.perspectiveTransform(CORNERS[None], matrix)[0]
    area, _ = cv2.intersectConvexConvex(CORNERS, quad)
    return area >= 0.38 * 319 * 239


def _wide_view(rng):
    mode = rng.random()
    if mode < 0.4:
        return _jitter(rng)
    for _ in range(8):
        if mode < 0.7:
            tilt, scale, roll = rng.uniform(35, 60), rng.uniform(0.98, 1.28), rng.uniform(-35, 35)
        elif mode < 0.9:
            tilt = rng.uniform(0, 25)
            scale = rng.uniform(0.68, 0.84) if rng.random() < 0.5 else rng.uniform(1.25, 1.65)
            roll = rng.uniform(-30, 30)
        else:
            tilt, scale = rng.uniform(0, 20), rng.uniform(0.9, 1.2)
            roll = rng.choice((-1, 1)) * rng.uniform(60, 140)
        matrix = _project(tilt, roll, scale, rng.uniform(-math.pi, math.pi), 1.15 * SIZE[0],
                          rng.uniform(-0.08, 0.08, 2) * SIZE)
        if _overlap(matrix) and _overlap(np.linalg.inv(matrix)):
            return matrix / matrix[2, 2]
    return _jitter(rng)


def view_matrix(rng):
    """Sample a pixel homography from view A to view B."""
    mode = rng.random()
    if mode < 0.45:
        return _wide_view(rng).astype(np.float32).astype(np.float64)
    if mode < 0.70:
        tilt, roll, scale = rng.uniform(30, 60), rng.uniform(-18, 18), rng.uniform(1, 1.44)
    elif mode < 0.91:
        tilt, roll, scale = rng.uniform(0, 20), rng.uniform(-9, 9), rng.uniform(0.92, 1.07)
    else:
        tilt, roll, scale = rng.uniform(0, 15), rng.uniform(-80, 80), rng.uniform(1.2, 1.7)
    return _project(tilt, roll, scale, rng.uniform(-math.pi, math.pi), rng.uniform(340, 550),
                    rng.uniform(-1, 1, 2) * [38, 28])


def _photo(image, rng):
    if rng.random() < 0.2:
        return image.astype(np.float32) / 255
    blur = rng.random()
    if blur < 0.2:
        image = cv2.GaussianBlur(image, (9, 9), rng.uniform(0.55, 1.6), borderType=cv2.BORDER_REPLICATE)
    elif blur < 0.32:
        radius, angle = int(rng.integers(1, 5)), rng.uniform(0, math.pi)
        dx, dy = round(radius * math.cos(angle)), round(radius * math.sin(angle))
        kernel = np.zeros((9, 9), np.float32)
        cv2.line(kernel, (4 - dx, 4 - dy), (4 + dx, 4 + dy), 1.0)
        kernel += kernel[::-1, ::-1]  # Keep motion blur centered.
        image = cv2.filter2D(image, -1, kernel / kernel.sum(), borderType=cv2.BORDER_REPLICATE)
    lut = LEVELS ** rng.uniform(0.68, 1.55) * rng.uniform(0.78, 1.22) + rng.uniform(-0.08, 0.08)
    out = cv2.LUT(image, lut.astype(np.float32))
    if rng.random() < 0.35:
        out *= 1 + rng.uniform(-0.2, 0.2) * X + rng.uniform(-0.2, 0.2) * Y
    if rng.random() < 0.35:
        out += rng.standard_normal(out.shape, dtype=np.float32) * rng.uniform(0.003, 0.022)
    return np.clip(out, 0, 1, out=out)


def jpeg(image, quality):
    encoded = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])[1]
    return cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)


def training_pair(image, rng):
    if rng.random() < 0.5:
        image = cv2.flip(image, 1)
    h, w = image.shape
    scale = max(328 / w, 248 / h, rng.uniform(0.73, 1.21))
    if scale < 0.85:
        image = cv2.GaussianBlur(image, (5, 5), 0.65)
    center = ((w - 1) / 2, (h - 1) / 2)
    first = np.eye(3)
    first[:2] = cv2.getRotationMatrix2D(center, rng.uniform(-6, 6), scale)
    offset = rng.uniform(-0.33, 0.33, 2) * (scale * np.array([w, h]) - SIZE)
    first[:2, 2] += np.array(CENTER) - center + offset
    matrix = view_matrix(rng)
    matrix /= matrix[2, 2]
    second = matrix @ first
    if rng.random() < 0.25:
        first, second = second, first
        matrix = np.linalg.inv(matrix)
        matrix /= matrix[2, 2]

    # Reflect padding for context, but never supervise it as a correspondence.
    solid = np.full(image.shape, 255, np.uint8)

    def render(transform):
        crop = cv2.warpPerspective(image, transform, SIZE, borderMode=cv2.BORDER_REFLECT_101)
        visible = cv2.warpPerspective(solid, transform, SIZE) == 255
        mask = cv2.erode(visible.astype(np.float32), np.ones((11, 11), np.uint8),
                         borderType=cv2.BORDER_CONSTANT, borderValue=0)
        return crop, mask

    a, va = render(first)
    b, vb = render(second)
    overlap = vb * (cv2.warpPerspective(va, matrix, SIZE) > 0.999)
    clean = a.astype(np.float32) / 255
    a, b = _photo(a, rng), _photo(b, rng)
    mode = rng.random()
    if mode < 0.31:
        b = cv2.GaussianBlur(b, (0, 0), rng.uniform(0.8, 3.75))
    elif mode < 0.46:
        b = jpeg(np.rint(b * 255).astype(np.uint8), rng.integers(12, 58)).astype(np.float32) / 255
    return a[None], b[None], matrix, va, vb, overlap, clean[None]
