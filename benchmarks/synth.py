"""Deterministic synthetic images + realistic duplicate transforms.

Images are smooth random fields (sum of a few sinusoids + blobs), which
behave like natural photos under perceptual hashing far better than
white noise. Transforms mimic how duplicates actually appear in
datasets: re-encode/resize, brightness shift, sensor noise, slight crop.
"""
from __future__ import annotations

import math
import random
from typing import List

Matrix = List[List[float]]


def make_image(seed: int, size: int = 96) -> Matrix:
    rng = random.Random(seed)
    waves = [(rng.uniform(0.5, 3.0), rng.uniform(0.5, 3.0),
              rng.uniform(0, 6.28), rng.uniform(25, 60)) for _ in range(5)]
    blobs = [(rng.uniform(0, size), rng.uniform(0, size),
              rng.uniform(8, 26), rng.uniform(-90, 90)) for _ in range(4)]
    img: Matrix = []
    for y in range(size):
        row = []
        for x in range(size):
            v = 128.0
            for fx, fy, phase, amp in waves:
                v += amp * math.sin(6.28 * (fx * x + fy * y) / size + phase)
            for cx, cy, sigma, amp in blobs:
                d2 = (x - cx) ** 2 + (y - cy) ** 2
                v += amp * math.exp(-d2 / (2 * sigma * sigma))
            row.append(min(255.0, max(0.0, v)))
        img.append(row)
    return img


def brightness(img: Matrix, delta: float) -> Matrix:
    return [[min(255.0, max(0.0, v + delta)) for v in row] for row in img]


def contrast(img: Matrix, factor: float) -> Matrix:
    return [[min(255.0, max(0.0, (v - 128.0) * factor + 128.0))
             for v in row] for row in img]


def noise(img: Matrix, sigma: float, seed: int) -> Matrix:
    rng = random.Random(seed)
    return [[min(255.0, max(0.0, v + rng.gauss(0, sigma))) for v in row]
            for row in img]


def blur(img: Matrix) -> Matrix:
    h, w = len(img), len(img[0])
    out = []
    for y in range(h):
        row = []
        for x in range(w):
            vals = [img[yy][xx]
                    for yy in range(max(0, y - 1), min(h, y + 2))
                    for xx in range(max(0, x - 1), min(w, x + 2))]
            row.append(sum(vals) / len(vals))
        out.append(row)
    return out


def crop_shift(img: Matrix, dx: int = 3, dy: int = 2) -> Matrix:
    """Crop a few pixels then pad back by edge replication (mild reframe)."""
    h, w = len(img), len(img[0])
    return [[img[min(h - 1, y + dy)][min(w - 1, x + dx)]
             for x in range(w)] for y in range(h)]


TRANSFORMS = {
    "brightness+25": lambda im, s: brightness(im, 25),
    "contrast1.25": lambda im, s: contrast(im, 1.25),
    "noise_sigma8": lambda im, s: noise(im, 8, s),
    "blur3x3": lambda im, s: blur(im),
    "crop_shift": lambda im, s: crop_shift(im),
    "bright+noise": lambda im, s: noise(brightness(im, -20), 6, s),
}


def write_pgm(img: Matrix, path: str) -> None:
    h, w = len(img), len(img[0])
    with open(path, "wb") as fh:
        fh.write(f"P5\n{w} {h}\n255\n".encode("ascii"))
        fh.write(bytes(int(round(min(255.0, max(0.0, v))))
                       for row in img for v in row))
