"""Perceptual image hashes: aHash, dHash and pHash (64-bit).

The core works on plain grayscale matrices (list of rows of floats in
0..255), so it has no hard dependency. Loading real image files uses
Pillow when available and falls back to a pure-Python PGM/PPM reader.
"""
from __future__ import annotations

import math
import os
from typing import List, Sequence

Matrix = List[List[float]]


# ---------------------------------------------------------------- loading
def load_grayscale(path: str) -> Matrix:
    """Load an image as a grayscale matrix of floats in 0..255."""
    try:
        from PIL import Image  # type: ignore

        with Image.open(path) as im:
            gray = im.convert("L")
            w, h = gray.size
            px = list(gray.getdata())
        return [[float(px[y * w + x]) for x in range(w)] for y in range(h)]
    except ImportError:
        return _load_pnm(path)


def _load_pnm(path: str) -> Matrix:
    """Pure-Python reader for PGM/PPM (P2/P3/P5/P6), no dependencies."""
    with open(path, "rb") as fh:
        data = fh.read()
    tokens: list[bytes] = []
    i, n = 0, len(data)
    while len(tokens) < 4:
        while i < n and data[i : i + 1].isspace():
            i += 1
        if i < n and data[i : i + 1] == b"#":
            while i < n and data[i : i + 1] not in b"\n\r":
                i += 1
            continue
        j = i
        while j < n and not data[j : j + 1].isspace():
            j += 1
        tokens.append(data[i:j])
        i = j
    magic = tokens[0].decode("ascii")
    if magic not in ("P2", "P3", "P5", "P6"):
        raise ValueError(
            f"unsupported format {magic!r} in {os.path.basename(path)}; "
            "install Pillow to read JPEG/PNG/etc."
        )
    w, h, maxval = int(tokens[1]), int(tokens[2]), int(tokens[3])
    channels = 3 if magic in ("P3", "P6") else 1
    count = w * h * channels
    if magic in ("P5", "P6"):
        i += 1  # single whitespace after maxval
        raw = data[i : i + count]
        if len(raw) < count:
            raise ValueError(f"truncated file: {path}")
        values = list(raw)
    else:
        values = [int(t) for t in data[i:].split()[:count]]
        if len(values) < count:
            raise ValueError(f"truncated file: {path}")
    scale = 255.0 / maxval
    rows: Matrix = []
    for y in range(h):
        row = []
        for x in range(w):
            base = (y * w + x) * channels
            if channels == 3:
                r, g, b = (values[base + k] * scale for k in range(3))
                row.append(0.299 * r + 0.587 * g + 0.114 * b)
            else:
                row.append(values[base] * scale)
        rows.append(row)
    return rows


# ---------------------------------------------------------------- resizing
def resize_bilinear(img: Matrix, out_w: int, out_h: int) -> Matrix:
    """Bilinear resize of a grayscale matrix (align-corners = False)."""
    in_h = len(img)
    in_w = len(img[0]) if in_h else 0
    if in_w == 0 or in_h == 0:
        raise ValueError("empty image")
    out: Matrix = []
    for oy in range(out_h):
        src_y = (oy + 0.5) * in_h / out_h - 0.5
        y0 = max(0, min(in_h - 1, math.floor(src_y)))
        y1 = min(in_h - 1, y0 + 1)
        fy = min(1.0, max(0.0, src_y - y0))
        row = []
        for ox in range(out_w):
            src_x = (ox + 0.5) * in_w / out_w - 0.5
            x0 = max(0, min(in_w - 1, math.floor(src_x)))
            x1 = min(in_w - 1, x0 + 1)
            fx = min(1.0, max(0.0, src_x - x0))
            top = img[y0][x0] * (1 - fx) + img[y0][x1] * fx
            bot = img[y1][x0] * (1 - fx) + img[y1][x1] * fx
            row.append(top * (1 - fy) + bot * fy)
        out.append(row)
    return out


# ---------------------------------------------------------------- hashes
def _bits_to_int(bits: Sequence[bool]) -> int:
    value = 0
    for bit in bits:
        value = (value << 1) | (1 if bit else 0)
    return value


def ahash(img: Matrix, size: int = 8) -> int:
    """Average hash: bit = pixel above the mean of the downscaled image."""
    small = resize_bilinear(img, size, size)
    flat = [v for row in small for v in row]
    mean = sum(flat) / len(flat)
    return _bits_to_int([v > mean for v in flat])


def dhash(img: Matrix, size: int = 8) -> int:
    """Difference hash: bit = pixel brighter than its right neighbour."""
    small = resize_bilinear(img, size + 1, size)
    bits = [
        small[y][x] > small[y][x + 1] for y in range(size) for x in range(size)
    ]
    return _bits_to_int(bits)


def _dct2d(img: Matrix) -> Matrix:
    """2-D DCT-II (unnormalised) of a square matrix, separable."""
    n = len(img)
    cos = [[math.cos((2 * x + 1) * u * math.pi / (2 * n)) for x in range(n)]
           for u in range(n)]

    def dct1d(vec: Sequence[float]) -> List[float]:
        return [sum(vec[x] * cos[u][x] for x in range(n)) for u in range(n)]

    tmp = [dct1d(row) for row in img]                       # rows
    cols = [dct1d([tmp[y][x] for y in range(n)]) for x in range(n)]
    return [[cols[x][y] for x in range(n)] for y in range(n)]


def phash(img: Matrix, size: int = 8, highfreq: int = 32) -> int:
    """Perceptual hash: sign of low-frequency DCT coefficients vs median."""
    small = resize_bilinear(img, highfreq, highfreq)
    dct = _dct2d(small)
    coeffs = [dct[y][x] for y in range(size) for x in range(size)]
    rest = sorted(coeffs[1:])  # exclude DC term from the median
    median = rest[len(rest) // 2]
    return _bits_to_int([c > median for c in coeffs])


HASHERS = {"ahash": ahash, "dhash": dhash, "phash": phash}


def hash_image(path: str, method: str = "phash") -> int:
    if method not in HASHERS:
        raise ValueError(f"unknown method {method!r}; choose from {sorted(HASHERS)}")
    return HASHERS[method](load_grayscale(path))


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def format_hash(value: int) -> str:
    return f"{value:016x}"
