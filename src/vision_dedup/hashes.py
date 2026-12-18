"""Perceptual image hashes: aHash, dHash and pHash (64-bit).

The core works on plain grayscale matrices (list of rows of floats in
0..255), so it has no hard dependency. Loading real image files uses
Pillow when available and falls back to a pure-Python PGM/PPM reader.
"""
from __future__ import annotations

import math
import os
from operator import mul as _mul
from typing import List, Sequence, Tuple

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


def load_rgb(path: str) -> Tuple[Matrix, Matrix, Matrix]:
    """Load an image as (R, G, B) matrices of floats in 0..255.

    Grayscale sources (PGM, or a Pillow image without colour) return
    the same plane three times, so colour verification degrades to
    luma instead of failing. PNM fallback covers P2/P3/P5/P6.
    """
    try:
        from PIL import Image  # type: ignore

        with Image.open(path) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            px = list(rgb.getdata())
        return tuple(  # type: ignore[return-value]
            [[float(px[y * w + x][c]) for x in range(w)]
             for y in range(h)]
            for c in range(3))
    except ImportError:
        return _load_pnm_rgb(path)


def _load_pnm(path: str) -> Matrix:
    """Pure-Python reader for PGM/PPM (P2/P3/P5/P6), no dependencies."""
    r, g, b = _load_pnm_rgb(path)
    if r is g:  # grayscale source: planes are the same object
        return r
    return [[0.299 * r[y][x] + 0.587 * g[y][x] + 0.114 * b[y][x]
             for x in range(len(r[0]))] for y in range(len(r))]


def _load_pnm_rgb(path: str) -> Tuple[Matrix, Matrix, Matrix]:
    """PNM reader returning (R, G, B) planes; PGM replicates its plane."""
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
    planes: List[Matrix] = []
    for c in range(channels):
        planes.append([[values[(y * w + x) * channels + c] * scale
                        for x in range(w)] for y in range(h)])
    if channels == 1:
        return planes[0], planes[0], planes[0]
    return planes[0], planes[1], planes[2]


# ---------------------------------------------------------------- resizing
def resize_bilinear(img: Matrix, out_w: int, out_h: int) -> Matrix:
    """Bilinear resize of a grayscale matrix (align-corners = False)."""
    in_h = len(img)
    in_w = len(img[0]) if in_h else 0
    if in_w == 0 or in_h == 0:
        raise ValueError("empty image")
    return _resize_region(img, 0, 0, in_w, in_h, out_w, out_h)


def _resize_region(img: Matrix, ix0: int, iy0: int, ix1: int, iy1: int,
                   out_w: int, out_h: int) -> Matrix:
    """Bilinear-resize the sub-rectangle img[iy0:iy1][ix0:ix1] in place.

    Bit-for-bit identical to resize_bilinear(crop, ...) on the cropped
    copy (same source coordinates, same arithmetic order), but avoids
    materialising the crop — segment hashing resizes 35 windows per
    image and the copies were pure overhead. Column sampling parameters
    are hoisted out of the row loop for the same reason.
    """
    in_w = ix1 - ix0
    in_h = iy1 - iy0
    cols = []
    for ox in range(out_w):
        src_x = (ox + 0.5) * in_w / out_w - 0.5
        x0 = max(0, min(in_w - 1, math.floor(src_x)))
        x1 = min(in_w - 1, x0 + 1)
        fx = min(1.0, max(0.0, src_x - x0))
        cols.append((ix0 + x0, ix0 + x1, fx, 1.0 - fx))
    out: Matrix = []
    for oy in range(out_h):
        src_y = (oy + 0.5) * in_h / out_h - 0.5
        y0 = max(0, min(in_h - 1, math.floor(src_y)))
        y1 = min(in_h - 1, y0 + 1)
        fy = min(1.0, max(0.0, src_y - y0))
        wy0 = 1.0 - fy
        row0 = img[iy0 + y0]
        row1 = img[iy0 + y1]
        out.append([(row0[x0] * wx0 + row0[x1] * fx) * wy0
                    + (row1[x0] * wx0 + row1[x1] * fx) * fy
                    for x0, x1, fx, wx0 in cols])
    return out


# ---------------------------------------------------------------- hashes
def _bits_to_int(bits: Sequence[bool]) -> int:
    value = 0
    for bit in bits:
        value = (value << 1) | (1 if bit else 0)
    return value


def _full_bounds(img: Matrix) -> Tuple[int, int, int, int]:
    h = len(img)
    w = len(img[0]) if h else 0
    if w == 0 or h == 0:
        raise ValueError("empty image")
    return (0, 0, w, h)


def ahash(img: Matrix, size: int = 8) -> int:
    """Average hash: bit = pixel above the mean of the downscaled image."""
    return _ahash_region(img, *_full_bounds(img), size)


def _ahash_region(img, ix0, iy0, ix1, iy1, size: int = 8) -> int:
    small = _resize_region(img, ix0, iy0, ix1, iy1, size, size)
    flat = [v for row in small for v in row]
    mean = sum(flat) / len(flat)
    return _bits_to_int([v > mean for v in flat])


def dhash(img: Matrix, size: int = 8) -> int:
    """Difference hash: bit = pixel brighter than its right neighbour."""
    return _dhash_region(img, *_full_bounds(img), size)


def _dhash_region(img, ix0, iy0, ix1, iy1, size: int = 8) -> int:
    small = _resize_region(img, ix0, iy0, ix1, iy1, size + 1, size)
    bits = [
        small[y][x] > small[y][x + 1] for y in range(size) for x in range(size)
    ]
    return _bits_to_int(bits)


_COS_CACHE: dict[int, Matrix] = {}


def _cos_table(n: int) -> Matrix:
    if n not in _COS_CACHE:
        _COS_CACHE[n] = [[math.cos((2 * x + 1) * u * math.pi / (2 * n))
                          for x in range(n)] for u in range(n)]
    return _COS_CACHE[n]


def _dct2d(img: Matrix) -> Matrix:
    """2-D DCT-II (unnormalised) of a square matrix, separable."""
    return _dct2d_low(img, len(img))


def _dct2d_low(img: Matrix, size: int) -> Matrix:
    """Top-left ``size`` x ``size`` block of the 2-D DCT-II.

    pHash reads only the low-frequency corner (8x8 of a 32x32 DCT), so
    computing the full transform wastes ~6.4x of the multiply-adds
    (65,536 vs 10,240 at 32->8). Each retained coefficient is the same
    sum in the same order as the full transform, so results are
    bit-for-bit identical; sum(map(mul, ...)) keeps that order while
    moving the inner loop into C.
    """
    n = len(img)
    cos = _cos_table(n)
    tmp = [[sum(map(_mul, row, cos[u])) for u in range(size)] for row in img]
    cols = list(zip(*tmp))
    return [[sum(map(_mul, cols[x], cos[y])) for x in range(size)]
            for y in range(size)]


def phash(img: Matrix, size: int = 8, highfreq: int = 32) -> int:
    """Perceptual hash: sign of low-frequency DCT coefficients vs median."""
    return _phash_region(img, *_full_bounds(img), size, highfreq)


def _phash_region(img, ix0, iy0, ix1, iy1,
                  size: int = 8, highfreq: int = 32) -> int:
    small = _resize_region(img, ix0, iy0, ix1, iy1, highfreq, highfreq)
    dct = _dct2d_low(small, size)
    coeffs = [dct[y][x] for y in range(size) for x in range(size)]
    rest = sorted(coeffs[1:])  # exclude DC term from the median
    median = rest[len(rest) // 2]
    return _bits_to_int([c > median for c in coeffs])


HASHERS = {"ahash": ahash, "dhash": dhash, "phash": phash}
_REGION_HASHERS = {"ahash": _ahash_region, "dhash": _dhash_region,
                   "phash": _phash_region}


def hash_image(path: str, method: str = "phash") -> int:
    if method not in HASHERS:
        raise ValueError(f"unknown method {method!r}; choose from {sorted(HASHERS)}")
    return HASHERS[method](load_grayscale(path))


try:
    (0).bit_count  # Python >= 3.10

    def hamming(a: int, b: int) -> int:
        return (a ^ b).bit_count()
except AttributeError:  # Python 3.9 fallback (requires-python >= 3.9)

    def hamming(a: int, b: int) -> int:
        return bin(a ^ b).count("1")


def format_hash(value: int) -> str:
    return f"{value:016x}"


# ------------------------------------------------------------ segment hash
# A single global hash is fragile under reframing: cropping an image to
# 78% of its width moves its pHash ~21 bits away (measured, see
# docs/benchmark-results.md), far beyond any usable threshold. Segment
# hashing instead hashes a fixed ladder of windows — the full frame,
# centre crops at 4 scales and corner crops at 3 scales (17 windows) —
# and defines the distance between two images as the minimum Hamming
# distance over all window pairs. If image B is a crop of image A, some
# window of A frames almost the same content as B's full frame (or one
# of B's windows), so that pair stays close even though the global
# hashes diverge. The ladder spacing (0.12 in scale) was chosen by
# sweeping window layouts on synthetic crops whose fractions deliberately
# fall *between* ladder rungs, so the benchmark cannot be gamed by an
# exact window match.
#
# v0.4 adds edge strips ("bands"): full-width horizontal bands and
# full-height vertical bands, centred and flush to each edge, at the
# same 0.88/0.76/0.64 rungs (18 more windows, 35 total). The square
# ladder alone was blind to aspect-ratio reframing — a wide crop
# (full width, 75% height) or a tall crop (75% width, full height)
# keeps no square window aligned with the original, and measured
# recall@8 was only 0.05-0.65 for wide/tall/edge crops. With bands
# those crops align with a band window and recall@8 reaches 1.000
# on the synthetic benchmark (crop fractions deliberately between
# rungs: 0.75/0.70/0.59), including a 59%-height wide crop.
#
# Trade-off, also measured: 35 windows mean 1,225 window pairs per
# image pair, so the minimum distance between unrelated images
# shrinks (mean ~16 instead of ~32) and the false-positive rate at
# threshold 8 rises from 0 to ~0.003. Use threshold <= 8 for segment
# mode, and expect ~35x the hashing cost of a single global hash
# (the incremental scan cache amortises this on re-scans). Since
# v0.6 the per-window cost itself is much lower — pHash computes only
# the 8x8 low-frequency DCT block it actually reads, windows are
# resized in place without crop copies, and Hamming distance uses
# int.bit_count — with bit-for-bit identical hashes (golden-hash and
# reference-implementation tests pin this down).
def _center(frac: float) -> Tuple[float, float, float, float]:
    m = (1.0 - frac) / 2.0
    return (m, m, 1.0 - m, 1.0 - m)


def _corners(frac: float) -> List[Tuple[float, float, float, float]]:
    f = frac
    return [(0.0, 0.0, f, f), (1.0 - f, 0.0, 1.0, f),
            (0.0, 1.0 - f, f, 1.0), (1.0 - f, 1.0 - f, 1.0, 1.0)]


def _bands(frac: float) -> List[Tuple[float, float, float, float]]:
    """Edge strips: full-width / full-height bands at one scale.

    Order: centred horizontal, centred vertical, top, bottom, left,
    right. These align with aspect-ratio crops (wide/tall) and with
    crops flush to one edge, which no square window matches.
    """
    f = frac
    m = (1.0 - f) / 2.0
    return [(0.0, m, 1.0, 1.0 - m), (m, 0.0, 1.0 - m, 1.0),
            (0.0, 0.0, 1.0, f), (0.0, 1.0 - f, 1.0, 1.0),
            (0.0, 0.0, f, 1.0), (1.0 - f, 0.0, 1.0, 1.0)]


def edge_mid_windows(
        frac: float) -> List[Tuple[float, float, float, float]]:
    """Square windows flush to one edge, centred on the other axis.

    Order: left, right, top, bottom. These are the positions an
    off-centre crop passes through between the centre rung and a
    corner rung of the same scale, which neither aligns with.
    """
    if not 0.0 < frac <= 1.0:
        raise ValueError(f"frac must be in (0, 1], got {frac}")
    m = (1.0 - frac) / 2.0
    return [(0.0, m, frac, 1.0 - m), (1.0 - frac, m, 1.0, 1.0 - m),
            (m, 0.0, 1.0 - m, frac), (m, 1.0 - frac, 1.0 - m, 1.0)]


def grid_windows(frac: float,
                 steps: int) -> List[Tuple[float, float, float, float]]:
    """``steps`` x ``steps`` square windows of side ``frac`` whose
    top-left corners tile [0, 1-frac] evenly on both axes (row-major).

    ``steps=3`` at frac=0.76 reproduces the centre + corner rungs and
    adds the four edge-mid positions; larger ``steps`` densify the
    position grid at that scale.
    """
    if not 0.0 < frac <= 1.0:
        raise ValueError(f"frac must be in (0, 1], got {frac}")
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    if steps == 1:
        pos = [(1.0 - frac) / 2.0]
    else:
        pos = [i * (1.0 - frac) / (steps - 1) for i in range(steps)]
    return [(x, y, x + frac, y + frac) for y in pos for x in pos]


def _dedup_windows(windows):
    seen = set()
    out = []
    for win in windows:
        key = tuple(round(v, 9) for v in win)
        if key not in seen:
            seen.add(key)
            out.append(win)
    return out


#: Window ladder as (x0, y0, x1, y1) fractions of width/height.
SEGMENT_WINDOWS: Tuple[Tuple[float, float, float, float], ...] = tuple(
    [(0.0, 0.0, 1.0, 1.0)]
    + [_center(f) for f in (0.88, 0.76, 0.64, 0.52)]
    + _corners(0.88) + _corners(0.76) + _corners(0.64)
    + _bands(0.88) + _bands(0.76) + _bands(0.64)
)

# v0.26: the standard ladder has centre and corner positions but
# nothing between them, so an off-centre crop (the common real-world
# reframe) aligns with no window -- planted off-centre segment
# recall@8 measured only 0.255-0.347 (v0.25), the candidate-
# generation bottleneck verification cannot rescue.  Densifying
# window *positions* at scales between the rungs fixes it: the
# extended ladder appends 4x4 position grids at 0.70 and 0.58 and a
# 3x3 grid at 0.82 (76 windows total; edge-mid positions alone, 43
# windows, only reached off-centre recall@8 0.395-0.405, the grids
# reach 0.988-0.995 on CIFAR-10/Tiny ImageNet planted crops, and
# random-offset 0.55-0.70 crops rise 0.200/0.217 -> 0.710/0.640, at
# random-pair FPR<=8 of 1-2/4,000 vs 0-1/4,000 for the standard
# ladder -- see benchmarks/bench_offcenter_windows.py).  The
# standard 35 stay
# first, in order, so existing window indices keep their meaning.
# It is opt-in via segment_hashes(windows=EXTENDED_SEGMENT_WINDOWS)
# or scan(segment_ladder="extended") / CLI --segment-ladder extended
# (v0.28): tuple length changes, so caches/indexes built on the
# standard ladder are not silently reinterpreted -- the scan cache
# records the ladder and recomputes on a switch.
EXTENDED_SEGMENT_WINDOWS: Tuple[Tuple[float, float, float, float],
                                ...] = tuple(_dedup_windows(
    list(SEGMENT_WINDOWS)
    + grid_windows(0.70, 4) + grid_windows(0.82, 3)
    + grid_windows(0.58, 4)))

#: Named segment ladders selectable from scan/CLI (v0.28).
SEGMENT_LADDERS = {
    "standard": SEGMENT_WINDOWS,
    "extended": EXTENDED_SEGMENT_WINDOWS,
}


def segment_ladder(name: str) -> Tuple[Tuple[float, float, float, float],
                                       ...]:
    """Return the window ladder named ``name`` ("standard"/"extended")."""
    try:
        return SEGMENT_LADDERS[name]
    except KeyError:
        raise ValueError(
            f"unknown segment ladder {name!r}; "
            f"choose from {sorted(SEGMENT_LADDERS)}") from None


def crop_fraction(img: Matrix, x0: float, y0: float,
                  x1: float, y1: float) -> Matrix:
    """Crop to fractional bounds (0..1 of width/height), at least 1x1."""
    h = len(img)
    w = len(img[0]) if h else 0
    if w == 0 or h == 0:
        raise ValueError("empty image")
    ix0 = min(w - 1, max(0, int(x0 * w)))
    iy0 = min(h - 1, max(0, int(y0 * h)))
    ix1 = min(w, max(ix0 + 1, int(round(x1 * w))))
    iy1 = min(h, max(iy0 + 1, int(round(y1 * h))))
    return [row[ix0:ix1] for row in img[iy0:iy1]]


def segment_hashes(img: Matrix, method: str = "phash",
                   windows: Sequence[Tuple[float, float, float, float]]
                   = SEGMENT_WINDOWS) -> Tuple[int, ...]:
    """Hash every window of ``windows`` (default: the standard ladder).

    Returns one int per window, in window order. Passing a custom
    ladder (see :func:`edge_mid_windows`, :func:`grid_windows`,
    ``EXTENDED_SEGMENT_WINDOWS``) changes the hash tuple length, so
    only compare tuples hashed with the same ladder.
    """
    if method not in HASHERS:
        raise ValueError(
            f"unknown method {method!r}; choose from {sorted(HASHERS)}")
    if not windows:
        raise ValueError("windows must be non-empty")
    for win in windows:
        if len(win) != 4 or not (0.0 <= win[0] < win[2] <= 1.0
                                 and 0.0 <= win[1] < win[3] <= 1.0):
            raise ValueError(f"invalid window {win!r}")
    region_hasher = _REGION_HASHERS[method]
    h = len(img)
    w = len(img[0]) if h else 0
    if w == 0 or h == 0:
        raise ValueError("empty image")
    out = []
    for x0, y0, x1, y1 in windows:
        # Same integer bounds crop_fraction would produce, but the
        # window is resized in place instead of copied first.
        ix0 = min(w - 1, max(0, int(x0 * w)))
        iy0 = min(h - 1, max(0, int(y0 * h)))
        ix1 = min(w, max(ix0 + 1, int(round(x1 * w))))
        iy1 = min(h, max(iy0 + 1, int(round(y1 * h))))
        out.append(region_hasher(img, ix0, iy0, ix1, iy1))
    return tuple(out)


def segment_distance(a: Sequence[int], b: Sequence[int]) -> int:
    """Minimum Hamming distance over all window pairs of two images."""
    best = 65  # one more than any 64-bit Hamming distance
    for x in a:
        for y in b:
            d = hamming(x, y)
            if d < best:
                best = d
                if best == 0:
                    return 0
    return best


def hash_image_segments(path: str,
                        method: str = "phash",
                        windows: Sequence[Tuple[float, float, float,
                                                float]]
                        = SEGMENT_WINDOWS) -> Tuple[int, ...]:
    return segment_hashes(load_grayscale(path), method, windows)
