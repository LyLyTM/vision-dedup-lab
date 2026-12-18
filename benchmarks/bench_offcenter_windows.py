"""Off-centre windows vs the segment-recall bottleneck (v0.26).

v0.25 closed the threshold-transfer question and exposed the real
bottleneck: candidate generation.  A planted off-centre crop
(0.18, 0.04)-(0.93, 0.79) reaches segment distance <= 8 for only
0.255-0.347 of images at every size, because the standard 35-window
ladder has centre and corner rungs but nothing in between -- an
off-centre crop aligns with no window.  Verification cannot rescue
pairs candidate generation never emits.

This benchmark asks what densifying window *positions* buys, on
planted ground truth over real images (400 CIFAR-10 test + 400 Tiny
ImageNet val):

  * Ladders: the standard 35; +edge-mid windows (flush to one edge,
    centred on the other axis) at 0.76/0.64 and at 0.88/0.76/0.64;
    a 3x3 position grid at 0.76+0.64; a dense 5x5 grid at 0.75;
    4x4 at 0.70 + 3x3 at 0.82 (scales between rungs); edge-mid plus
    the 0.70 grid.  All ladders are subsets of one union ladder, so
    each image is hashed once and variants are index subsets --
    distances are exact, not re-measured.
  * Planted crops: the v0.25 off-centre crop, random-offset crops at
    0.70-0.85 and 0.55-0.70 of the frame (offset uniform, so most
    fall between rungs), centre 0.78 and corner 0.78 controls.
  * Cost side: random-pair share at segment distance <= 6 / <= 8
    (the dirty-queue flood rate) and hashing ms/image per ladder.

Datasets are not bundled.  Usage:

  python3 benchmarks/bench_offcenter_windows.py \
      /path/to/cifar-10-batches-bin /path/to/tiny-imagenet-200
"""
from __future__ import annotations

import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

from synth import crop_frac  # noqa: E402
from vision_dedup.datasets import (cifar10_record_to_rgb,  # noqa: E402
                                   iter_tiny_imagenet)
from vision_dedup.hashes import (EXTENDED_SEGMENT_WINDOWS,  # noqa: E402
                                 SEGMENT_WINDOWS, edge_mid_windows,
                                 grid_windows, load_rgb,
                                 segment_hashes)

SAMPLE = 400
NEG_PAIRS = 4000


def _dedup(windows):
    seen, out = set(), []
    for win in windows:
        key = tuple(round(v, 9) for v in win)
        if key not in seen:
            seen.add(key)
            out.append(win)
    return out


def ladders():
    base = list(SEGMENT_WINDOWS)
    return {
        "base35": base,
        "extended": list(EXTENDED_SEGMENT_WINDOWS),
        "+edgemid88/76/64": _dedup(
            base + edge_mid_windows(0.88) + edge_mid_windows(0.76)
            + edge_mid_windows(0.64)),
        "+grid76/64_3x3": _dedup(
            base + grid_windows(0.76, 3) + grid_windows(0.64, 3)),
        "+grid75_5x5": _dedup(base + grid_windows(0.75, 5)),
        "+grid70_4x4+82_3x3": _dedup(
            base + grid_windows(0.70, 4) + grid_windows(0.82, 3)),
        "+edgemid+grid70_4x4": _dedup(
            base + edge_mid_windows(0.76) + edge_mid_windows(0.64)
            + grid_windows(0.70, 4)),
        "+grid70/82+58_4x4": _dedup(
            base + grid_windows(0.70, 4) + grid_windows(0.82, 3)
            + grid_windows(0.58, 4)),
        "+grid75_5x5+58_4x4": _dedup(
            base + grid_windows(0.75, 5) + grid_windows(0.58, 4)),
    }


def gray_of(rgb):
    r, g, b = rgb
    return [[0.299 * r[y][x] + 0.587 * g[y][x] + 0.114 * b[y][x]
             for x in range(len(r[0]))] for y in range(len(r))]


def load_cifar(directory):
    with open(os.path.join(directory, "test_batch.bin"), "rb") as fh:
        data = fh.read()
    record = 1 + 3 * 32 * 32
    stride = (len(data) // record) // SAMPLE
    return [gray_of(cifar10_record_to_rgb(
        data[i * record:(i + 1) * record]))
        for i in range(0, len(data) // record, stride)][:SAMPLE]


def load_tiny(directory):
    paths = [path for split, index, _label, _wnid, path
             in iter_tiny_imagenet(directory)
             if split == "val"
             and index % (10000 // SAMPLE) == 0][:SAMPLE]
    return [gray_of(load_rgb(p)) for p in paths]


def planted(img, k):
    out = {"offcenter75": crop_frac(img, .18, .04, .93, .79),
           "center78": crop_frac(img, .11, .11, .89, .89),
           "corner78": crop_frac(img, 0, 0, .78, .78)}
    rng = random.Random(1000 + k)
    for name, (lo, hi) in (("rand70-85", (.70, .85)),
                           ("rand55-70", (.55, .70))):
        frac = rng.uniform(lo, hi)
        x, y = rng.uniform(0, 1 - frac), rng.uniform(0, 1 - frac)
        out[name] = crop_frac(img, x, y, x + frac, y + frac)
    return out


def min_dist(a_hashes, b_hashes, idx):
    """Min Hamming distance over the ladder subset ``idx``.

    Only the <=6 / <=8 bands are reported, so stop as soon as a
    pair reaches <=6 (it counts for both bands)."""
    best = 65
    b_sub = [b_hashes[j] for j in idx]
    for i in idx:
        a = a_hashes[i]
        for b in b_sub:
            d = (a ^ b).bit_count()
            if d < best:
                best = d
                if best <= 6:
                    return best
    return best


def measure(name, images, variants, union, index_of, rng):
    n = len(images)
    t0 = time.perf_counter()
    base_hashes = [segment_hashes(img, windows=union)
                   for img in images]
    hash_s = time.perf_counter() - t0
    crops = [planted(img, k) for k, img in enumerate(images)]
    crop_hashes = {cname: [segment_hashes(crops[k][cname],
                                          windows=union)
                           for k in range(n)]
                   for cname in crops[0]}
    pairs = []
    while len(pairs) < NEG_PAIRS:
        a, b = rng.randrange(n), rng.randrange(n)
        if a != b:
            pairs.append((a, b))
    print(f"\n== {name} ({n} images, union ladder "
          f"{len(union)} windows, {hash_s / n * 1000:.1f} ms/img "
          f"for the union) ==")
    print("ladder                win  ms/img  FPR<=8  FPR<=10 "
          "FPR<=12  " + "  ".join(f"{c:>13s}" for c in crops[0]))
    for vname, windows in variants.items():
        idx = [index_of[tuple(round(v, 9) for v in w)]
               for w in windows]
        neg = [min_dist(base_hashes[a], base_hashes[b], idx)
               for a, b in pairs]
        cells = []
        for cname in crops[0]:
            dists = [min_dist(base_hashes[k], crop_hashes[cname][k],
                              idx) for k in range(n)]
            cells.append(
                f"{sum(d <= 8 for d in dists) / n:.3f}/"
                f"{sum(d <= 6 for d in dists) / n:.3f}")
        print(f"{vname:21s} {len(windows):3d}  "
              f"{hash_s / n * 1000 * len(windows) / len(union):6.1f}  "
              f"{sum(d <= 8 for d in neg) / len(neg):.4f}  "
              f"{sum(d <= 10 for d in neg) / len(neg):.4f}  "
              f"{sum(d <= 12 for d in neg) / len(neg):.4f}  " +
              "  ".join(f"{c:>13s}" for c in cells))


def main(cifar_dir: str, tiny_dir: str) -> None:
    t0 = time.perf_counter()
    variants = ladders()
    union = _dedup([w for windows in variants.values()
                    for w in windows])
    index_of = {tuple(round(v, 9) for v in w): i
                for i, w in enumerate(union)}
    rng = random.Random(20261218)
    print("recall@8/recall@6 per planted crop; FPR = share of "
          f"{NEG_PAIRS} random pairs at segment distance <= thr")
    measure("cifar32", load_cifar(cifar_dir), variants, union,
            index_of, rng)
    measure("tiny64", load_tiny(tiny_dir), variants, union,
            index_of, rng)
    print(f"\ntotal {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
