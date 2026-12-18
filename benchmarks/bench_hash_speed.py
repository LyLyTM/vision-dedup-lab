"""Hash-speed benchmark: v0.6 optimised path vs the pre-v0.6 reference.

The reference implementations below are the original algorithms kept
verbatim in spirit: pHash via the *full* 32x32 DCT (only the 8x8
low-frequency corner is ever read), segment hashing by copying each
window crop before hashing it, and Hamming distance via
bin(x).count("1"). The benchmark first asserts bit-for-bit identical
hashes on every image, then times both paths on the same machine, so
the speedup claim never rests on comparing numbers from different
runs or hardware.

Run:  python3 benchmarks/bench_hash_speed.py
"""
from __future__ import annotations

import math
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

from synth import make_image  # noqa: E402
from vision_dedup.hashes import (SEGMENT_WINDOWS, crop_fraction,  # noqa: E402
                                 phash, resize_bilinear, segment_distance,
                                 segment_hashes)


# ------------------------------------------------------- pre-v0.6 reference
def ref_phash(img, size=8, highfreq=32):
    small = resize_bilinear(img, highfreq, highfreq)
    n = highfreq
    cos = [[math.cos((2 * x + 1) * u * math.pi / (2 * n))
            for x in range(n)] for u in range(n)]

    def dct1d(vec):
        return [sum(vec[x] * cos[u][x] for x in range(n)) for u in range(n)]

    tmp = [dct1d(row) for row in small]
    cols = [dct1d([tmp[y][x] for y in range(n)]) for x in range(n)]
    dct = [[cols[x][y] for x in range(n)] for y in range(n)]
    coeffs = [dct[y][x] for y in range(size) for x in range(size)]
    rest = sorted(coeffs[1:])
    median = rest[len(rest) // 2]
    value = 0
    for c in coeffs:
        value = (value << 1) | (1 if c > median else 0)
    return value


def ref_segment_hashes(img):
    return tuple(ref_phash(crop_fraction(img, *win))
                 for win in SEGMENT_WINDOWS)


def ref_segment_distance(a, b):
    return min(bin(x ^ y).count("1") for x in a for y in b)


def _time(fn, items, rounds):
    fn(items[0])
    start = time.perf_counter()
    for _ in range(rounds):
        for item in items:
            fn(item)
    return (time.perf_counter() - start) / (rounds * len(items)) * 1000.0


def main() -> None:
    images = [make_image(i) for i in range(12)]
    print(f"{len(images)} synthetic images, "
          f"{len(images[0])}x{len(images[0][0])}")

    # Correctness first: identical hashes, or the timing is meaningless.
    for img in images:
        assert phash(img) == ref_phash(img)
        assert segment_hashes(img) == ref_segment_hashes(img)
    segs = [segment_hashes(img) for img in images]
    pairs = [(segs[i], segs[(i + 1) % len(segs)]) for i in range(len(segs))]
    for a, b in pairs:
        assert segment_distance(a, b) == ref_segment_distance(a, b)
    print("hashes bit-for-bit identical to pre-v0.6 reference: OK")

    rows = [
        ("pHash (1 window)", phash, ref_phash, images, 20),
        ("segment pHash (35 windows)", segment_hashes,
         ref_segment_hashes, images, 3),
        ("segment_distance (1,225 pairs)",
         lambda p: segment_distance(*p),
         lambda p: ref_segment_distance(*p), pairs, 200),
    ]
    print(f"\n{'operation':<34}{'v0.6':>12}{'pre-v0.6':>12}{'speedup':>10}")
    for name, fast, ref, items, rounds in rows:
        t_fast = _time(fast, items, rounds)
        t_ref = _time(ref, items, rounds)
        unit = "us" if t_fast < 1 else "ms"
        scale = 1000.0 if unit == "us" else 1.0
        print(f"{name:<34}{t_fast * scale:>9.2f} {unit}"
              f"{t_ref * scale:>9.2f} {unit}{t_ref / t_fast:>9.1f}x")


if __name__ == "__main__":
    main()
