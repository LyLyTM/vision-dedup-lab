"""Real-dataset benchmark: CIFAR-10 train/test leakage scan.

Every earlier benchmark in this repo used synthetic images. This one
runs the scanner on a real public dataset with *known* leakage:
Barz & Denzler (2020, "Do We Train on Test Data? Purging CIFAR of
Near-Duplicates", J. Imaging 6(6):41) manually verified, via CNN
feature nearest neighbours, that 3.3% of CIFAR-10 test images have a
duplicate in the training set (286 test images) plus 39 duplicates
within the test set itself. The question here: how much of that does
a zero-dependency 64-bit perceptual hash see, at what radius, and
where does it start hallucinating pairs that are not duplicates?

Method, in order:
  1. Stream all 60,000 images, hash with aHash/dHash/pHash, time it.
  2. Exact duplicates by raw pixel bytes (SHA-1), per split and cross.
  3. Cross-split pairs by Hamming radius (multi-index, exact),
     test images touched, same-label rate.
  4. Minimum pHash distance from each test image into train:
     histogram + nearest-neighbour label agreement by distance.
  5. Within-train / within-test pairs at radius <= 8.
  6. Pixel-space verification: mean absolute pixel difference (MAD)
     of the pairs the hash flags, vs random pairs. A hash pair with
     MAD ~ 40 is a hash collision, not a duplicate.
  7. Multi-index vs brute force on a subset (asserted identical),
     and distance evaluations per query at full scale.
  8. Duplicate transforms applied to real test photos (brightness,
     noise, blur, quantise, downscale, crops): global pHash vs
     segment hash recall, plus segment false-positive rate between
     different real images.

The dataset is not bundled. Download cifar-10-binary.tar.gz from
https://www.cs.toronto.edu/~kriz/cifar.html, extract, and run:

  python3 benchmarks/bench_cifar10.py /path/to/cifar-10-batches-bin
"""
from __future__ import annotations

import hashlib
import os
import random
import sys
import time
from collections import Counter, defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

from synth import blur, brightness, contrast, crop_frac, noise  # noqa: E402
from vision_dedup.datasets import iter_cifar10_binary  # noqa: E402
from vision_dedup.hashes import (ahash, dhash, hamming, phash,  # noqa: E402
                                 resize_bilinear, segment_distance,
                                 segment_hashes)
from vision_dedup.index import MultiIndex  # noqa: E402

HASHERS = {"ahash": ahash, "dhash": dhash, "phash": phash}
RADII = (0, 2, 4, 6, 8, 10, 12)
# Radius 12 makes the multi-index enumerate 697 variants per 16-bit
# block; that is worth it for pHash (the headline scan) but the two
# cheaper hashes only need the table up to 10.
MAX_RADIUS = {"ahash": 10, "dhash": 10, "phash": 12}


def mad(a: bytes, b: bytes) -> float:
    """Mean absolute per-channel pixel difference of two raw images."""
    return sum(abs(x - y) for x, y in zip(a, b)) / len(a)


def quantiles(values, qs=(0.1, 0.25, 0.5, 0.75, 0.9)):
    if not values:
        return [float("nan")] * len(qs)
    s = sorted(values)
    return [s[min(len(s) - 1, int(q * len(s)))] for q in qs]


def main(directory: str) -> None:
    t0 = time.perf_counter()
    labels = {"train": [], "test": []}
    raw = {"train": [], "test": []}
    hashes = {name: {"train": [], "test": []} for name in HASHERS}
    hash_time = Counter()
    for split, _index, label, gray, pixels in iter_cifar10_binary(directory):
        labels[split].append(label)
        raw[split].append(pixels)
        for name, fn in HASHERS.items():
            t = time.perf_counter()
            hashes[name][split].append(fn(gray))
            hash_time[name] += time.perf_counter() - t
    n_train, n_test = len(labels["train"]), len(labels["test"])
    print(f"loaded {n_train} train + {n_test} test in "
          f"{time.perf_counter() - t0:.1f}s")
    for name in HASHERS:
        per = hash_time[name] / (n_train + n_test) * 1e6
        print(f"  {name}: {per:.0f} us/image, "
              f"{hash_time[name]:.1f}s for 60k")

    # ---- 2. exact duplicates by raw pixels
    print("\n== exact pixel duplicates (SHA-1 of RGB bytes)")
    seen = {}
    exact = Counter()
    for split in ("train", "test"):
        for i, pixels in enumerate(raw[split]):
            key = hashlib.sha1(pixels).digest()
            if key in seen:
                prev_split, _ = seen[key]
                exact["cross" if prev_split != split
                      else f"within-{split}"] += 1
            else:
                seen[key] = (split, i)
    print(f"  extra copies: {dict(exact) or 'none'}")

    # ---- 3. cross-split pairs by radius, per hash
    print("\n== cross-split (test -> train) pairs by Hamming radius")
    cross_pairs = {}   # hash name -> list of (dist, test_i, train_i)
    for name in HASHERS:
        index = MultiIndex()
        for i, h in enumerate(hashes[name]["train"]):
            index.add(h, str(i))
        pairs = []
        for j, h in enumerate(hashes[name]["test"]):
            for item_id, d in index.search(h, MAX_RADIUS[name]):
                pairs.append((d, j, int(item_id)))
        cross_pairs[name] = pairs
        print(f"  {name}: distance evals/query "
              f"{index.distance_evals / n_test:.1f} (brute force "
              f"{n_train})")
        for r in RADII:
            if r > MAX_RADIUS[name]:
                continue
            sel = [p for p in pairs if p[0] <= r]
            touched = len({p[1] for p in sel})
            same = (sum(labels["test"][p[1]] == labels["train"][p[2]]
                        for p in sel) / len(sel)) if sel else float("nan")
            print(f"    r<={r:2d}: {len(sel):6d} pairs, {touched:5d} test "
                  f"images ({touched / n_test:.2%}), same-label {same:.3f}")

    # ---- 4. nearest train neighbour per test image (pHash)
    print("\n== pHash nearest train neighbour per test image")
    nearest = {}
    for d, j, i in cross_pairs["phash"]:
        if j not in nearest or d < nearest[j][0]:
            nearest[j] = (d, i)
    hist = Counter(d for d, _ in nearest.values())
    print("  min-distance histogram (only test images with a neighbour "
          f"<= {max(RADII)}; {n_test - len(nearest)} have none):")
    print("   ", {d: hist[d] for d in sorted(hist)})
    for lo, hi in ((0, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12)):
        sel = [(j, i) for j, (d, i) in nearest.items() if lo <= d <= hi]
        if sel:
            agree = sum(labels["test"][j] == labels["train"][i]
                        for j, i in sel) / len(sel)
            print(f"    dist {lo}-{hi}: {len(sel):5d} test images, "
                  f"nearest-label agreement {agree:.3f}")

    # ---- 5. within-split pairs at radius <= 8 (pHash)
    print("\n== within-split pHash pairs, radius <= 8")
    for split in ("train", "test"):
        index = MultiIndex()
        for i, h in enumerate(hashes["phash"][split]):
            index.add(h, str(i))
        pairs = set()
        for j, h in enumerate(hashes["phash"][split]):
            for item_id, _d in index.search(h, 8):
                i = int(item_id)
                if i != j:
                    pairs.add((min(i, j), max(i, j)))
        touched = len({x for p in pairs for x in p})
        same = (sum(labels[split][a] == labels[split][b]
                    for a, b in pairs) / len(pairs)) if pairs else float("nan")
        print(f"  {split}: {len(pairs)} pairs touching {touched} images, "
              f"same-label {same:.3f}, "
              f"evals/query {index.distance_evals / len(labels[split]):.1f}")

    # ---- 6. pixel-space verification of flagged pairs
    print("\n== pixel MAD of cross-split pHash pairs (0 = identical)")
    rng = random.Random(20261218)
    rand_mad = [mad(raw["test"][rng.randrange(n_test)],
                    raw["train"][rng.randrange(n_train)])
                for _ in range(2000)]
    print(f"  random pairs: MAD median {quantiles(rand_mad, (0.5,))[0]:.1f}, "
          f"p10 {quantiles(rand_mad, (0.1,))[0]:.1f}")
    for lo, hi in ((0, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12)):
        sel = [p for p in cross_pairs["phash"] if lo <= p[0] <= hi]
        if not sel:
            continue
        sample = sel if len(sel) <= 3000 else rng.sample(sel, 3000)
        mads = [mad(raw["test"][j], raw["train"][i]) for _d, j, i in sample]
        q = quantiles(mads)
        frac5 = sum(m < 5 for m in mads) / len(mads)
        frac15 = sum(m < 15 for m in mads) / len(mads)
        print(f"  dist {lo}-{hi}: {len(sel):6d} pairs, MAD "
              f"p10/p25/med/p75/p90 = "
              + "/".join(f"{v:.1f}" for v in q)
              + f", MAD<5 {frac5:.3f}, MAD<15 {frac15:.3f}")

    # ---- 7. multi-index == brute force on a subset
    print("\n== multi-index vs brute force (1000 test x 5000 train, r=10)")
    sub_index = MultiIndex()
    for i in range(5000):
        sub_index.add(hashes["phash"]["train"][i], str(i))
    for j in range(1000):
        h = hashes["phash"]["test"][j]
        fast = {(int(i), d) for i, d in sub_index.search(h, 10)}
        slow = {(i, d) for i in range(5000)
                if (d := hamming(h, hashes["phash"]["train"][i])) <= 10}
        assert fast == slow, f"mismatch at test {j}"
    print(f"  identical on all 1000 queries; evals/query "
          f"{sub_index.distance_evals / 1000:.1f} vs brute force 5000")

    # ---- 8. transforms of real photos: global vs segment
    print("\n== transforms of 300 real test photos")
    # Re-read the test grays for an evenly spaced sample.
    sample_idx = list(range(0, n_test, n_test // 300))[:300]
    wanted = set(sample_idx)
    grays = {}
    for split, index_i, _label, gray, _px in iter_cifar10_binary(directory):
        if split == "test" and index_i in wanted:
            grays[index_i] = gray
    assert len(grays) == 300

    def quantise(img, levels=16):
        step = 255.0 / (levels - 1)
        return [[round(v / step) * step for v in row] for row in img]

    def down_up(img):
        return resize_bilinear(resize_bilinear(img, 16, 16), 32, 32)

    transforms = {
        "brightness+25": lambda im, s: brightness(im, 25),
        "contrast1.25": lambda im, s: contrast(im, 1.25),
        "noise_sigma8": lambda im, s: noise(im, 8, s),
        "blur3x3": lambda im, s: blur(im),
        "quantise16": lambda im, s: quantise(im),
        "down16_up32": lambda im, s: down_up(im),
        "center_crop75": lambda im, s: crop_frac(im, .125, .125, .875, .875),
        "corner_crop66": lambda im, s: crop_frac(im, 0, 0, .66, .66),
        "wide_band70": lambda im, s: crop_frac(im, 0, .15, 1, .85),
        "crop75+bright+noise":
            lambda im, s: noise(brightness(
                crop_frac(im, .125, .125, .875, .875), 20), 6, s),
    }
    crop_names = [n for n in transforms if "crop" in n or "band" in n]
    base_seg = {i: segment_hashes(grays[i]) for i in sample_idx}
    for name, fn in transforms.items():
        dists = []
        seg_dists = []
        for i in sample_idx:
            moved = fn(grays[i], 7000 + i)
            dists.append(hamming(hashes["phash"]["test"][i], phash(moved)))
            if name in crop_names:
                seg_dists.append(segment_distance(base_seg[i],
                                                  segment_hashes(moved)))
        line = (f"  {name:22s} global mean {sum(dists) / len(dists):5.2f} "
                f"recall@8 {sum(d <= 8 for d in dists) / len(dists):.3f} "
                f"recall@10 {sum(d <= 10 for d in dists) / len(dists):.3f}")
        if seg_dists:
            line += (f" | segment mean {sum(seg_dists) / len(seg_dists):5.2f} "
                     f"recall@8 "
                     f"{sum(d <= 8 for d in seg_dists) / len(seg_dists):.3f}")
        print(line)

    # Segment false positives between different real images.
    fp = 0
    total = 0
    min_dists = []
    for a_pos, i in enumerate(sample_idx):
        best = 65
        for j in sample_idx[a_pos + 1:]:
            d = segment_distance(base_seg[i], base_seg[j])
            best = min(best, d)
            total += 1
            fp += d <= 8
        if best < 65:
            min_dists.append(best)
    print(f"  segment FP between different photos: {fp}/{total} pairs "
          f"<= 8 ({fp / total:.4f}); per-image min segment distance "
          f"mean {sum(min_dists) / len(min_dists):.2f}, "
          f"min {min(min_dists)}")
    glob_min = []
    for a_pos, i in enumerate(sample_idx[:-1]):
        glob_min.append(min(
            hamming(hashes["phash"]["test"][i], hashes["phash"]["test"][j])
            for j in sample_idx[a_pos + 1:]))
    print(f"  global pHash FP between different photos: "
          f"{sum(d <= 8 for d in glob_min)}/{len(glob_min)} images have a "
          f"neighbour <= 8 in-sample; min-distance mean "
          f"{sum(glob_min) / len(glob_min):.2f}, min {min(glob_min)}")

    print(f"\ntotal {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__.splitlines()[-2])
    main(sys.argv[1])
