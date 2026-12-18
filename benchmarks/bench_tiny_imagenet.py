"""Real-dataset benchmark: Tiny ImageNet-200, 64x64 and 200 classes (v0.24).

CIFAR-10/100 (v0.7/v0.23) are both 32x32.  Every threshold in this
repo was calibrated there, and the segment-first dirty queue
(v0.9/v0.20) was mostly hash collisions: at 32x32 a 16x16 window
carries very little signal.  Tiny ImageNet doubles each side
(64x64 JPEGs, 100,000 train + 10,000 val, 200 balanced classes),
which tests two things at once:

  1. Resolution: do the CIFAR radii transfer?  pHash still reduces
     to a 32x32 DCT input, but from 4x the pixels; segment windows
     are the same fractions of a 64x64 image, so the winning window
     pair compares 32x32-ish regions instead of 16x16 ones.
  2. Proxy cleanliness: 200 classes drop the random-pair same-label
     floor to 0.5% (CIFAR-100: 1% fine, CIFAR-10: 10%), so a
     same-label rate is an even tighter duplicate proxy, with
     implied duplicate fraction (r - 0.005) / 0.995.

Method, mirroring bench_cifar100.py:
  1. Stream all 110,000 labelled images (JPEG decode via Pillow);
     aHash/dHash/pHash timed; exact duplicates by file SHA-1 and by
     decoded-grayscale SHA-1; empirical random-pair label floor.
  2. Cross-split (val->train) pairs by Hamming radius (multi-index,
     exact): pairs, val touched, same-label rate, implied duplicates.
  3. Minimum pHash distance val->train: histogram + label agreement.
  4. Within-train / within-val pHash pairs at radius <= 8.
  5. Pixel MAD of flagged pairs by radius band vs random pairs
     (grayscale reloaded on demand, cached).
  6. Segment-first dirty queue on the v0.9 subset shape (1,000 val
     x 10,000 train): pairs at segment <= 2/4/6/8, same-label
     staircase, opponent embedding (coeffs=4, size=16) AUC and
     counts at the v0.14/v0.19 cut-offs.
  7. Planted transforms on 300 real val images: photometric
     (synth.TRANSFORMS) global-pHash recall at radius 8, and crop
     (synth.CROP_TRANSFORMS) segment-distance recall at <= 8 --
     the 64x64 counterpart of the v0.7/v0.8 planted numbers.

The dataset is not bundled. Download tiny-imagenet-200.zip from
http://cs231n.stanford.edu/tiny-imagenet-200.zip, extract, and run
(requires Pillow, the ``images`` extra):

  python3 benchmarks/bench_tiny_imagenet.py /path/to/tiny-imagenet-200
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

from synth import CROP_TRANSFORMS, TRANSFORMS  # noqa: E402
from vision_dedup.datasets import iter_tiny_imagenet  # noqa: E402
from vision_dedup.hashes import (ahash, dhash, hamming, load_grayscale,  # noqa: E402
                                 load_rgb, phash, segment_distance,
                                 segment_hashes)
from vision_dedup.index import MultiIndex  # noqa: E402
from vision_dedup.twostage import segment_match_search  # noqa: E402
from vision_dedup.verify import (  # noqa: E402
    region_opponent_embedding_distance)

HASHERS = {"ahash": ahash, "dhash": dhash, "phash": phash}
RADII = (0, 2, 4, 6, 8, 10, 12)
MAX_RADIUS = {"ahash": 10, "dhash": 10, "phash": 12}
BASE = 0.005
VAL_STRIDE = 10
TRAIN_STRIDE = 10
PLANTED = 300


def quantiles(values, qs=(0.1, 0.25, 0.5, 0.75, 0.9)):
    if not values:
        return [float("nan")] * len(qs)
    s = sorted(values)
    return [s[min(len(s) - 1, int(q * len(s)))] for q in qs]


def implied_dup(rate: float, base: float = BASE) -> float:
    return (rate - base) / (1.0 - base)


def auc(scores, labels) -> float:
    """Mann-Whitney AUC, lower score = more duplicate-like."""
    pos = [s for s, y in zip(scores, labels) if y]
    neg = sorted(s for s, y in zip(scores, labels) if not y)
    if not pos or not neg:
        return float("nan")
    import bisect
    wins = 0.0
    for s in pos:
        lo = bisect.bisect_left(neg, s)
        hi = bisect.bisect_right(neg, s)
        wins += (len(neg) - hi) + 0.5 * (hi - lo)
    return wins / (len(pos) * len(neg))


def main(directory: str) -> None:
    t0 = time.perf_counter()
    labels = {"train": [], "val": []}
    paths = {"train": [], "val": []}
    hashes = {name: {"train": [], "val": []} for name in HASHERS}
    hash_time = Counter()
    load_time = 0.0
    file_seen, gray_seen = {}, {}
    exact_file, exact_gray = Counter(), Counter()
    subset_segments = {"train": {}, "val": {}}
    subset_pos = {"train": {}, "val": {}}
    seg_time = 0.0
    planted_paths = []
    for split, index, label, _wnid, path in iter_tiny_imagenet(directory):
        labels[split].append(label)
        paths[split].append(path)
        with open(path, "rb") as fh:
            digest = hashlib.sha1(fh.read()).digest()
        if digest in file_seen:
            exact_file["cross" if file_seen[digest] != split
                       else split] += 1
        else:
            file_seen[digest] = split
        t = time.perf_counter()
        gray = load_grayscale(path)
        load_time += time.perf_counter() - t
        digest = hashlib.sha1(bytes(
            int(round(min(255.0, max(0.0, v))))
            for row in gray for v in row)).digest()
        if digest in gray_seen:
            exact_gray["cross" if gray_seen[digest] != split
                       else split] += 1
        else:
            gray_seen[digest] = split
        for name, fn in HASHERS.items():
            t = time.perf_counter()
            hashes[name][split].append(fn(gray))
            hash_time[name] += time.perf_counter() - t
        stride = VAL_STRIDE if split == "val" else TRAIN_STRIDE
        if index % stride == 0:
            pos = len(subset_pos[split])
            subset_pos[split][pos] = index
            t = time.perf_counter()
            subset_segments[split][str(pos)] = segment_hashes(gray)
            seg_time += time.perf_counter() - t
        if split == "val" and index % (10000 // PLANTED) == 0 \
                and len(planted_paths) < PLANTED:
            planted_paths.append(path)
    n_train, n_val = len(labels["train"]), len(labels["val"])
    total = n_train + n_val
    print(f"loaded {n_train} train + {n_val} val in "
          f"{time.perf_counter() - t0:.1f}s; JPEG decode "
          f"{load_time / total * 1e3:.2f}ms/image; hash time per "
          f"image: " + ", ".join(
              f"{name} {hash_time[name] / total * 1e6:.0f}us"
              for name in HASHERS) +
          f"; subset segment hashing {seg_time:.1f}s")
    print(f"exact file duplicates: {dict(exact_file) or 'none'}; "
          f"exact decoded-gray duplicates: {dict(exact_gray) or 'none'}")
    rng = random.Random(20261218)
    same = 0
    trials = 200_000
    for _ in range(trials):
        a, b = rng.randrange(n_val), rng.randrange(n_train)
        same += labels["val"][a] == labels["train"][b]
    print(f"random cross pairs: same-label {same / trials:.4f} "
          f"(floor {BASE})")

    gray_cache = {}

    def gray_of(split, i):
        key = (split, i)
        if key not in gray_cache:
            gray_cache[key] = load_grayscale(paths[split][i])
        return gray_cache[key]

    def mad(split_a, i, split_b, j):
        a, b = gray_of(split_a, i), gray_of(split_b, j)
        return sum(abs(x - y) for ra, rb in zip(a, b)
                   for x, y in zip(ra, rb)) / (len(a) * len(a[0]))

    # ---- cross-split pairs by radius
    for name in HASHERS:
        index = MultiIndex()
        for i, value in enumerate(hashes[name]["train"]):
            index.add(value, str(i))
        pairs_by_radius = Counter()
        touched = {r: set() for r in RADII}
        same_by_radius = Counter()
        min_count, min_same = Counter(), Counter()
        band_mad = defaultdict(list)
        for i, value in enumerate(hashes[name]["val"]):
            best, best_same = None, False
            for ref_id, dist in index.search(value, MAX_RADIUS[name]):
                j = int(ref_id)
                for r in RADII:
                    if dist <= r:
                        pairs_by_radius[r] += 1
                        touched[r].add(i)
                        same_by_radius[r] += \
                            labels["val"][i] == labels["train"][j]
                if name == "phash":
                    band = ("<=4" if dist <= 4 else "5-8" if dist <= 8
                            else "9-12")
                    if len(band_mad[band]) < 2000:
                        band_mad[band].append(mad("val", i, "train", j))
                if best is None or dist < best:
                    best = dist
                    best_same = labels["val"][i] == labels["train"][j]
            if name == "phash":
                key = 13 if best is None else best
                min_count[key] += 1
                if best is not None:
                    min_same[key] += best_same
        print(f"\n{name} cross-split val->train:")
        print("  radius  pairs  val touched        same-label  "
              "implied dup")
        for r in RADII:
            if r > MAX_RADIUS[name]:
                continue
            pairs = pairs_by_radius[r]
            if not pairs:
                print(f"  <={r:<3} {pairs:7d}  {len(touched[r]):5d} "
                      f"({len(touched[r]) / n_val:6.2%})  -")
                continue
            rate = same_by_radius[r] / pairs
            print(f"  <={r:<3} {pairs:7d}  {len(touched[r]):5d} "
                  f"({len(touched[r]) / n_val:6.2%})  {rate:.3f}       "
                  f"{implied_dup(rate):.3f}")
        if name == "phash":
            print("  min-distance histogram (13 = none within 12): " +
                  ", ".join(f"{d}:{min_count[d]}"
                            for d in sorted(min_count)))
            print("  NN agreement by min distance:")
            for d in sorted(min_count):
                if d == 13:
                    continue
                print(f"    d={d:<3} n={min_count[d]:5d}  "
                      f"same-label {min_same[d] / min_count[d]:.3f}")
            random_mad = [mad("val", rng.randrange(n_val),
                              "train", rng.randrange(n_train))
                          for _ in range(1000)]
            print("  pixel MAD quantiles q10/25/50/75/90 by band:")
            for band in ("<=4", "5-8", "9-12"):
                qs = quantiles(band_mad[band])
                print(f"    {band:5s} n={len(band_mad[band]):5d}  " +
                      " ".join(f"{q:.1f}" for q in qs))
            qs = quantiles(random_mad)
            print("    random       " + " ".join(f"{q:.1f}" for q in qs))

    # ---- within-split pairs at radius <= 8 (pHash)
    for split in ("train", "val"):
        index = MultiIndex()
        pairs = same_n = 0
        touched = set()
        for i, value in enumerate(hashes["phash"][split]):
            for ref_id, _dist in index.search(value, 8):
                j = int(ref_id)
                pairs += 1
                same_n += labels[split][i] == labels[split][j]
                touched.add(i)
                touched.add(j)
            index.add(value, str(i))
        rate = same_n / pairs if pairs else float("nan")
        print(f"\nwithin-{split} pHash <=8: {pairs} pairs, "
              f"{len(touched)} images touched, same-label {rate:.3f}")

    # ---- segment-first dirty queue, v0.9 subset shape
    t = time.perf_counter()
    result = segment_match_search(subset_segments["val"],
                                  subset_segments["train"],
                                  segment_threshold=8)
    print(f"\nsegment-first subset {len(subset_pos['val'])} val x "
          f"{len(subset_pos['train'])} train: {len(result.matches)} "
          f"pairs at segment <=8 ({time.perf_counter() - t:.1f}s)")
    rgb_cache = {}

    def rgb_of(split, i):
        key = (split, i)
        if key not in rgb_cache:
            rgb_cache[key] = load_rgb(paths[split][i])
        return rgb_cache[key]

    items = []
    for m in result.matches:
        val_g = subset_pos["val"][int(m.query_id)]
        train_g = subset_pos["train"][int(m.reference_id)]
        items.append({
            "segment_distance": m.segment_distance,
            "global_distance": m.global_distance,
            "same": labels["val"][val_g] == labels["train"][train_g],
            "opponent": region_opponent_embedding_distance(
                rgb_of("val", val_g), m.query_window,
                rgb_of("train", train_g), m.reference_window,
                coeffs=4, size=16),
        })
    for threshold in (2, 4, 6, 8):
        sub = [i for i in items if i["segment_distance"] <= threshold]
        if not sub:
            print(f"  segment <={threshold}: 0 pairs")
            continue
        rate = sum(i["same"] for i in sub) / len(sub)
        print(f"  segment <={threshold}: {len(sub)} pairs  "
              f"same-label {rate:.3f}  implied dup "
              f"{implied_dup(rate):.3f}")
    print("  staircase by exact segment distance:")
    for d in sorted({i["segment_distance"] for i in items}):
        sub = [i for i in items if i["segment_distance"] == d]
        rate = sum(i["same"] for i in sub) / len(sub)
        print(f"    d={d:<3} n={len(sub):5d}  same-label {rate:.3f}")
    if items:
        lab = [i["same"] for i in items]
        print(f"  opponent coeffs4/size16 AUC vs same-label: "
              f"{auc([i['opponent'] for i in items], lab):.3f} "
              f"(prevalence {sum(lab) / len(lab):.3f})")
        print(f"  segment distance AUC vs same-label: "
              f"{auc([float(i['segment_distance']) for i in items], lab):.3f}")
        for cutoff in (0.026, 0.035, 0.05, 0.075, 0.10):
            sub = [i for i in items if i["opponent"] <= cutoff]
            if not sub:
                print(f"  opponent <={cutoff}: 0 pairs")
                continue
            rate = sum(i["same"] for i in sub) / len(sub)
            print(f"  opponent <={cutoff}: {len(sub)} pairs  "
                  f"same-label {rate:.3f}  implied dup "
                  f"{implied_dup(rate):.3f}")

    # ---- planted transforms on real val images
    print(f"\nplanted transforms on {len(planted_paths)} val images:")
    base_gray = [load_grayscale(p) for p in planted_paths]
    base_phash = [phash(g) for g in base_gray]
    base_segments = [segment_hashes(g) for g in base_gray]
    for name, fn in TRANSFORMS.items():
        dists = [hamming(base_phash[k], phash(fn(g, 1000 + k)))
                 for k, g in enumerate(base_gray)]
        recall = sum(d <= 8 for d in dists) / len(dists)
        print(f"  photometric {name:16s} pHash<=8 recall {recall:.3f} "
              f"median dist {sorted(dists)[len(dists) // 2]}")
    for name, fn in CROP_TRANSFORMS.items():
        dists = [segment_distance(base_segments[k],
                                  segment_hashes(fn(g, 2000 + k)))
                 for k, g in enumerate(base_gray)]
        recall = sum(d <= 8 for d in dists) / len(dists)
        print(f"  crop {name:16s} segment<=8 recall {recall:.3f} "
              f"median dist {sorted(dists)[len(dists) // 2]}")
    print(f"\ntotal {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
