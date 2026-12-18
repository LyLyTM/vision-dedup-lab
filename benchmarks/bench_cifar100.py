"""Real-dataset benchmark: CIFAR-100, the cleaner same-label proxy (v0.23).

Every CIFAR-10 number in this repo that says "same-label rate" is a
proxy with a 10% floor: a random pair shares a label one time in
ten, so segment <=8 at same-label 0.455 (v0.9) mixes true duplicates
with label coincidence in unknown proportions.  CIFAR-100 has the
same 32x32 images and split sizes but 100 fine classes (20 coarse
superclasses): the random-pair floor drops to 1% fine / 5% coarse.
If a candidate set's same-fine rate stays high while the floor drops
10x, the pairs are mostly real near-duplicates; if it collapses
toward the floor, the CIFAR-10 number was mostly coincidence.

With duplicates always same-fine and collisions same-fine at the
base rate b, same-fine rate r implies a duplicate fraction of about
(r - b) / (1 - b).  That estimate is only as good as the uniform-
collision assumption (hash collisions plausibly favour visually
similar classes), so fine (b=0.01) and coarse (b=0.05) estimates are
reported side by side as a cross-check: they should roughly agree.

Method, mirroring v0.7 (CIFAR-10) and v0.9/v0.20 (dirty queue):
  1. Stream all 60,000 images; aHash/dHash/pHash, timed; exact
     pixel duplicates by SHA-1; empirical random-pair label floors.
  2. Cross-split pairs by pHash Hamming radius (multi-index, exact):
     pairs, test images touched, same-fine / same-coarse rates,
     implied duplicate fraction.  aHash/dHash up to radius 10.
  3. Minimum pHash distance from each test image into train:
     histogram + fine/coarse agreement by distance.
  4. Within-train / within-test pairs at radius <= 8.
  5. Pixel MAD of flagged pairs by radius band vs random pairs.
  6. Segment-first dirty queue on the v0.9 subset shape (1,000 test
     x 10,000 train, strides 10/5): pairs at segment <= 2/4/6/8,
     same-fine staircase by exact segment distance, and opponent
     embedding (coeffs=4, size=16, the v0.14 cheap config) AUC for
     same-fine plus pair counts at the v0.14/v0.19 cut-offs.

The dataset is not bundled. Download cifar-100-binary.tar.gz from
https://www.cs.toronto.edu/~kriz/cifar.html, extract, and run:

  python3 benchmarks/bench_cifar100.py /path/to/cifar-100-binary
"""
from __future__ import annotations

import hashlib
import os
import random
import sys
import time
from collections import Counter, defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from vision_dedup.datasets import (cifar100_record_to_rgb,  # noqa: E402
                                   iter_cifar100_binary)
from vision_dedup.hashes import (ahash, dhash, hamming, phash,  # noqa: E402
                                 segment_hashes)
from vision_dedup.index import MultiIndex  # noqa: E402
from vision_dedup.twostage import segment_match_search  # noqa: E402
from vision_dedup.verify import (  # noqa: E402
    region_opponent_embedding_distance)

HASHERS = {"ahash": ahash, "dhash": dhash, "phash": phash}
RADII = (0, 2, 4, 6, 8, 10, 12)
MAX_RADIUS = {"ahash": 10, "dhash": 10, "phash": 12}
FINE_BASE = 0.01
COARSE_BASE = 0.05
TEST_STRIDE = 10
TRAIN_STRIDE = 5


def mad(a: bytes, b: bytes) -> float:
    return sum(abs(x - y) for x, y in zip(a, b)) / len(a)


def quantiles(values, qs=(0.1, 0.25, 0.5, 0.75, 0.9)):
    if not values:
        return [float("nan")] * len(qs)
    s = sorted(values)
    return [s[min(len(s) - 1, int(q * len(s)))] for q in qs]


def implied_dup(rate: float, base: float) -> float:
    """Duplicate fraction implied by a same-label rate over its floor."""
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
    fine = {"train": [], "test": []}
    coarse = {"train": [], "test": []}
    raw = {"train": [], "test": []}
    hashes = {name: {"train": [], "test": []} for name in HASHERS}
    hash_time = Counter()
    subset_segments = {"train": {}, "test": {}}
    subset_pos = {"train": {}, "test": {}}  # subset pos -> global index
    seg_time = 0.0
    for split, index, fine_label, coarse_label, gray, pixels in \
            iter_cifar100_binary(directory):
        fine[split].append(fine_label)
        coarse[split].append(coarse_label)
        raw[split].append(pixels)
        for name, fn in HASHERS.items():
            t = time.perf_counter()
            hashes[name][split].append(fn(gray))
            hash_time[name] += time.perf_counter() - t
        stride = TEST_STRIDE if split == "test" else TRAIN_STRIDE
        if index % stride == 0:
            pos = len(subset_pos[split])
            subset_pos[split][pos] = index
            t = time.perf_counter()
            subset_segments[split][str(pos)] = segment_hashes(gray)
            seg_time += time.perf_counter() - t
    n_train, n_test = len(fine["train"]), len(fine["test"])
    print(f"loaded {n_train} train + {n_test} test in "
          f"{time.perf_counter() - t0:.1f}s; hash time per image: " +
          ", ".join(f"{name} {hash_time[name] / 60000 * 1e6:.0f}us"
                    for name in HASHERS) +
          f"; subset segment hashing {seg_time:.1f}s")

    # ---- exact duplicates + empirical label floors
    seen = {}
    exact = Counter()
    for split in ("train", "test"):
        for i, pixels in enumerate(raw[split]):
            key = hashlib.sha1(pixels).digest()
            if key in seen:
                exact["cross" if seen[key] != split else split] += 1
            else:
                seen[key] = split
    print(f"exact pixel duplicates: {dict(exact) or 'none'}")
    rng = random.Random(20261218)
    same_fine = same_coarse = 0
    trials = 200_000
    for _ in range(trials):
        a, b = rng.randrange(n_test), rng.randrange(n_train)
        same_fine += fine["test"][a] == fine["train"][b]
        same_coarse += coarse["test"][a] == coarse["train"][b]
    print(f"random cross pairs: same-fine {same_fine / trials:.4f} "
          f"(floor {FINE_BASE}), same-coarse {same_coarse / trials:.4f} "
          f"(floor {COARSE_BASE})")

    # ---- cross-split pairs by radius
    for name in HASHERS:
        index = MultiIndex()
        for i, value in enumerate(hashes[name]["train"]):
            index.add(value, str(i))
        pairs_by_radius = Counter()
        touched = {r: set() for r in RADII}
        fine_by_radius = Counter()
        coarse_by_radius = Counter()
        min_dist = []
        min_fine = Counter()
        min_coarse = Counter()
        min_count = Counter()
        band_mad = defaultdict(list)
        for i, value in enumerate(hashes[name]["test"]):
            best = None
            best_fine = best_coarse = False
            for ref_id, dist in index.search(value, MAX_RADIUS[name]):
                j = int(ref_id)
                for r in RADII:
                    if dist <= r:
                        pairs_by_radius[r] += 1
                        touched[r].add(i)
                        fine_by_radius[r] += \
                            fine["test"][i] == fine["train"][j]
                        coarse_by_radius[r] += \
                            coarse["test"][i] == coarse["train"][j]
                if name == "phash":
                    band = ("<=4" if dist <= 4 else "5-8" if dist <= 8
                            else "9-12")
                    if len(band_mad[band]) < 4000:
                        band_mad[band].append(
                            mad(raw["test"][i], raw["train"][j]))
                if best is None or dist < best:
                    best = dist
                    best_fine = fine["test"][i] == fine["train"][j]
                    best_coarse = coarse["test"][i] == coarse["train"][j]
            if name == "phash":
                if best is None:
                    # No train hash within radius 12: exact NN by brute
                    # force would cost 50k evals; record as >12.
                    min_dist.append(13)
                    min_count[13] += 1
                else:
                    min_dist.append(best)
                    min_count[best] += 1
                    min_fine[best] += best_fine
                    min_coarse[best] += best_coarse
        print(f"\n{name} cross-split test->train:")
        print("  radius  pairs  test touched      same-fine  same-coarse"
              "  implied dup (fine/coarse)")
        for r in RADII:
            if r > MAX_RADIUS[name]:
                continue
            pairs = pairs_by_radius[r]
            if not pairs:
                print(f"  <={r:<3} {pairs:7d}  {len(touched[r]):5d} "
                      f"({len(touched[r]) / n_test:6.2%})  -")
                continue
            fr = fine_by_radius[r] / pairs
            cr = coarse_by_radius[r] / pairs
            print(f"  <={r:<3} {pairs:7d}  {len(touched[r]):5d} "
                  f"({len(touched[r]) / n_test:6.2%})  {fr:.3f}      "
                  f"{cr:.3f}       {implied_dup(fr, FINE_BASE):.3f} / "
                  f"{implied_dup(cr, COARSE_BASE):.3f}")
        if name == "phash":
            print("  min-distance histogram (13 = none within 12): " +
                  ", ".join(f"{d}:{min_count[d]}"
                            for d in sorted(min_count)))
            print("  NN agreement by min distance:")
            for d in sorted(min_count):
                if d == 13:
                    continue
                print(f"    d={d:<3} n={min_count[d]:5d}  "
                      f"fine {min_fine[d] / min_count[d]:.3f}  "
                      f"coarse {min_coarse[d] / min_count[d]:.3f}")
            random_mad = [mad(raw["test"][rng.randrange(n_test)],
                              raw["train"][rng.randrange(n_train)])
                          for _ in range(2000)]
            print("  pixel MAD quantiles q10/25/50/75/90 by band:")
            for band in ("<=4", "5-8", "9-12"):
                qs = quantiles(band_mad[band])
                print(f"    {band:5s} n={len(band_mad[band]):5d}  " +
                      " ".join(f"{q:.1f}" for q in qs))
            qs = quantiles(random_mad)
            print("    random       " + " ".join(f"{q:.1f}" for q in qs))

    # ---- within-split pairs at radius <= 8 (pHash)
    for split in ("train", "test"):
        index = MultiIndex()
        pairs = same_f = 0
        touched = set()
        for i, value in enumerate(hashes["phash"][split]):
            for ref_id, _dist in index.search(value, 8):
                j = int(ref_id)
                pairs += 1
                same_f += fine[split][i] == fine[split][j]
                touched.add(i)
                touched.add(j)
            index.add(value, str(i))
        rate = same_f / pairs if pairs else float("nan")
        print(f"\nwithin-{split} pHash <=8: {pairs} pairs, "
              f"{len(touched)} images touched, same-fine {rate:.3f}")

    # ---- segment-first dirty queue on the v0.9 subset shape
    t = time.perf_counter()
    result = segment_match_search(subset_segments["test"],
                                  subset_segments["train"],
                                  segment_threshold=8)
    print(f"\nsegment-first subset {len(subset_pos['test'])} test x "
          f"{len(subset_pos['train'])} train: {len(result.matches)} "
          f"pairs at segment <=8 ({time.perf_counter() - t:.1f}s)")
    rgb_cache = {}

    def rgb_of(split, global_index):
        key = (split, global_index)
        if key not in rgb_cache:
            rgb_cache[key] = cifar100_record_to_rgb(
                bytes([coarse[split][global_index],
                       fine[split][global_index]])
                + raw[split][global_index])
        return rgb_cache[key]

    items = []
    for m in result.matches:
        test_g = subset_pos["test"][int(m.query_id)]
        train_g = subset_pos["train"][int(m.reference_id)]
        items.append({
            "segment_distance": m.segment_distance,
            "global_distance": m.global_distance,
            "same_fine": fine["test"][test_g] == fine["train"][train_g],
            "same_coarse": (coarse["test"][test_g]
                            == coarse["train"][train_g]),
            "opponent": region_opponent_embedding_distance(
                rgb_of("test", test_g), m.query_window,
                rgb_of("train", train_g), m.reference_window,
                coeffs=4, size=16),
        })
    for threshold in (2, 4, 6, 8):
        sub = [i for i in items if i["segment_distance"] <= threshold]
        if not sub:
            print(f"  segment <={threshold}: 0 pairs")
            continue
        fr = sum(i["same_fine"] for i in sub) / len(sub)
        cr = sum(i["same_coarse"] for i in sub) / len(sub)
        print(f"  segment <={threshold}: {len(sub)} pairs  "
              f"same-fine {fr:.3f}  same-coarse {cr:.3f}  "
              f"implied dup {implied_dup(fr, FINE_BASE):.3f} / "
              f"{implied_dup(cr, COARSE_BASE):.3f}")
    print("  staircase by exact segment distance:")
    for d in sorted({i["segment_distance"] for i in items}):
        sub = [i for i in items if i["segment_distance"] == d]
        fr = sum(i["same_fine"] for i in sub) / len(sub)
        print(f"    d={d:<3} n={len(sub):5d}  same-fine {fr:.3f}")
    labels = [i["same_fine"] for i in items]
    print(f"  opponent coeffs4/size16 AUC vs same-fine: "
          f"{auc([i['opponent'] for i in items], labels):.3f} "
          f"(prevalence {sum(labels) / len(labels):.3f})")
    print(f"  segment distance AUC vs same-fine: "
          f"{auc([float(i['segment_distance']) for i in items], labels):.3f}")
    for cutoff in (0.026, 0.035, 0.05, 0.075, 0.10):
        sub = [i for i in items if i["opponent"] <= cutoff]
        if not sub:
            print(f"  opponent <={cutoff}: 0 pairs")
            continue
        fr = sum(i["same_fine"] for i in sub) / len(sub)
        print(f"  opponent <={cutoff}: {len(sub)} pairs  "
              f"same-fine {fr:.3f}  implied dup "
              f"{implied_dup(fr, FINE_BASE):.3f}")
    print(f"\ntotal {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
