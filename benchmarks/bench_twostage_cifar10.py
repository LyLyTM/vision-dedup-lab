"""Two-stage cross-split search on real CIFAR-10 (v0.8).

v0.7 scanned CIFAR-10 leakage with a single global pHash: radius <= 6
is the high-precision zone (1.85% of test touched, same-label 0.984),
radius <= 8 touches 3.58% at same-label 0.895, and radius >= 10 is
mostly hash collisions. Segment hashing is crop-resistant but costs
~35x a global hash per image, so segment-hashing all 60,000 images to
verify a few thousand candidate pairs is the wrong default.

This benchmark measures the two-stage design in
``vision_dedup.twostage`` end to end on the full dataset:

  Stage 1: global pHash candidates, test -> train, radius <= 12
           (6,917 pairs in v0.7), exact via multi-index.
  Stage 2: segment hashes computed lazily, only for images in a
           candidate pair; keep pairs with segment distance <= 8.

Questions, in order:
  1. Cost: how many images actually need segment hashing, vs 60,000?
  2. Margin: pairs with global distance 9-12 that segment verification
     rescues -- are they duplicates (same label, low pixel MAD) or
     collisions? And how many margin pairs does it reject?
  3. Thresholds: two-stage (segment <= 4/6/8) vs global-only
     (<= 6/8/10/12) on pairs / test images touched / same-label / MAD.
  4. The hard limit, on a subset with exact segment-first search
     (1,000 test x 5,000 train, all windows indexed): segment pairs
     stage 1 can never propose because their global distance > 12.
  5. The same limit planted: crop transforms of 300 real test photos,
     fraction with segment <= 8 but global > 12.

The dataset is not bundled. Download cifar-10-binary.tar.gz from
https://www.cs.toronto.edu/~kriz/cifar.html, extract, and run:

  python3 benchmarks/bench_twostage_cifar10.py /path/to/cifar-10-batches-bin
"""
from __future__ import annotations

import os
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

from synth import blur, brightness, contrast, crop_frac, noise  # noqa: E402
from vision_dedup.datasets import (cifar10_record_to_gray,  # noqa: E402
                                   iter_cifar10_binary)
from vision_dedup.hashes import (hamming, phash, resize_bilinear,  # noqa: E402
                                 segment_distance, segment_hashes)
from vision_dedup.index import MultiIndex  # noqa: E402
from vision_dedup.twostage import (segment_index_search,  # noqa: E402
                                   two_stage_search)

CANDIDATE_RADIUS = 12
SEGMENT_THRESHOLD = 8


def mad(a: bytes, b: bytes) -> float:
    return sum(abs(x - y) for x, y in zip(a, b)) / len(a)


def median(values):
    if not values:
        return float("nan")
    s = sorted(values)
    return s[len(s) // 2]


def summarise(name, pairs, labels, n_test=None):
    """pairs: list of (test_i, train_i, pair_mad)."""
    touched = len({p[0] for p in pairs})
    same = (sum(labels["test"][p[0]] == labels["train"][p[1]]
                for p in pairs) / len(pairs)) if pairs else float("nan")
    mads = [p[2] for p in pairs]
    frac15 = (sum(m < 15 for m in mads) / len(mads)) if mads else float("nan")
    print(f"  {name:28s} {len(pairs):6d} pairs, {touched:5d} test "
          f"({touched / (n_test or len(labels['test'])):.2%}), "
          f"same-label {same:.3f}, "
          f"MAD median {median(mads):.1f}, MAD<15 {frac15:.3f}")
    return touched


def main(directory: str) -> None:
    t0 = time.perf_counter()
    labels = {"train": [], "test": []}
    raw = {"train": [], "test": []}
    global_hash = {"train": {}, "test": {}}
    hash_time = 0.0
    for split, index, label, gray, pixels in iter_cifar10_binary(directory):
        labels[split].append(label)
        raw[split].append(pixels)
        t = time.perf_counter()
        global_hash[split][str(index)] = phash(gray)
        hash_time += time.perf_counter() - t
    n_train, n_test = len(labels["train"]), len(labels["test"])
    print(f"loaded {n_train} train + {n_test} test; global pHash "
          f"{hash_time:.1f}s ({hash_time / (n_train + n_test) * 1e6:.0f} "
          f"us/image)")

    # Lazy segment provider: decode from raw bytes on first use, cache,
    # and account time/calls. This is the only segment hashing the
    # two-stage search is allowed to trigger.
    seg_cache = {"train": {}, "test": {}}
    seg_time = Counter()
    seg_calls = Counter()

    def make_provider(split):
        def provider(item_id):
            i = int(item_id)
            if i not in seg_cache[split]:
                t = time.perf_counter()
                gray = cifar10_record_to_gray(
                    bytes([labels[split][i]]) + raw[split][i])
                seg_cache[split][i] = segment_hashes(gray)
                seg_time[split] += time.perf_counter() - t
                seg_calls[split] += 1
            return seg_cache[split][i]
        return provider

    # ---- 1+2. two-stage search, full cross-split
    print(f"\n== two-stage: global r<={CANDIDATE_RADIUS} candidates, "
          f"segment <={SEGMENT_THRESHOLD} verify")
    result = two_stage_search(
        global_hash["test"], global_hash["train"],
        make_provider("test"), make_provider("train"),
        candidate_radius=CANDIDATE_RADIUS,
        segment_threshold=SEGMENT_THRESHOLD)
    total_seg = seg_calls["test"] + seg_calls["train"]
    per_image = (seg_time["test"] + seg_time["train"]) / total_seg
    print(f"  candidate pairs {result.candidate_pairs}, verified "
          f"{len(result.matches)}, stage-1 distance evals/query "
          f"{result.distance_evals / n_test:.1f} (brute force {n_train})")
    print(f"  segment-hashed {seg_calls['test']} test + "
          f"{seg_calls['train']} train = {total_seg} of "
          f"{n_train + n_test} images ({total_seg / (n_train + n_test):.1%})"
          f" in {seg_time['test'] + seg_time['train']:.1f}s "
          f"({per_image * 1e3:.1f} ms/image); segment-hashing everything "
          f"would take ~{per_image * (n_train + n_test):.0f}s")

    # Re-enumerate candidates for band analysis (segment tuples are all
    # cached now; assert the manual pass reproduces the search result).
    index = MultiIndex()
    for ref_id, value in global_hash["train"].items():
        index.add(value, ref_id)
    cand = []  # (global_d, seg_d, test_i, train_i, mad)
    for test_id, value in global_hash["test"].items():
        j = int(test_id)
        for ref_id, dist in index.search(value, CANDIDATE_RADIUS):
            i = int(ref_id)
            cand.append((dist,
                         segment_distance(seg_cache["test"][j],
                                          seg_cache["train"][i]),
                         j, i, mad(raw["test"][j], raw["train"][i])))
    assert len(cand) == result.candidate_pairs
    manual = {(j, i) for _g, s, j, i, _m in cand if s <= SEGMENT_THRESHOLD}
    assert manual == {(int(m.query_id), int(m.reference_id))
                      for m in result.matches}
    print("  manual candidate pass reproduces two_stage_search exactly")

    print("\n== candidate bands by global distance")
    for lo, hi in ((0, 6), (7, 8), (9, 10), (11, 12)):
        band = [c for c in cand if lo <= c[0] <= hi]
        kept = [c for c in band if c[1] <= SEGMENT_THRESHOLD]
        same_all = (sum(labels["test"][c[2]] == labels["train"][c[3]]
                        for c in band) / len(band)) if band else float("nan")
        same_kept = (sum(labels["test"][c[2]] == labels["train"][c[3]]
                         for c in kept) / len(kept)) if kept else float("nan")
        print(f"  global {lo:2d}-{hi:2d}: {len(band):6d} pairs, "
              f"segment<={SEGMENT_THRESHOLD} keeps {len(kept):6d} "
              f"({len(kept) / len(band):.1%}), same-label "
              f"{same_all:.3f} -> kept {same_kept:.3f}, MAD median "
              f"{median([c[4] for c in band]):.1f} -> kept "
              f"{median([c[4] for c in kept]):.1f}")

    # ---- 3. threshold comparison
    print("\n== global-only vs two-stage thresholds")
    for r in (6, 8, 10, 12):
        summarise(f"global <={r}",
                  [(j, i, m) for g, _s, j, i, m in cand if g <= r], labels)
    touched_global8 = {j for g, _s, j, _i, _m in cand if g <= 8}
    for thr in (4, 6, 8):
        summarise(f"two-stage segment <={thr}",
                  [(j, i, m) for _g, s, j, i, m in cand if s <= thr], labels)
    rescued = [(j, i, m) for g, s, j, i, m in cand
               if g > 8 and s <= SEGMENT_THRESHOLD]
    summarise("rescued (global 9-12, seg<=8)", rescued, labels)
    new_test = {j for j, _i, _m in rescued} - touched_global8
    print(f"  rescued pairs touch {len(new_test)} test images that "
          f"global <=8 never touches")
    rejected = [(j, i, m) for g, s, j, i, m in cand
                if g > 8 and s > SEGMENT_THRESHOLD]
    summarise("rejected margin (global 9-12)", rejected, labels)

    # ---- 4. exact segment-first on a subset: what stage 1 cannot see
    sub_test, sub_train = 1000, 5000
    print(f"\n== exact segment-first subset ({sub_test} test x "
          f"{sub_train} train)")
    for split, count in (("test", sub_test), ("train", sub_train)):
        provider = make_provider(split)
        for i in range(count):
            provider(str(i))
    q_seg = {str(j): seg_cache["test"][j] for j in range(sub_test)}
    r_seg = {str(i): seg_cache["train"][i] for i in range(sub_train)}
    seg_first = segment_index_search(q_seg, r_seg, SEGMENT_THRESHOLD)
    # Exactness spot-check vs brute force on a smaller slice.
    brute = {(j, i) for j in range(100) for i in range(500)
             if segment_distance(q_seg[str(j)], r_seg[str(i)])
             <= SEGMENT_THRESHOLD}
    indexed = {(int(m.query_id), int(m.reference_id)) for m in seg_first
               if int(m.query_id) < 100 and int(m.reference_id) < 500}
    assert brute == indexed, "segment index != brute force on slice"
    print("  segment index == brute force on 100x500 slice (asserted)")
    two_stage_sub = {(j, i) for g, s, j, i, _m in cand
                     if j < sub_test and i < sub_train
                     and s <= SEGMENT_THRESHOLD}
    missed = [m for m in seg_first
              if (int(m.query_id), int(m.reference_id)) not in two_stage_sub]
    print(f"  segment-first pairs {len(seg_first)}, two-stage subset "
          f"pairs {len(two_stage_sub)}, missed by stage 1 "
          f"(global > {CANDIDATE_RADIUS}) {len(missed)}")
    if missed:
        same = sum(labels["test"][int(m.query_id)]
                   == labels["train"][int(m.reference_id)]
                   for m in missed) / len(missed)
        gdist = Counter(min(m.global_distance, 32) for m in missed)
        print(f"  missed pairs same-label {same:.3f}, global distance "
              f"median {median([m.global_distance for m in missed])}, "
              f"segment distance median "
              f"{median([m.segment_distance for m in missed])}, "
              f"global>20: {sum(v for k, v in gdist.items() if k > 20)}"
              f"/{len(missed)}")
        summarise("missed pairs",
                  [(int(m.query_id), int(m.reference_id),
                    mad(raw["test"][int(m.query_id)],
                        raw["train"][int(m.reference_id)]))
                   for m in missed], labels, n_test=sub_test)
    summarise("segment-first subset pairs",
              [(int(m.query_id), int(m.reference_id),
                mad(raw["test"][int(m.query_id)],
                    raw["train"][int(m.reference_id)]))
               for m in seg_first], labels, n_test=sub_test)

    # ---- 5. planted transforms: stage-1 miss rate on real crops
    print("\n== planted transforms of 300 real test photos")
    sample_idx = list(range(0, n_test, n_test // 300))[:300]
    grays = {}
    for j in sample_idx:
        grays[j] = cifar10_record_to_gray(
            bytes([labels["test"][j]]) + raw["test"][j])
    base_seg = {j: segment_hashes(grays[j]) for j in sample_idx}

    def quantise(img, levels=16):
        step = 255.0 / (levels - 1)
        return [[round(v / step) * step for v in row] for row in img]

    transforms = {
        "brightness+25": lambda im, s: brightness(im, 25),
        "contrast1.25": lambda im, s: contrast(im, 1.25),
        "noise_sigma8": lambda im, s: noise(im, 8, s),
        "blur3x3": lambda im, s: blur(im),
        "quantise16": lambda im, s: quantise(im),
        "down16_up32": lambda im, s: resize_bilinear(
            resize_bilinear(im, 16, 16), 32, 32),
        "center_crop75": lambda im, s: crop_frac(im, .125, .125, .875, .875),
        "corner_crop66": lambda im, s: crop_frac(im, 0, 0, .66, .66),
        "wide_band70": lambda im, s: crop_frac(im, 0, .15, 1, .85),
        "crop75+bright+noise":
            lambda im, s: noise(brightness(
                crop_frac(im, .125, .125, .875, .875), 20), 6, s),
    }
    for name, fn in transforms.items():
        g_dists, s_dists = [], []
        for j in sample_idx:
            moved = fn(grays[j], 7000 + j)
            g_dists.append(hamming(global_hash["test"][str(j)],
                                   phash(moved)))
            s_dists.append(segment_distance(base_seg[j],
                                            segment_hashes(moved)))
        seg_ok = [k for k in range(len(sample_idx))
                  if s_dists[k] <= SEGMENT_THRESHOLD]
        missed_planted = [k for k in seg_ok
                          if g_dists[k] > CANDIDATE_RADIUS]
        print(f"  {name:22s} global mean "
              f"{sum(g_dists) / len(g_dists):5.2f}, segment<="
              f"{SEGMENT_THRESHOLD} {len(seg_ok) / len(sample_idx):.3f}, "
              f"of those stage-1 misses (global>{CANDIDATE_RADIUS}) "
              f"{len(missed_planted)}/{len(seg_ok)}")

    print(f"\ntotal {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__.splitlines()[-2])
    main(sys.argv[1])
