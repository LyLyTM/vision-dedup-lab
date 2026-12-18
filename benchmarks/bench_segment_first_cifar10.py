"""Segment-first crop-leakage search on real CIFAR-10 (v0.9).

v0.8 measured the structural limit of the two-stage search: hard
crops move the global pHash 18-30 bits, so stage 1 (candidate radius
12) never proposes them -- 86-100% of planted crop pairs were missed.
The only route to crop leakage is indexing the segment representation
directly (segment-first), but at threshold 8 that flooded false
positives on a 1,000 x 5,000 subset (321 pairs, same-label 0.445):
with 1,225 window pairs per image pair, unrelated 32x32 images
collide in some window pair by chance.

This benchmark measures the two defences v0.9 adds, on a larger exact
subset (every 10th test image x every 5th train image =
1,000 x 10,000, all 35 windows indexed, exact multi-index search):

  1. Tighter segment thresholds 0/2/4/6/8 (pHash distances are always
     even): pairs, test images touched, same-label rate, and the
     false-positive rate per million image pairs, extrapolated to the
     full 10,000 x 50,000 cross-split.
  2. Region verification: the winning window pair claims the two
     regions frame the same content, so compare their actual pixels
     (region MAD at 16x16). Sweep the MAD threshold at segment <= 8
     and <= 6 and watch same-label rate vs pairs kept.
  3. The other side of the trade-off, planted: crop transforms of
     300 real test photos -- recall at each segment threshold, and
     recall after region verification, so a defence that also kills
     real crop duplicates is visible as such.
  4. Cost: segment hashing everything in the subset, index size and
     exact distance evaluations vs the 35x35 window-pair brute force.

The dataset is not bundled. Download cifar-10-binary.tar.gz from
https://www.cs.toronto.edu/~kriz/cifar.html, extract, and run:

  python3 benchmarks/bench_segment_first_cifar10.py /path/to/cifar-10-batches-bin
"""
from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

from synth import brightness, crop_frac, noise  # noqa: E402
from vision_dedup.datasets import (cifar10_record_to_gray,  # noqa: E402
                                   iter_cifar10_binary)
from vision_dedup.hashes import hamming, segment_hashes  # noqa: E402
from vision_dedup.twostage import (region_mad,  # noqa: E402
                                   segment_match_search)

TEST_STRIDE = 10    # 1,000 test images
TRAIN_STRIDE = 5    # 10,000 train images
THRESHOLDS = (0, 2, 4, 6, 8)
MAD_THRESHOLDS = (10.0, 15.0, 20.0, 25.0, 30.0, 40.0)


def median(values):
    if not values:
        return float("nan")
    s = sorted(values)
    return s[len(s) // 2]


def summarise(name, pairs, labels):
    """pairs: list of dicts with test/train indices into the subset."""
    touched = len({p["test"] for p in pairs})
    same = (sum(labels["test"][p["test"]] == labels["train"][p["train"]]
                for p in pairs) / len(pairs)) if pairs else float("nan")
    print(f"  {name:34s} {len(pairs):6d} pairs, {touched:5d} test "
          f"({touched / len(labels['test']):.2%}), same-label {same:.3f}")
    return same


def main(directory: str) -> None:
    t0 = time.perf_counter()
    labels = {"train": [], "test": []}
    raw = {"train": [], "test": []}
    segments = {"train": {}, "test": {}}
    seg_time = 0.0
    for split, index, label, gray, pixels in iter_cifar10_binary(directory):
        stride = TEST_STRIDE if split == "test" else TRAIN_STRIDE
        if index % stride:
            continue
        pos = len(labels[split])
        labels[split].append(label)
        raw[split].append(pixels)
        t = time.perf_counter()
        segments[split][str(pos)] = segment_hashes(gray)
        seg_time += time.perf_counter() - t
    n_test, n_train = len(labels["test"]), len(labels["train"])
    n_images = n_test + n_train
    print(f"subset {n_test} test x {n_train} train; segment hashing "
          f"{n_images} images took {seg_time:.1f}s "
          f"({seg_time / n_images * 1e3:.1f} ms/image)")

    # ---- 1. exact segment-first at threshold 8, derive tighter ones
    t = time.perf_counter()
    result = segment_match_search(segments["test"], segments["train"],
                                  segment_threshold=8)
    search_time = time.perf_counter() - t
    brute_evals = n_test * n_train * 35 * 35
    print(f"\nsegment-first search: {result.indexed_windows} windows "
          f"indexed, {result.distance_evals} exact distance evals "
          f"(window-pair brute force {brute_evals}, "
          f"{brute_evals / max(1, result.distance_evals):.0f}x fewer), "
          f"{search_time:.1f}s")

    gray_cache = {"train": {}, "test": {}}

    def gray_of(split, pos):
        if pos not in gray_cache[split]:
            gray_cache[split][pos] = cifar10_record_to_gray(
                bytes([labels[split][pos]]) + raw[split][pos])
        return gray_cache[split][pos]

    pairs = []
    for m in result.matches:
        test_i, train_i = int(m.query_id), int(m.reference_id)
        pairs.append({
            "test": test_i, "train": train_i,
            "seg": m.segment_distance, "glob": m.global_distance,
            "mad": region_mad(gray_of("test", test_i), m.query_window,
                              gray_of("train", train_i),
                              m.reference_window),
            "nmad": region_mad(gray_of("test", test_i), m.query_window,
                               gray_of("train", train_i),
                               m.reference_window, normalize=True),
        })

    print("\ntighter thresholds (exact subset, derived from the "
          "threshold-8 run):")
    subset_pairs = n_test * n_train
    for thr in THRESHOLDS:
        kept = [p for p in pairs if p["seg"] <= thr]
        summarise(f"segment <= {thr}", kept, labels)
        per_million = len(kept) / subset_pairs * 1e6
        print(f"      {per_million:.1f} pairs per 1M image pairs; "
              f"full 10k x 50k extrapolation "
              f"~{per_million * 500:.0f} pairs; region-MAD median "
              f"{median([p['mad'] for p in kept]):.1f}")

    # ---- 2. region verification sweep
    print("\nregion-MAD verification of the winning window pair:")
    for seg_thr in (8, 6, 4):
        base = [p for p in pairs if p["seg"] <= seg_thr]
        same_mads = [p["mad"] for p in base
                     if labels["test"][p["test"]]
                     == labels["train"][p["train"]]]
        diff_mads = [p["mad"] for p in base
                     if labels["test"][p["test"]]
                     != labels["train"][p["train"]]]
        print(f"  segment <= {seg_thr}: {len(base)} pairs, region MAD "
              f"median same-label {median(same_mads):.1f} vs "
              f"diff-label {median(diff_mads):.1f}")
        for mad_thr in MAD_THRESHOLDS:
            kept = [p for p in base if p["mad"] <= mad_thr]
            summarise(f"  segment <= {seg_thr} + MAD <= {mad_thr:.0f}",
                      kept, labels)
        print(f"  segment <= {seg_thr}: normalized region MAD median "
              f"same-label {median([p['nmad'] for p in base if labels['test'][p['test']] == labels['train'][p['train']]]):.1f} vs "
              f"diff-label {median([p['nmad'] for p in base if labels['test'][p['test']] != labels['train'][p['train']]]):.1f}")
        for mad_thr in MAD_THRESHOLDS:
            kept = [p for p in base if p["nmad"] <= mad_thr]
            summarise(f"  segment <= {seg_thr} + nMAD <= {mad_thr:.0f}",
                      kept, labels)

    # How many segment-first pairs could stage 1 (radius 12) propose?
    outside = [p for p in pairs if p["glob"] > 12]
    print(f"\nof {len(pairs)} segment <= 8 pairs, {len(outside)} have "
          f"global distance > 12 (invisible to two-stage stage 1); "
          f"their same-label rate is "
          f"{(sum(labels['test'][p['test']] == labels['train'][p['train']] for p in outside) / len(outside)) if outside else float('nan'):.3f}, "
          f"region-MAD median {median([p['mad'] for p in outside]):.1f}")
    verified_outside = [p for p in outside if p["mad"] <= 20.0]
    summarise("  outside radius 12 + MAD <= 20", verified_outside, labels)
    nverified_outside = [p for p in outside if p["nmad"] <= 20.0]
    summarise("  outside radius 12 + nMAD <= 20", nverified_outside, labels)

    # ---- 3. planted crops: recall per threshold / after verification
    print("\nplanted transforms of 300 real test photos "
          "(segment distance + region MAD vs the source image):")
    transforms = {
        "center75": lambda im: crop_frac(im, .125, .125, .875, .875),
        "corner66": lambda im: crop_frac(im, 0, 0, .66, .66),
        "band70": lambda im: crop_frac(im, 0, 0, 1, .70),
        "center75+bright+noise": lambda im: noise(
            brightness(crop_frac(im, .125, .125, .875, .875), 20), 6, 7),
        "bright+noise (no crop)": lambda im: noise(
            brightness(im, 20), 6, 7),
    }
    sources = []
    for split, index, label, gray, pixels in iter_cifar10_binary(directory):
        if split == "test" and index % 33 == 0 and len(sources) < 300:
            sources.append(gray)
    for name, fn in transforms.items():
        records = []  # (segment distance, region MAD, global distance)
        for gray in sources:
            moved = fn(gray)
            qseg, rseg = segment_hashes(moved), segment_hashes(gray)
            dist, qwin, rwin = min(
                (hamming(q, r), qi, ri)
                for qi, q in enumerate(qseg)
                for ri, r in enumerate(rseg))
            records.append((dist, region_mad(moved, qwin, gray, rwin),
                            hamming(qseg[0], rseg[0]),
                            region_mad(moved, qwin, gray, rwin,
                                       normalize=True)))
        recall = {thr: sum(d <= thr for d, _, _, _ in records)
                  / len(records) for thr in THRESHOLDS}
        verified = {mt: sum(d <= 8 and mad <= mt
                            for d, mad, _, _ in records) / len(records)
                    for mt in (15.0, 20.0, 25.0)}
        nverified = {mt: sum(d <= 8 and nmad <= mt
                             for d, _, _, nmad in records) / len(records)
                     for mt in (10.0, 15.0, 20.0)}
        print(f"  {name:24s} global dist median "
              f"{median([g for _, _, g, _ in records]):.0f}, segment dist "
              f"median {median([d for d, _, _, _ in records]):.0f}, "
              f"region MAD median {median([m for _, m, _, _ in records]):.1f}, "
              f"nMAD median {median([m for _, _, _, m in records]):.1f}")
        print(f"      recall " + "  ".join(
            f"<={thr}: {recall[thr]:.3f}" for thr in THRESHOLDS)
            + " | seg<=8+MAD " + "  ".join(
                f"<={mt:.0f}: {verified[mt]:.3f}" for mt in verified)
            + " | seg<=8+nMAD " + "  ".join(
                f"<={mt:.0f}: {nverified[mt]:.3f}" for mt in nverified))

    print(f"\ntotal {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
