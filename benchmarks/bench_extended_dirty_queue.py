"""Extended-ladder (76 windows) dirty queue on real CIFAR-10 (v0.27).

v0.26 showed the extended ladder lifts planted off-centre crop
segment recall@8 from ~0.26 to ~0.99, at random-pair FPR<=8 of
1-2/4,000 vs 0-1/4,000.  That FPR was measured on 4,000 random
pairs; the question that decides whether the ladder is usable for
leakage scanning is what it does to the real candidate queue:
segment-first search over a large cross-split subset, where every
extra window pair is another chance for unrelated 32x32 images to
collide (the v0.9 standard-ladder queue was 701 pairs at same-label
0.455 on this exact subset).

This benchmark reruns that exact subset (every 10th test image x
every 5th train image = 1,000 x 10,000) with the 76-window extended
ladder, hashing each image once.  Because the standard 35 windows
are a prefix of the extended ladder, the standard-ladder queue is
recovered from the same run: extended distance <= standard distance
for every pair, so every standard pair at <= 8 is inside the
extended <= 8 result, and its standard distance is recomputed from
the 35-hash prefixes.

Measured:
  1. Queue size / test images touched / same-label rate at segment
     <= 4/6/8 for both ladders, extrapolated to full 10k x 50k.
  2. How many extended-queue pairs are new (standard distance > 8),
     their same-label rate, and how often the winning window is one
     of the 41 appended grid windows.
  3. Verification of the extended queue with the v0.27 windows=
     plumbing: opponent DCT embedding (coeffs=4, size=16, the v0.14
     cheap configuration) and nMAD16 on the winning window pair --
     AUC against the same-label proxy and pairs kept at the
     calibrated cut-offs 0.026 / 0.035 / 0.075, for the full queue
     and for the new-pairs-only slice.
  4. Cost: hashing time per image, indexed windows, exact distance
     evaluations vs window-pair brute force.

The dataset is not bundled.  Download cifar-10-binary.tar.gz from
https://www.cs.toronto.edu/~kriz/cifar.html, extract, and run:

  python3 benchmarks/bench_extended_dirty_queue.py /path/to/cifar-10-batches-bin
"""
from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from vision_dedup.datasets import (cifar10_record_to_gray,  # noqa: E402
                                   cifar10_record_to_rgb,
                                   iter_cifar10_binary)
from vision_dedup.hashes import (EXTENDED_SEGMENT_WINDOWS,  # noqa: E402
                                 SEGMENT_WINDOWS, segment_distance,
                                 segment_hashes)
from vision_dedup.thresholds import auc_lower_is_positive  # noqa: E402
from vision_dedup.twostage import (region_mad,  # noqa: E402
                                   segment_match_search)
from vision_dedup.verify import (  # noqa: E402
    region_opponent_embedding_distance)

TEST_STRIDE = 10    # 1,000 test images (same subset as v0.9/v0.20)
TRAIN_STRIDE = 5    # 10,000 train images
N_STD = len(SEGMENT_WINDOWS)
OPP_CUTOFFS = (0.026, 0.035, 0.075)


def summarise(name, pairs, labels):
    touched = len({p["test"] for p in pairs})
    same = (sum(p["same"] for p in pairs) / len(pairs)
            if pairs else float("nan"))
    print(f"  {name:38s} {len(pairs):6d} pairs, {touched:5d} test "
          f"({touched / len(labels['test']):.2%}), same-label {same:.3f}")
    return same


def main(directory: str) -> None:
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
        segments[split][str(pos)] = segment_hashes(
            gray, windows=EXTENDED_SEGMENT_WINDOWS)
        seg_time += time.perf_counter() - t
    n_test, n_train = len(labels["test"]), len(labels["train"])
    n_images = n_test + n_train
    print(f"subset {n_test} test x {n_train} train; extended "
          f"({len(EXTENDED_SEGMENT_WINDOWS)} windows) segment hashing "
          f"{n_images} images took {seg_time:.1f}s "
          f"({seg_time / n_images * 1e3:.1f} ms/image)")

    t = time.perf_counter()
    result = segment_match_search(segments["test"], segments["train"],
                                  segment_threshold=8)
    search_time = time.perf_counter() - t
    brute_evals = n_test * n_train * len(EXTENDED_SEGMENT_WINDOWS) ** 2
    print(f"\nextended segment-first search: {result.indexed_windows} "
          f"windows indexed, {result.distance_evals} exact distance "
          f"evals (window-pair brute force {brute_evals}, "
          f"{brute_evals / max(1, result.distance_evals):.0f}x fewer), "
          f"{search_time:.1f}s")

    gray_cache = {"train": {}, "test": {}}
    rgb_cache = {"train": {}, "test": {}}

    def record(split, pos):
        return bytes([labels[split][pos]]) + raw[split][pos]

    def gray_of(split, pos):
        if pos not in gray_cache[split]:
            gray_cache[split][pos] = cifar10_record_to_gray(
                record(split, pos))
        return gray_cache[split][pos]

    def rgb_of(split, pos):
        if pos not in rgb_cache[split]:
            rgb_cache[split][pos] = cifar10_record_to_rgb(
                record(split, pos))
        return rgb_cache[split][pos]

    t = time.perf_counter()
    pairs = []
    for m in result.matches:
        test_i, train_i = int(m.query_id), int(m.reference_id)
        std_dist = segment_distance(
            segments["test"][m.query_id][:N_STD],
            segments["train"][m.reference_id][:N_STD])
        pairs.append({
            "test": test_i, "train": train_i,
            "ext": m.segment_distance, "std": std_dist,
            "glob": m.global_distance,
            "same": labels["test"][test_i] == labels["train"][train_i],
            "ext_win": (m.query_window >= N_STD
                        or m.reference_window >= N_STD),
            "opp": region_opponent_embedding_distance(
                rgb_of("test", test_i), m.query_window,
                rgb_of("train", train_i), m.reference_window,
                coeffs=4, size=16, windows=EXTENDED_SEGMENT_WINDOWS),
            "nmad": region_mad(
                gray_of("test", test_i), m.query_window,
                gray_of("train", train_i), m.reference_window,
                size=16, normalize=True,
                windows=EXTENDED_SEGMENT_WINDOWS),
        })
    print(f"verification features for {len(pairs)} pairs: "
          f"{time.perf_counter() - t:.1f}s")

    subset_pairs = n_test * n_train
    print("\nqueue by ladder and threshold (exact subset):")
    for thr in (4, 6, 8):
        std = [p for p in pairs if p["std"] <= thr]
        ext = [p for p in pairs if p["ext"] <= thr]
        summarise(f"standard 35w segment <= {thr}", std, labels)
        summarise(f"extended 76w segment <= {thr}", ext, labels)
        print(f"      full 10k x 50k extrapolation: standard "
              f"~{len(std) / subset_pairs * 500e6:.0f} pairs, extended "
              f"~{len(ext) / subset_pairs * 500e6:.0f} pairs")

    ext8 = [p for p in pairs if p["ext"] <= 8]
    new8 = [p for p in ext8 if p["std"] > 8]
    print("\nwhat the 41 appended windows add at <= 8:")
    summarise("new pairs (standard distance > 8)", new8, labels)
    print(f"  winning window is an appended grid window in "
          f"{sum(p['ext_win'] for p in ext8)}/{len(ext8)} extended "
          f"pairs ({sum(p['ext_win'] for p in new8)}/{len(new8)} of "
          f"the new ones)")
    for d in (0, 2, 4, 6, 8):
        rung = [p for p in ext8 if p["ext"] == d]
        if rung:
            summarise(f"extended distance == {d}", rung, labels)

    print("\nverification of the extended <= 8 queue "
          "(opponent c4/s16, nMAD16 on winning windows):")
    for name, group in (("full extended queue", ext8),
                        ("new pairs only", new8),
                        ("standard queue", [p for p in pairs
                                            if p["std"] <= 8])):
        if not group or len({p["same"] for p in group}) < 2:
            print(f"  {name}: {len(group)} pairs, single-class, "
                  f"no AUC")
            continue
        def auc(key):
            return auc_lower_is_positive(
                [p[key] for p in group if p["same"]],
                [p[key] for p in group if not p["same"]])
        print(f"  {name}: {len(group)} pairs, opponent AUC "
              f"{auc('opp'):.3f}, nMAD AUC {auc('nmad'):.3f}")
        for cut in OPP_CUTOFFS:
            kept = [p for p in group if p["opp"] <= cut]
            summarise(f"  opponent <= {cut}", kept, labels)
        kept = [p for p in group if p["nmad"] <= 15.0]
        summarise("  nMAD16 <= 15", kept, labels)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
