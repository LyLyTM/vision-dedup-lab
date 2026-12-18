"""Extended-ladder (76 windows) dirty queue on Tiny ImageNet (v0.29).

v0.27 measured the extended ladder's real candidate queue on
CIFAR-10 (32x32, 10 classes): segment <= 8 grew 701 -> 2,116 pairs
on the 1,000 x 10,000 subset, same-label 0.455 -> 0.362, and
opponent verification still cut it cleanly.  Two things could make
Tiny ImageNet-200 (64x64 JPEGs, 200 classes) behave differently:

* More pixels per window could make window hashes more distinctive,
  so the 41 appended grid windows might add proportionally fewer
  collisions -- or JPEG artefacts could do the opposite.
* The same-label floor is 0.005, not 0.10, and v0.24's standard
  queue was only 271 pairs with 7 same-label, so every rate here is
  small-count noisy.  Rates are therefore reported with the v0.29
  implied-duplicate estimate and its Wilson interval
  (``implied_duplicate_fraction``), not as bare fractions.  The
  proxy is known to undercount here: all 27 exact duplicates in
  v0.24 carried different labels.

This reruns the exact v0.24 subset shape (every 10th val image x
every 10th train image = 1,000 x 10,000) with the 76-window ladder,
hashing each image once; the standard queue is recovered from the
35-hash prefixes, as in v0.27.

Measured:
  1. Queue size / val images touched / same-label rate + implied
     duplicate fraction with CI at segment <= 4/6/8, both ladders,
     extrapolated to full 10k val x 100k train.
  2. New pairs added by the grid windows, winning-window share,
     distance staircase.
  3. Opponent (coeffs=4, size=16) and nMAD16 verification of the
     extended queue: AUC vs the same-label proxy and pairs kept at
     cut-offs 0.026 / 0.035 / 0.075 / 0.10, full queue and new-only.
  4. Cost: hashing time per image, indexed windows, exact evals.

The dataset is not bundled.  Download tiny-imagenet-200.zip from
http://cs231n.stanford.edu/tiny-imagenet-200.zip, extract, and run
(requires Pillow, the ``images`` extra):

  python3 benchmarks/bench_extended_tiny_queue.py /path/to/tiny-imagenet-200
"""
from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from vision_dedup.datasets import iter_tiny_imagenet  # noqa: E402
from vision_dedup.hashes import (EXTENDED_SEGMENT_WINDOWS,  # noqa: E402
                                 SEGMENT_WINDOWS, load_grayscale,
                                 load_rgb, segment_distance,
                                 segment_hashes)
from vision_dedup.thresholds import (auc_lower_is_positive,  # noqa: E402
                                     implied_duplicate_fraction)
from vision_dedup.twostage import (region_mad,  # noqa: E402
                                   segment_match_search)
from vision_dedup.verify import (  # noqa: E402
    region_opponent_embedding_distance)

VAL_STRIDE = 10     # 1,000 val images (same subset shape as v0.24)
TRAIN_STRIDE = 10   # 10,000 train images
N_STD = len(SEGMENT_WINDOWS)
BASE = 0.005        # 200 balanced classes
OPP_CUTOFFS = (0.026, 0.035, 0.075, 0.10)


def summarise(name, pairs, n_val):
    touched = len({p["val"] for p in pairs})
    if not pairs:
        print(f"  {name:38s}      0 pairs")
        return
    same = sum(p["same"] for p in pairs)
    est = implied_duplicate_fraction(same, len(pairs), BASE)
    print(f"  {name:38s} {len(pairs):6d} pairs, {touched:5d} val "
          f"({touched / n_val:.2%}), same-label {est.rate:.3f} "
          f"({same}), implied dup {est.implied:.3f} "
          f"[{est.ci_low:.3f}, {est.ci_high:.3f}]")


def main(directory: str) -> None:
    labels = {"train": [], "val": []}
    paths = {"train": [], "val": []}
    segments = {"train": {}, "val": {}}
    seg_time = 0.0
    for split, index, label, _wnid, path in iter_tiny_imagenet(directory):
        stride = VAL_STRIDE if split == "val" else TRAIN_STRIDE
        if index % stride:
            continue
        pos = len(labels[split])
        labels[split].append(label)
        paths[split].append(path)
        t = time.perf_counter()
        segments[split][str(pos)] = segment_hashes(
            load_grayscale(path), windows=EXTENDED_SEGMENT_WINDOWS)
        seg_time += time.perf_counter() - t
    n_val, n_train = len(labels["val"]), len(labels["train"])
    n_images = n_val + n_train
    print(f"subset {n_val} val x {n_train} train; extended "
          f"({len(EXTENDED_SEGMENT_WINDOWS)} windows) segment hashing "
          f"{n_images} images took {seg_time:.1f}s "
          f"({seg_time / n_images * 1e3:.1f} ms/image)")

    t = time.perf_counter()
    result = segment_match_search(segments["val"], segments["train"],
                                  segment_threshold=8)
    search_time = time.perf_counter() - t
    brute_evals = n_val * n_train * len(EXTENDED_SEGMENT_WINDOWS) ** 2
    print(f"\nextended segment-first search: {result.indexed_windows} "
          f"windows indexed, {result.distance_evals} exact distance "
          f"evals (window-pair brute force {brute_evals}, "
          f"{brute_evals / max(1, result.distance_evals):.0f}x fewer), "
          f"{search_time:.1f}s")

    gray_cache = {"train": {}, "val": {}}
    rgb_cache = {"train": {}, "val": {}}

    def gray_of(split, pos):
        if pos not in gray_cache[split]:
            gray_cache[split][pos] = load_grayscale(paths[split][pos])
        return gray_cache[split][pos]

    def rgb_of(split, pos):
        if pos not in rgb_cache[split]:
            rgb_cache[split][pos] = load_rgb(paths[split][pos])
        return rgb_cache[split][pos]

    t = time.perf_counter()
    pairs = []
    for m in result.matches:
        val_i, train_i = int(m.query_id), int(m.reference_id)
        std_dist = segment_distance(
            segments["val"][m.query_id][:N_STD],
            segments["train"][m.reference_id][:N_STD])
        pairs.append({
            "val": val_i, "train": train_i,
            "ext": m.segment_distance, "std": std_dist,
            "glob": m.global_distance,
            "same": labels["val"][val_i] == labels["train"][train_i],
            "ext_win": (m.query_window >= N_STD
                        or m.reference_window >= N_STD),
            "opp": region_opponent_embedding_distance(
                rgb_of("val", val_i), m.query_window,
                rgb_of("train", train_i), m.reference_window,
                coeffs=4, size=16, windows=EXTENDED_SEGMENT_WINDOWS),
            "nmad": region_mad(
                gray_of("val", val_i), m.query_window,
                gray_of("train", train_i), m.reference_window,
                size=16, normalize=True,
                windows=EXTENDED_SEGMENT_WINDOWS),
        })
    print(f"verification features for {len(pairs)} pairs: "
          f"{time.perf_counter() - t:.1f}s")

    subset_pairs = n_val * n_train
    print("\nqueue by ladder and threshold (exact subset):")
    for thr in (4, 6, 8):
        std = [p for p in pairs if p["std"] <= thr]
        ext = [p for p in pairs if p["ext"] <= thr]
        summarise(f"standard 35w segment <= {thr}", std, n_val)
        summarise(f"extended 76w segment <= {thr}", ext, n_val)
        print(f"      full 10k x 100k extrapolation: standard "
              f"~{len(std) / subset_pairs * 1e9:.0f} pairs, extended "
              f"~{len(ext) / subset_pairs * 1e9:.0f} pairs")

    ext8 = [p for p in pairs if p["ext"] <= 8]
    new8 = [p for p in ext8 if p["std"] > 8]
    print("\nwhat the 41 appended windows add at <= 8:")
    summarise("new pairs (standard distance > 8)", new8, n_val)
    if ext8:
        print(f"  winning window is an appended grid window in "
              f"{sum(p['ext_win'] for p in ext8)}/{len(ext8)} extended "
              f"pairs ({sum(p['ext_win'] for p in new8)}/{len(new8)} "
              f"of the new ones)")
    for d in (0, 2, 4, 6, 8):
        rung = [p for p in ext8 if p["ext"] == d]
        if rung:
            summarise(f"extended distance == {d}", rung, n_val)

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
            summarise(f"  opponent <= {cut}", kept, n_val)
        kept = [p for p in group if p["nmad"] <= 15.0]
        summarise("  nMAD16 <= 15", kept, n_val)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
