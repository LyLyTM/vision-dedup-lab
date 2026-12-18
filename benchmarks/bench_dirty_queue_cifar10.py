"""Dirty-region review queue on real CIFAR-10 (v0.20).

v0.15 measured review-queue ordering where the queue was already
clean (synthetic, kept pairs contain no false positive), and v0.16
calibrated thresholds from simulated verdicts on the same clean
set.  Both left the same open question, written in
docs/benchmark-results.md: the dirty region is unverified
segment <= 8 candidates -- on the exact 1,000 x 10,000 CIFAR-10
subset of v0.9 that is 701 pairs at same-label 0.455 -- and nobody
had measured ordering quality or score calibration there.

This benchmark rebuilds that exact subset and candidate set
(segment_match_search, threshold 8, no verification filter), then
scores every candidate with the signals a queue could order by:

  * segment distance (the v0.15 ``risk`` key inside a group),
  * global pHash distance,
  * window support (window pairs at distance <= 8, reversed),
  * nMAD16 of the winning window pair,
  * luma DCT embedding, coeffs=4/size=16 (v0.14 cheap config),
  * opponent DCT embedding, coeffs=4/size=16,
  * lexicographic combos segment->opponent (the v0.15 risk order)
    and opponent->segment, plus uncertainty order (segment
    distance descending: closest to the threshold first),
  * a seeded random-order baseline.

Labels are the same-label proxy, NOT duplicate ground truth: a
same-label pair need not be a near-duplicate, and prevalence 0.455
vs 0.10 for random pairs is enrichment, not purity.  Every number
below is "how well does this ordering surface same-label pairs",
which is the measurable stand-in for "surface real duplicates"
until a human labels this queue -- which is exactly what
``vision-dedup review-rank`` then re-measures on real verdicts.

Questions:
  1. At reviewer budgets k = 10..320, which ordering's precision@k
     / recall@k / AP actually earns the budget, and how far is the
     discrete segment distance (5 distinct values, tie blocks)
     behind the continuous embedding?
  2. Calibration: what same-label rate does each score bin carry?
     Is the segment-distance staircase (0/2/4/6/8) monotone, and
     where does the opponent embedding stop meaning anything?
  3. Calibration from a *sampled* queue (v0.16's open step): if a
     reviewer labels only 40/80 pairs chosen by top-risk,
     uncertainty, stratified-by-decile or random sampling, how far
     is the Youden cut-off they would set from the full-queue one?

The dataset is not bundled. Download cifar-10-binary.tar.gz from
https://www.cs.toronto.edu/~kriz/cifar.html, extract, and run:

  python3 benchmarks/bench_dirty_queue_cifar10.py /path/to/cifar-10-batches-bin
"""
from __future__ import annotations

import math
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from vision_dedup.datasets import (cifar10_record_to_gray,  # noqa: E402
                                   cifar10_record_to_rgb,
                                   iter_cifar10_binary)
from vision_dedup.hashes import segment_hashes  # noqa: E402
from vision_dedup.ranking import (average_precision,  # noqa: E402
                                  budget_for_recall, calibration_bins,
                                  evaluate_rankings,
                                  precision_recall_at_k)
from vision_dedup.twostage import region_mad, segment_match_search  # noqa: E402
from vision_dedup.verdicts import calibrate_thresholds  # noqa: E402
from vision_dedup.verify import (region_embedding_distance,  # noqa: E402
                                 region_opponent_embedding_distance,
                                 window_support)

TEST_STRIDE = 10    # 1,000 test images (same subset as v0.9)
TRAIN_STRIDE = 5    # 10,000 train images
KS = (10, 20, 40, 80, 160, 320)


def fmt_at_k(rows):
    return "  ".join(
        f"@{r['k']}: {r['precision']:.3f}/{r['recall']:.3f}"
        for r in rows)


def report_ordering(name, labels):
    rows = precision_recall_at_k(labels, KS)
    budget = budget_for_recall(labels)
    print(f"  {name:28s} AP {average_precision(labels):.3f}  "
          f"P/R {fmt_at_k(rows)}  budget R50 {budget['0.50']} "
          f"R90 {budget['0.90']}")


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
    print(f"subset {n_test} test x {n_train} train; segment hashing "
          f"{n_test + n_train} images took {seg_time:.1f}s")

    t = time.perf_counter()
    result = segment_match_search(segments["test"], segments["train"],
                                  segment_threshold=8)
    print(f"segment-first search: {len(result.matches)} pairs "
          f"({time.perf_counter() - t:.1f}s)")

    gray_cache = {"train": {}, "test": {}}
    rgb_cache = {"train": {}, "test": {}}

    def gray_of(split, pos):
        if pos not in gray_cache[split]:
            gray_cache[split][pos] = cifar10_record_to_gray(
                bytes([labels[split][pos]]) + raw[split][pos])
        return gray_cache[split][pos]

    def rgb_of(split, pos):
        if pos not in rgb_cache[split]:
            rgb_cache[split][pos] = cifar10_record_to_rgb(
                bytes([labels[split][pos]]) + raw[split][pos])
        return rgb_cache[split][pos]

    t = time.perf_counter()
    items = []
    for m in result.matches:
        test_i, train_i = int(m.query_id), int(m.reference_id)
        support = window_support(segments["test"][m.query_id],
                                 segments["train"][m.reference_id],
                                 threshold=8)
        items.append({
            "same_label": (labels["test"][test_i]
                           == labels["train"][train_i]),
            "segment_distance": m.segment_distance,
            "global_distance": m.global_distance,
            "window_support": support.pairs_within,
            "second_best": support.second_best,
            "nmad16": region_mad(gray_of("test", test_i),
                                 m.query_window,
                                 gray_of("train", train_i),
                                 m.reference_window,
                                 size=16, normalize=True),
            "embedding_distance": region_embedding_distance(
                gray_of("test", test_i), m.query_window,
                gray_of("train", train_i), m.reference_window,
                coeffs=4, size=16),
            "opponent_embedding_distance":
                region_opponent_embedding_distance(
                    rgb_of("test", test_i), m.query_window,
                    rgb_of("train", train_i), m.reference_window,
                    coeffs=4, size=16),
        })
    positives = sum(i["same_label"] for i in items)
    print(f"scored {len(items)} candidate pairs in "
          f"{time.perf_counter() - t:.1f}s; same-label {positives} "
          f"({positives / len(items):.3f} prevalence, random-pair "
          f"baseline 0.100)")

    # ---- 1. ordering quality at reviewer budgets
    print("\nordering quality (same-label proxy):")
    signals = ["segment_distance", "second_best", "global_distance",
               "window_support",
               "nmad16", "embedding_distance",
               "opponent_embedding_distance"]
    ranked = evaluate_rankings(items, label_key="same_label",
                               score_keys=signals, ks=KS, n_bins=10,
                               reverse_keys=["window_support"])
    for key in signals:
        sig = ranked["signals"][key]
        print(f"  {key:28s} AP {sig['average_precision']:.3f}  "
              f"P/R {fmt_at_k(sig['at_k'])}  budget R50 "
              f"{sig['budget_for_recall']['0.50']} R90 "
              f"{sig['budget_for_recall']['0.90']}  "
              f"({sig['distinct_scores']} distinct scores)")

    def labels_by(key_fn):
        return [i["same_label"] for i in sorted(items, key=key_fn)]

    report_ordering("segment -> opponent (risk)", labels_by(
        lambda i: (i["segment_distance"],
                   i["opponent_embedding_distance"])))
    report_ordering("opponent -> segment", labels_by(
        lambda i: (i["opponent_embedding_distance"],
                   i["segment_distance"])))
    report_ordering("uncertainty (seg desc)", labels_by(
        lambda i: (-i["segment_distance"],
                   i["opponent_embedding_distance"])))
    rng = random.Random(20261218)
    base = [i["same_label"] for i in items]
    aps, p40 = [], []
    for _ in range(200):
        shuffled = base[:]
        rng.shuffle(shuffled)
        aps.append(average_precision(shuffled))
        p40.append(precision_recall_at_k(shuffled, [40])[0]["precision"])
    print(f"  {'random (200 shuffles)':28s} AP {sum(aps) / len(aps):.3f}  "
          f"P@40 {sum(p40) / len(p40):.3f} (prevalence "
          f"{positives / len(items):.3f})")

    # ---- 2. calibration: what a score value means in this queue
    print("\ncalibration, segment distance (the staircase):")
    for row in calibration_bins(
            [i["segment_distance"] for i in items],
            [i["same_label"] for i in items],
            edges=[-math.inf, 1, 3, 5, 7, math.inf]):
        print(f"  segment = {int(row['mean_score'])}: {row['count']:4d} "
              f"pairs, same-label {row['rate']:.3f}")
    print("calibration, opponent embedding (fixed edges):")
    for row in calibration_bins(
            [i["opponent_embedding_distance"] for i in items],
            [i["same_label"] for i in items],
            edges=[0.0, 0.01, 0.02, 0.035, 0.05, 0.075, 0.10, 0.15,
                   0.20, 0.30, math.inf]):
        if row["count"]:
            print(f"  {row['lo']:.3f}-{row['hi']:.3f}: {row['count']:4d} "
                  f"pairs, same-label {row['rate']:.3f}")
    print("calibration, opponent embedding (deciles):")
    for row in ranked["signals"]["opponent_embedding_distance"][
            "calibration"]:
        print(f"  {row['lo']:.3f}-{row['hi']:.3f}: {row['count']:4d} "
              f"pairs, same-label {row['rate']:.3f}")
    print("calibration, nMAD16 (fixed edges):")
    for row in calibration_bins(
            [i["nmad16"] for i in items],
            [i["same_label"] for i in items],
            edges=[0.0, 10.0, 15.0, 20.0, 25.0, 30.0, 40.0, math.inf]):
        if row["count"]:
            print(f"  {row['lo']:.0f}-{row['hi']:.0f}: {row['count']:4d} "
                  f"pairs, same-label {row['rate']:.3f}")

    # ---- 3. calibrating a cut-off from a sampled queue
    print("\nYouden opponent cut-off from a labelled sample "
          "(proxy labels):")

    def verdict_items(sample):
        return [{"decision": ("duplicate" if i["same_label"]
                              else "not_duplicate"),
                 "distance": i["segment_distance"],
                 "opponent_embedding_distance":
                     i["opponent_embedding_distance"]}
                for i in sample]

    def youden(sample):
        result = calibrate_thresholds(verdict_items(sample))
        sig = result["signals"].get("opponent_embedding_distance")
        if sig is None:
            return None, result["duplicate"], result["not_duplicate"]
        return (sig["youden"]["threshold"], result["duplicate"],
                result["not_duplicate"])

    full, fp, fn = youden(items)
    print(f"  full queue ({len(items)} pairs, {fp} same / {fn} diff): "
          f"Youden <= {full:.4f}")
    by_opponent = sorted(
        items, key=lambda i: i["opponent_embedding_distance"])
    by_segment = sorted(
        items, key=lambda i: (i["segment_distance"],
                              i["opponent_embedding_distance"]))
    by_uncertainty = sorted(
        items, key=lambda i: (-i["segment_distance"],
                              i["opponent_embedding_distance"]))
    for budget in (40, 80):
        per_decile = budget // 10
        stratified = []
        for d in range(10):
            chunk = by_opponent[d * len(items) // 10:
                                (d + 1) * len(items) // 10]
            step = len(chunk) / per_decile
            stratified += [chunk[int(j * step)]
                           for j in range(per_decile)]
        strategies = {
            "top opponent (risk)": by_opponent[:budget],
            "top segment (risk)": by_segment[:budget],
            "uncertainty": by_uncertainty[:budget],
            "stratified decile": stratified,
            "half risk + half uncertainty":
                by_opponent[:budget // 2]
                + by_uncertainty[:budget - budget // 2],
        }
        for name, sample in strategies.items():
            cut, sp, sn = youden(sample)
            shown = "n/a (one class)" if cut is None else f"<= {cut:.4f}"
            print(f"  budget {budget:3d} {name:32s} labels "
                  f"{sp} same / {sn} diff, Youden {shown}")
        cuts = []
        for seed in range(50):
            sample = random.Random(seed).sample(items, budget)
            cut, _, _ = youden(sample)
            if cut is not None:
                cuts.append(cut)
        cuts.sort()
        print(f"  budget {budget:3d} {'random (50 seeds)':32s} Youden "
              f"median <= {cuts[len(cuts) // 2]:.4f}, range "
              f"{cuts[0]:.4f}-{cuts[-1]:.4f}")

    print(f"\ntotal {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
