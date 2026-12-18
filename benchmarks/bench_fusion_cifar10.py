"""Learned signal fusion for the dirty review queue (v0.21).

v0.20 ranked the unverified segment <= 8 CIFAR-10 queue (701
pairs, same-label proxy 0.455) one signal at a time: luma
embedding AP 0.681, opponent 0.640, second-best window 0.637,
support 0.627, segment distance 0.605, nMAD16 0.598, global
distance 0.589 -- and no signal dominated everywhere (luma wins
the head, nMAD is more monotone in the tail).  This benchmark
asks whether *combining* signals into one ordering beats the
best single one, honestly:

  * fusion is a weighted mean of rank percentiles (scales are
    incomparable raw), weights on the simplex (a signal can be
    ignored, never inverted);
  * quality is out-of-fold (5 stratified folds; weights and the
    percentile reference fitted on training folds only), because
    weights fitted and scored on the same labels flatter
    themselves -- the in-sample number is printed to show the gap;
  * baselines fit nothing: equal-weight Borda, reciprocal-rank
    fusion, and the best single signal (selection-biased, flagged).

Signal sets: luma+opponent; +second-best; the review.csv signals
(segment, luma, opponent, nMAD); all seven.  Then stability:
fold-weight spread, prior strength toward uniform weights,
5/10% label flips (weights refitted on flipped labels, scored
against the true proxy), fold-seed sensitivity, and a learning
curve -- how many labelled pairs before learned weights beat
Borda on the unlabelled remainder (the reviewer's real budget
question: label 80 pairs, order the other 621).

Labels are the same-label proxy, NOT duplicate ground truth
(same caveat as v0.20): weights learned here order same-class
pairs first; `vision-dedup review-rank --fuse` relearns them on
real verdicts.

The dataset is not bundled. Download cifar-10-binary.tar.gz from
https://www.cs.toronto.edu/~kriz/cifar.html, extract, and run:

  python3 benchmarks/bench_fusion_cifar10.py /path/to/cifar-10-batches-bin
"""
from __future__ import annotations

import os
import random
import statistics
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from vision_dedup.datasets import (cifar10_record_to_gray,  # noqa: E402
                                   cifar10_record_to_rgb,
                                   iter_cifar10_binary)
from vision_dedup.hashes import segment_hashes  # noqa: E402
from vision_dedup.ranking import (average_precision,  # noqa: E402
                                  fit_fusion_weights, fuse_scores)
from vision_dedup.twostage import region_mad, segment_match_search  # noqa: E402
from vision_dedup.verify import (region_embedding_distance,  # noqa: E402
                                 region_opponent_embedding_distance,
                                 window_support)

TEST_STRIDE = 10    # 1,000 test images (same subset as v0.9/v0.20)
TRAIN_STRIDE = 5    # 10,000 train images
KS = (10, 20, 40, 80, 160, 320)
ALL_SIGNALS = ["segment_distance", "second_best", "global_distance",
               "window_support", "nmad16", "embedding_distance",
               "opponent_embedding_distance"]


def build_items(directory):
    """Same candidate set and signals as bench_dirty_queue (v0.20)."""
    labels = {"train": [], "test": []}
    raw = {"train": [], "test": []}
    segments = {"train": {}, "test": {}}
    for split, index, label, gray, pixels in \
            iter_cifar10_binary(directory):
        stride = TEST_STRIDE if split == "test" else TRAIN_STRIDE
        if index % stride:
            continue
        pos = len(labels[split])
        labels[split].append(label)
        raw[split].append(pixels)
        segments[split][str(pos)] = segment_hashes(gray)
    result = segment_match_search(segments["test"], segments["train"],
                                  segment_threshold=8)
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
    return items


def fmt_weights(weights):
    return " ".join(f"{k}={v:.3f}" for k, v in weights.items())


def fmt_metrics(metrics):
    at = {r["k"]: r for r in metrics["at_k"]}
    budget = metrics["budget_for_recall"]
    return (f"AP {metrics['average_precision']:.3f}  "
            f"P@40 {at[40]['precision']:.3f}  "
            f"P@80 {at[80]['precision']:.3f}  "
            f"P@160 {at[160]['precision']:.3f}  "
            f"budget R50 {budget['0.50']} R90 {budget['0.90']}")


def ap_of_weights(items, keys, weights):
    scores = fuse_scores(items, score_keys=keys, weights=weights,
                         reverse_keys=["window_support"])
    order = sorted(range(len(items)), key=lambda i: scores[i])
    return average_precision([items[i]["same_label"] for i in order])


def main(directory: str) -> None:
    t0 = time.perf_counter()
    items = build_items(directory)
    positives = sum(i["same_label"] for i in items)
    print(f"queue {len(items)} pairs, same-label {positives} "
          f"({positives / len(items):.3f}); rebuilt in "
          f"{time.perf_counter() - t0:.1f}s")

    sets = {
        "luma+opponent": ["embedding_distance",
                          "opponent_embedding_distance"],
        "luma+opponent+second_best": ["embedding_distance",
                                      "opponent_embedding_distance",
                                      "second_best"],
        "review.csv signals": ["segment_distance",
                               "embedding_distance",
                               "opponent_embedding_distance", "nmad16"],
        "all seven": ALL_SIGNALS,
    }
    results = {}
    for name, keys in sets.items():
        r = fit_fusion_weights(items, label_key="same_label",
                               score_keys=keys,
                               reverse_keys=["window_support"], ks=KS)
        results[name] = r
        print(f"\n{name}:")
        print(f"  weights        {fmt_weights(r['weights'])}")
        print(f"  learned OOF    {fmt_metrics(r['out_of_fold'])}")
        print(f"  learned in-smp {fmt_metrics(r['in_sample'])}")
        print(f"  Borda equal    "
              f"{fmt_metrics(r['baselines']['equal_weight'])}")
        print(f"  RRF            {fmt_metrics(r['baselines']['rrf'])}")
        best = r["baselines"]["best_single"]
        print(f"  best single    {best['key']} AP "
              f"{best['average_precision']:.3f} (selection-biased)")

    full = results["all seven"]
    print("\nfold-weight spread (all seven):")
    for key in ALL_SIGNALS:
        vals = [fw[key] for fw in full["fold_weights"]]
        print(f"  {key:28s} full {full['weights'][key]:.3f}  "
              f"folds {min(vals):.3f}-{max(vals):.3f}")

    print("\nprior strength toward uniform (all seven):")
    for prior in (0.0, 0.02, 0.2, 2.0):
        r = fit_fusion_weights(items, label_key="same_label",
                               score_keys=ALL_SIGNALS,
                               reverse_keys=["window_support"], ks=KS,
                               prior=prior)
        print(f"  prior {prior:<5} OOF AP "
              f"{r['out_of_fold']['average_precision']:.3f}  "
              f"{fmt_weights(r['weights'])}")

    print("\nfold-seed sensitivity (all seven, 10 seeds):")
    aps = []
    for seed in range(10):
        r = fit_fusion_weights(items, label_key="same_label",
                               score_keys=ALL_SIGNALS,
                               reverse_keys=["window_support"], ks=KS,
                               seed=seed)
        aps.append(r["out_of_fold"]["average_precision"])
    print(f"  OOF AP median {statistics.median(aps):.3f}  "
          f"range {min(aps):.3f}-{max(aps):.3f}")

    print("\nlabel flips (weights refit on flipped labels, "
          "scored on true proxy):")
    for flip in (0.05, 0.10):
        rng = random.Random(20261218)
        flipped = [dict(i, same_label=(not i["same_label"]
                                       if rng.random() < flip
                                       else i["same_label"]))
                   for i in items]
        r = fit_fusion_weights(flipped, label_key="same_label",
                               score_keys=ALL_SIGNALS,
                               reverse_keys=["window_support"], ks=KS)
        print(f"  flip {flip:.0%}: true-proxy AP of refit weights "
              f"{ap_of_weights(items, ALL_SIGNALS, r['weights']):.3f}"
              f"  {fmt_weights(r['weights'])}")

    print("\nlearning curve (label a stratified sample, order the "
          "rest; 5 seeds):")
    for budget in (40, 80, 160, 320):
        learned, borda = [], []
        for seed in range(5):
            rng = random.Random(1000 + seed)
            pos = [i for i in items if i["same_label"]]
            neg = [i for i in items if not i["same_label"]]
            rng.shuffle(pos)
            rng.shuffle(neg)
            n_pos = round(budget * positives / len(items))
            sample = pos[:n_pos] + neg[:budget - n_pos]
            rest = pos[n_pos:] + neg[budget - n_pos:]
            r = fit_fusion_weights(sample, label_key="same_label",
                                   score_keys=ALL_SIGNALS,
                                   reverse_keys=["window_support"],
                                   ks=KS, iterations=400)
            learned.append(ap_of_weights(rest, ALL_SIGNALS,
                                         r["weights"]))
            borda.append(ap_of_weights(rest, ALL_SIGNALS, None))
        print(f"  budget {budget:3d}: learned AP median "
              f"{statistics.median(learned):.3f} "
              f"({min(learned):.3f}-{max(learned):.3f})  "
              f"Borda {statistics.median(borda):.3f}")

    print(f"\ntotal {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
