"""Wiring the neural verifier into the review queue (v0.32).

v0.31 measured DINOv2-small alone ordering the segment<=8 dirty
queue at AP 0.935, while RRF-fusing it with the weaker classical
signals *diluted* it to 0.874.  So "add neural_distance as one more
RRF signal" is the wrong wiring.  This benchmark rebuilds the same
701-pair queue (1,000 test x 10,000 train CIFAR-10 subset, cached
CLIP/DINO embeddings from bench_neural_cifar10.py) and compares the
candidate wirings before the tool commits to one:

  * single signals (segment distance, pHash, luma, opponent,
    CLIP, DINO);
  * RRF of the classical signals, then + DINO at weights
    1/2/3/5/10 (weighted RRF and weighted rank-percentile);
  * cascade gates: pairs with DINO distance <= gate first (RRF
    classical inside), the rest by DINO;
  * missing embeddings: neural order with missing pairs last vs
    RRF that drops the neural signal vs RRF over present pairs
    only, at 10/30/50% missing (seeded) -- embeddings are computed
    per image, so a partial embedding file is a realistic input.

Same-label is the usual noisy proxy.  Embeddings come from the
--cache-dir checkpoint of bench_neural_cifar10.py; no model files
are needed here.

  python3 benchmarks/bench_neural_queue.py /path/to/cifar-10-batches-bin \
      --cache-dir /tmp/neural-cache
"""
from __future__ import annotations

import argparse
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np  # noqa: E402

from bench_neural_cifar10 import TEST_STRIDE, TRAIN_STRIDE  # noqa: E402
from vision_dedup.datasets import (cifar10_record_to_gray,  # noqa: E402
                                   cifar10_record_to_rgb,
                                   iter_cifar10_binary)
from vision_dedup.hashes import hamming, phash, segment_hashes  # noqa: E402
from vision_dedup.ranking import (average_precision,  # noqa: E402
                                  budget_for_recall, fuse_scores)
from vision_dedup.twostage import segment_match_search  # noqa: E402
from vision_dedup.verify import pair_features  # noqa: E402

CLASSICAL = ("distance", "luma", "opponent")


def metrics(pairs, scores):
    """AP / P@40 / budget-for-90%-recall for a score list (None last)."""
    order = sorted(range(len(pairs)),
                   key=lambda i: (scores[i] is None,
                                  scores[i] if scores[i] is not None
                                  else 0.0, i))
    labels = [1 if pairs[i]["same"] else 0 for i in order]
    return (average_precision(labels), sum(labels[:40]) / 40,
            budget_for_recall(labels, (0.90,))["0.90"])


def show(pairs, label, scores):
    ap, p40, budget = metrics(pairs, scores)
    print(f"  {label:38s} AP {ap:.3f}  P@40 {p40:.3f}  R90@{budget}")
    return ap


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory")
    parser.add_argument("--cache-dir", required=True)
    args = parser.parse_args()
    t0 = time.perf_counter()

    labels = {"train": [], "test": []}
    raw = {"train": [], "test": []}
    for split, index, label, gray, pixels in iter_cifar10_binary(
            args.directory):
        stride = TEST_STRIDE if split == "test" else TRAIN_STRIDE
        if index % stride:
            continue
        labels[split].append(label)
        raw[split].append(pixels)
    n_test, n_train = len(labels["test"]), len(labels["train"])

    embeddings = {}
    for name in ("clip", "dino"):
        saved = np.load(os.path.join(args.cache_dir,
                                     f"subset_{name}.npz"))
        arr, done = saved["emb"], int(saved["done"])
        if done != n_test + n_train or arr.shape[0] != n_test + n_train:
            raise SystemExit(
                f"cache {name} chưa đủ ({done}/{n_test + n_train}); "
                "chạy bench_neural_cifar10.py trước")
        embeddings[name] = arr
    print(f"subset {n_test} test x {n_train} train, embeddings cached")

    pairs_cache = os.path.join(args.cache_dir, "neural_queue_pairs.json")
    if os.path.exists(pairs_cache):
        import json
        pairs = json.load(open(pairs_cache, encoding="utf-8"))
        print(f"dirty queue from pair cache: {len(pairs)} pairs, "
              f"{sum(p['same'] for p in pairs)} same-label")
        return report(pairs, t0)
    phashes = {"test": [], "train": []}
    segments = {"test": {}, "train": {}}
    grays = {"test": [], "train": []}
    for split in ("test", "train"):
        for pos, pixels in enumerate(raw[split]):
            record = bytes([labels[split][pos]]) + pixels
            gray = cifar10_record_to_gray(record)
            grays[split].append(gray)
            phashes[split].append(phash(gray))
            segments[split][str(pos)] = segment_hashes(gray)
    result = segment_match_search(segments["test"], segments["train"],
                                  segment_threshold=8)
    pairs = []
    for m in result.matches:
        test_i, train_i = int(m.query_id), int(m.reference_id)
        q_record = bytes([labels["test"][test_i]]) + raw["test"][test_i]
        r_record = bytes([labels["train"][train_i]]) + raw["train"][train_i]
        feats = pair_features(
            grays["test"][test_i], segments["test"][m.query_id],
            m.query_window, grays["train"][train_i],
            segments["train"][m.reference_id], m.reference_window,
            query_channels=cifar10_record_to_rgb(q_record),
            reference_channels=cifar10_record_to_rgb(r_record))
        pair = {"same": labels["test"][test_i] == labels["train"][train_i],
                "distance": m.segment_distance,
                "phash": hamming(phashes["test"][test_i],
                                 phashes["train"][train_i]),
                "opponent": feats.opponent_embedding_distance,
                "luma": feats.embedding_distance}
        for name in embeddings:
            pair[name] = float(1.0 - embeddings[name][test_i]
                               @ embeddings[name][n_test + train_i])
        pairs.append(pair)
    print(f"dirty queue segment<=8: {len(pairs)} pairs, "
          f"{sum(p['same'] for p in pairs)} same-label "
          f"({time.perf_counter() - t0:.0f}s to rebuild)")
    import json
    with open(pairs_cache, "w", encoding="utf-8") as fh:
        json.dump(pairs, fh)
    return report(pairs, t0)


def report(pairs, t0):

    print("\nsingle signals:")
    for signal in ("distance", "phash", "luma", "opponent",
                   "clip", "dino"):
        show(pairs, signal, [p[signal] for p in pairs])

    print("\nRRF classical, then + dino weighted:")
    show(pairs, "rrf classical (dist+luma+opp)",
         fuse_scores(pairs, score_keys=list(CLASSICAL), method="rrf"))
    for w in (1, 2, 3, 5, 10):
        show(pairs, f"rrf classical + dino w={w}",
             fuse_scores(pairs, score_keys=[*CLASSICAL, "dino"],
                         weights={**{k: 1 for k in CLASSICAL},
                                  "dino": w}, method="rrf"))
    print("\nweighted rank-percentile, classical + dino:")
    for w in (1, 2, 3, 5, 10):
        show(pairs, f"weighted classical + dino w={w}",
             fuse_scores(pairs, score_keys=[*CLASSICAL, "dino"],
                         weights={**{k: 1 for k in CLASSICAL},
                                  "dino": w}, method="weighted"))
    print("\nneural-only fusions:")
    show(pairs, "rrf clip+dino",
         fuse_scores(pairs, score_keys=["clip", "dino"], method="rrf"))
    show(pairs, "rrf dino+luma",
         fuse_scores(pairs, score_keys=["dino", "luma"], method="rrf"))
    show(pairs, "rrf dino w=3 + luma+opp",
         fuse_scores(pairs, score_keys=["dino", "luma", "opponent"],
                     weights={"dino": 3, "luma": 1, "opponent": 1},
                     method="rrf"))

    print("\ncascade gate (dino <= gate first, rrf classical inside; "
          "rest by dino):")
    rrf_classical = fuse_scores(pairs, score_keys=list(CLASSICAL),
                                method="rrf")
    for gate in (0.05, 0.10, 0.15, 0.25):
        scores = [(0, rrf_classical[i]) if p["dino"] <= gate
                  else (1, p["dino"]) for i, p in enumerate(pairs)]
        kept = sum(1 for p in pairs if p["dino"] <= gate)
        show(pairs, f"gate {gate:.2f} ({kept} pairs inside)", scores)

    print("\nmissing dino embeddings (seeded, mean of 20 draws):")
    rng = random.Random(20261218)
    for frac in (0.10, 0.30, 0.50):
        totals = {"neural missing-last": 0.0,
                  "rrf drop-neural": 0.0,
                  "rrf w=3 present-only": 0.0,
                  "neural present, rrf rest": 0.0}
        for _ in range(20):
            missing = [rng.random() < frac for _ in pairs]
            rows = [dict(p, dino=None if miss else p["dino"])
                    for p, miss in zip(pairs, missing)]
            totals["neural missing-last"] += metrics(
                pairs, [r["dino"] for r in rows])[0]
            totals["rrf drop-neural"] += metrics(
                pairs, rrf_classical)[0]
            fused = fuse_scores(
                rows, score_keys=[*CLASSICAL, "dino"],
                weights={**{k: 1 for k in CLASSICAL}, "dino": 3},
                method="rrf")
            totals["rrf w=3 present-only"] += metrics(pairs, fused)[0]
            # Present pairs ordered by dino, missing pairs after them
            # ordered by classical RRF (never interleaved by guess).
            hybrid = [(0, p["dino"]) if not miss
                      else (1, rrf_classical[i])
                      for i, (p, miss) in enumerate(zip(pairs, missing))]
            totals["neural present, rrf rest"] += metrics(
                pairs, hybrid)[0]
        print(f"  missing {frac:.0%}: " + "  ".join(
            f"{k} AP {v / 20:.3f}" for k, v in totals.items()))

    print(f"\ntotal {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
