"""Cleanup-plan radius sweep on real CIFAR-10 (v0.18).

v0.17 builds a cleanup plan from human verdicts and measures it on
synthetic ground truth. The operational question it leaves open:
what happens when the "verdicts" come from a hash scan of a real
dataset, where nobody labelled anything? Transitive clustering is
the risk -- duplicate edges chain, so past some radius clusters
percolate into a giant component and the plan proposes removing a
large slice of the dataset behind one representative, or one
conflicting label demotes the whole giant component to review.

Method: pHash all 60,000 CIFAR-10 images, take every pair (within
train, within test, cross-split) at Hamming distance <= 12 via the
exact multi-index, then sweep the cleanup plan over radii
0/2/4/6/8/10/12 under three verdict policies that bracket what a
real pipeline might feed the planner:

  trust-hash   every pair is ``duplicate`` (the --include-kept
               extreme: the scan output is trusted wholesale);
  same-label   only same-label pairs are ``duplicate``, diff-label
               pairs are dropped (label agreement as a cheap
               verification filter, cf. v0.7 same-label rates);
  conflict     same-label ``duplicate`` + diff-label
               ``not_duplicate`` (labels treated as reviewer
               verdicts, so transitivity conflicts demote whole
               components to review).

Labels are a proxy, not ground truth: a same-label pair is not
necessarily a duplicate and a diff-label pair at distance 2 almost
certainly is one (mislabelling / ambiguous images). The point is
the shape of the sweep -- where removals stop tracking the ~3.3%
test-duplicate rate Barz & Denzler (2020) verified manually, where
the giant component appears, and how much of the plan each policy
leaves in review instead of remove.txt.

The dataset is not bundled. Download cifar-10-binary.tar.gz from
https://www.cs.toronto.edu/~kriz/cifar.html, extract, and run:

  python3 benchmarks/bench_cleanup_cifar10.py /path/to/cifar-10-batches-bin
"""
from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from vision_dedup.cleanup import sweep_cleanup_plans  # noqa: E402
from vision_dedup.datasets import iter_cifar10_binary  # noqa: E402
from vision_dedup.hashes import phash  # noqa: E402
from vision_dedup.index import MultiIndex  # noqa: E402

RADII = (0, 2, 4, 6, 8, 10, 12)
MAX_RADIUS = max(RADII)


def main(directory: str) -> None:
    t0 = time.perf_counter()
    names, splits, labels, hashes = [], [], [], []
    for split, index, label, gray, _pixels in \
            iter_cifar10_binary(directory):
        names.append(f"{split}/{index:05d}")
        splits.append(split)
        labels.append(label)
        hashes.append(phash(gray))
    n = len(names)
    n_test = splits.count("test")
    print(f"hashed {n} images ({n - n_test} train + {n_test} test) "
          f"in {time.perf_counter() - t0:.1f}s")

    index = MultiIndex()
    for i, h in enumerate(hashes):
        index.add(h, str(i))
    pairs = []          # (distance, i, j) with i < j
    for i, h in enumerate(hashes):
        for item_id, d in index.search(h, MAX_RADIUS):
            j = int(item_id)
            if j > i:
                pairs.append((d, i, j))
    pairs.sort()
    print(f"{len(pairs)} pairs at distance <= {MAX_RADIUS} "
          f"({index.distance_evals / n:.0f} evals/query, "
          f"{time.perf_counter() - t0:.1f}s elapsed)")
    for r in RADII:
        sel = [p for p in pairs if p[0] <= r]
        cross = sum(splits[i] != splits[j] for _d, i, j in sel)
        same = sum(labels[i] == labels[j] for _d, i, j in sel)
        print(f"  r<={r:2d}: {len(sel):6d} pairs "
              f"({cross} cross-split), same-label "
              f"{same / len(sel):.3f}" if sel else
              f"  r<={r:2d}: 0 pairs")

    def items(policy):
        out = []
        for d, i, j in pairs:
            same = labels[i] == labels[j]
            if policy == "trust-hash":
                decision = "duplicate"
            elif policy == "same-label":
                if not same:
                    continue
                decision = "duplicate"
            else:  # conflict
                decision = "duplicate" if same else "not_duplicate"
            out.append({"a": names[i], "b": names[j],
                        "decision": decision, "distance": d,
                        "split_a": splits[i], "split_b": splits[j],
                        "status": "kept",
                        "cross_split": splits[i] != splits[j]})
        return out

    for policy in ("trust-hash", "same-label", "conflict"):
        print(f"\n== policy {policy}: cleanup plan by radius "
              f"(keep_split=train)")
        print("  r  pairs  comps  largest  remove  rm_test  "
              "rm_test%  rm_train  review  conflict_comps")
        for row in sweep_cleanup_plans(items(policy), RADII):
            rm_test = row["remove_by_split"].get("test", 0)
            rm_train = row["remove_by_split"].get("train", 0)
            print(f"  {row['radius']:2d} {row['pairs_used']:6d} "
                  f"{row['components']:6d} "
                  f"{row['largest_component']:8d} "
                  f"{row['remove']:7d} {rm_test:8d} "
                  f"{rm_test / n_test:8.2%} {rm_train:9d} "
                  f"{row['review_files']:7d} "
                  f"{row['conflict_components']:14d}")

    # Where does the giant component come from? Degree of the most
    # connected image at the largest radius, and how many distinct
    # labels the largest trust-hash component spans.
    print(f"\ntotal {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__.splitlines()[-2])
    main(sys.argv[1])
