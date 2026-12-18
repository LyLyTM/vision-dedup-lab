"""v0.22 benchmark: RRF as the default review-queue order.

v0.21 measured reciprocal-rank fusion beating the best single
signal and learned weights on the dirty CIFAR-10 queue (same-label
proxy labels).  v0.22 makes RRF the default ``--review-order``;
this benchmark checks that default on the synthetic ground truth
(40 train, 40 planted test duplicates, 40 unrelated test, planted
verdicts known exactly) against the two older orders, in the
regimes a reviewer actually meets:

* dirty queue -- segment <= 8/10/12, no verification filter, so
  the fusion only has Hamming distance + cross-split/kept;
* measured-but-unfiltered queue -- verification distances computed
  with cut-offs so loose nothing is rejected, so the fusion has
  embedding/nMAD on the full dirty queue (the regime v0.21's
  CIFAR-10 numbers came from);
* verified queue -- embedding <= 0.072 filter on, kept only and
  kept+rejected (filter audit), where embedding/nMAD join the
  fusion;
* ablation -- global RRF with no kept/cross-split groups,
  computed with ``fuse_scores`` directly, to price the hard
  groups (a same-split exact duplicate can outrank leakage).

Judged by average precision, precision@10/20/40, planted
recall@40, first false-positive rank and the review budget for
90% planted recall.
"""
from __future__ import annotations

import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

from bench_scan_verify import build  # noqa: E402
from vision_dedup.ranking import (average_precision,  # noqa: E402
                                  budget_for_recall, fuse_scores)
from vision_dedup.review import build_review_queue  # noqa: E402
from vision_dedup.scan import scan  # noqa: E402


def _stats(queue, planted):
    hits = [frozenset((i["a"], i["b"])) in planted for i in queue]
    ap = average_precision(hits)
    p = {k: (sum(hits[:k]) / min(k, len(hits)) if hits else 0.0)
         for k in (10, 20, 40)}
    r40 = sum(hits[:40]) / len(planted)
    first_fp = next((i + 1 for i, h in enumerate(hits) if not h), None)
    budget90 = budget_for_recall(hits).get("0.90")
    return ap, p, r40, first_fp, budget90


def _print(label, queue, planted):
    ap, p, r40, first_fp, budget90 = _stats(queue, planted)
    print(f"  {label:<28} n={len(queue):>3} AP {ap:.3f} "
          f"P@10 {p[10]:.3f} P@20 {p[20]:.3f} P@40 {p[40]:.3f} "
          f"R@40 {r40:.3f} firstFP {first_fp} budgetR90 {budget90}")


def _ablation(report, planted, include_rejected):
    """Global RRF over likelihood signals, no hard groups."""
    queue = build_review_queue(report, order="rrf",
                               include_rejected=include_rejected)
    rows = []
    for item in queue:
        v = item["verification"] or {}
        rows.append({"distance": item["distance"],
                     "embedding_distance": v.get("embedding_distance"),
                     "nmad16": v.get("nmad16")})
    keys = ["distance"] + [k for k in ("embedding_distance", "nmad16")
                           if rows and all(r[k] is not None
                                           for r in rows)]
    scores = fuse_scores(rows, score_keys=keys, method="rrf")
    order = sorted(range(len(queue)), key=lambda i: scores[i])
    _print(f"rrf-no-groups ({'+'.join(keys)})",
           [queue[i] for i in order], planted)


def main() -> None:
    with tempfile.TemporaryDirectory() as root:
        planted = build(root)
        cache = os.path.join(root, "cache.json")
        scan(root, method="segment", threshold=12, cache_path=cache)
        for threshold in (8, 10, 12):
            report = scan(root, method="segment", threshold=threshold,
                          cache_path=cache)
            print(f"dirty queue segment<={threshold}: "
                  f"{len(report.pairs)} pairs, planted {len(planted)}")
            for order in ("rrf", "risk", "uncertainty"):
                _print(order, build_review_queue(report, order=order),
                       planted)
            _ablation(report, planted, False)
            signals = build_review_queue(report, order="rrf")
            if signals:
                print(f"  fusion signals: "
                      f"{signals[0]['fusion_signals']}")
        for threshold in (8, 12):
            report = scan(root, method="segment", threshold=threshold,
                          cache_path=cache, verify_embedding_max=2.0,
                          verify_nmad_max=1e9)
            print(f"measured-unfiltered segment<={threshold}: "
                  f"kept {len(report.pairs)}, "
                  f"rejected {len(report.rejected_pairs)}")
            for order in ("rrf", "risk", "uncertainty"):
                _print(order, build_review_queue(report, order=order),
                       planted)
            _ablation(report, planted, False)
            signals = build_review_queue(report, order="rrf")
            if signals:
                print(f"  fusion signals: "
                      f"{signals[0]['fusion_signals']}")
        report = scan(root, method="segment", threshold=8,
                      cache_path=cache, verify_embedding_max=0.072)
        print(f"verified queue segment<=8 + embedding<=0.072: "
              f"kept {len(report.pairs)}, "
              f"rejected {len(report.rejected_pairs)}")
        for include_rejected in (False, True):
            print(f" include_rejected={include_rejected}")
            for order in ("rrf", "risk", "uncertainty"):
                _print(order, build_review_queue(
                    report, order=order,
                    include_rejected=include_rejected), planted)
            _ablation(report, planted, include_rejected)
            signals = build_review_queue(
                report, order="rrf", include_rejected=include_rejected)
            if signals:
                print(f"  fusion signals: "
                      f"{signals[0]['fusion_signals']}")


if __name__ == "__main__":
    main()
