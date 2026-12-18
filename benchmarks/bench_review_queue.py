"""v0.15 benchmark: manual-review queue ordering + export cost.

Same synthetic ground truth as bench_scan_verify (40 train, 40 planted
test duplicates, 40 unrelated test), scanned segment<=8 with the
v0.11 embedding filter (<=0.072).  A reviewer works top-down, so the
queue is judged by *where the planted leakage sits*: recall of
planted pairs within the first 10/20/40 items, and the rank of the
first false positive, for both orderings (risk vs uncertainty) and
with/without rejected candidates.  Export cost (HTML+CSV+JSON+BMP
crops) is timed and sized -- the queue must be cheap enough to
regenerate every scan.
"""
from __future__ import annotations

import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

from bench_scan_verify import build  # noqa: E402
from vision_dedup.review import (build_review_queue,  # noqa: E402
                                 export_review_queue)
from vision_dedup.scan import scan  # noqa: E402


def _stats(queue, planted):
    hits = [frozenset((i["a"], i["b"])) in planted for i in queue]
    recall = {k: sum(hits[:k]) / len(planted) for k in (10, 20, 40)}
    first_fp = next((i + 1 for i, h in enumerate(hits) if not h), None)
    return recall, first_fp


def main() -> None:
    with tempfile.TemporaryDirectory() as root:
        planted = build(root)
        cache = os.path.join(root, "cache.json")
        scan(root, method="segment", threshold=8, cache_path=cache)
        report = scan(root, method="segment", threshold=8,
                      cache_path=cache, verify_embedding_max=0.072)
        print(f"candidates {report.candidates_before_verify} -> kept "
              f"{len(report.pairs)} (leakage {len(report.leakage)}), "
              f"rejected {len(report.rejected_pairs)}; "
              f"planted {len(planted)}")
        for order in ("risk", "uncertainty"):
            for include_rejected in (False, True):
                queue = build_review_queue(
                    report, order=order,
                    include_rejected=include_rejected)
                recall, first_fp = _stats(queue, planted)
                print(f"{order:<12} rejected={str(include_rejected):<5} "
                      f"queue {len(queue):>3}  planted recall@10 "
                      f"{recall[10]:.3f} @20 {recall[20]:.3f} @40 "
                      f"{recall[40]:.3f}  first FP rank {first_fp}")
        out = os.path.join(root, "review")
        t0 = time.perf_counter()
        items = export_review_queue(report, out, include_rejected=True)
        elapsed = time.perf_counter() - t0
        total = sum(os.path.getsize(os.path.join(dirpath, name))
                    for dirpath, _dirs, names in os.walk(out)
                    for name in names)
        crops = len(os.listdir(os.path.join(out, "crops")))
        print(f"export: {len(items)} items, {crops} crops, "
              f"{total / 1024:.0f} KiB total, {elapsed:.2f}s "
              f"({elapsed / max(1, len(items)) * 1000:.0f} ms/item)")
        top = items[0]
        print(f"top item: {top['a']} <-> {top['b']} "
              f"distance {top['distance']} leakage {top['leakage']} "
              f"windows {top['window_a']}/{top['window_b']}")


if __name__ == "__main__":
    main()
