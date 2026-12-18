"""v0.17 benchmark: cleanup plan from review verdicts.

Same synthetic ground truth as bench_scan_verify / bench_review_queue
/ bench_verdict_calibration (40 planted train->test duplicates,
segment<=8 + embedding<=0.072: 89 candidates, 39 kept, 50 rejected,
1 planted wrongly rejected).  A simulated reviewer labels from
ground truth under several budgets/policies and ``build_cleanup_plan``
must turn labels into file actions: removal precision (removed files
that really are planted test copies), leakage remaining (planted
pairs whose test copy survives), and train files wrongly removed.
Scenarios: full audit, kept-only labels, no labels + include_kept,
5% label flips, keep_split=test (wrong policy, for contrast), and a
hand-built transitivity-conflict chain.
"""
from __future__ import annotations

import os
import random
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

from bench_scan_verify import build  # noqa: E402
from vision_dedup.cleanup import build_cleanup_plan  # noqa: E402
from vision_dedup.review import build_review_queue  # noqa: E402
from vision_dedup.scan import scan  # noqa: E402


def _label(queue, planted, budget=None, flip=0.0, seed=7):
    rng = random.Random(seed)
    items = []
    for item in queue:
        labelled = budget is None or item["rank"] <= budget
        dup = frozenset((item["a"], item["b"])) in planted
        if labelled and flip and rng.random() < flip:
            dup = not dup
        items.append({**item,
                      "decision": ("duplicate" if dup
                                   else "not_duplicate")
                      if labelled else ""})
    return items


def _show(name, plan, planted):
    removed = {r["path"] for r in plan["actions"]
               if r["action"] == "remove"}
    true_test = {p for pair in planted for p in pair
                 if p.startswith("test/")}
    precision = (len(removed & true_test) / len(removed)
                 if removed else 1.0)
    remaining = sum(1 for pair in planted
                    if not any(p in removed for p in pair
                               if p.startswith("test/")))
    train_removed = sum(1 for p in removed if p.startswith("train/"))
    s = plan["summary"]
    print(f"{name:<26} components {s['components']:>2} "
          f"remove {s['remove']:>2} (confirmed "
          f"{s['remove_confirmed']}, unconfirmed "
          f"{s['remove_unconfirmed']}) review {s['review_files']}f/"
          f"{s['review_pairs']}p | removal precision {precision:.3f} "
          f"leakage remaining {remaining}/{len(planted)} "
          f"train removed {train_removed}")
    return plan


def main() -> None:
    with tempfile.TemporaryDirectory() as root:
        planted = build(root)
        cache = os.path.join(root, "cache.json")
        scan(root, method="segment", threshold=8, cache_path=cache)
        report = scan(root, method="segment", threshold=8,
                      cache_path=cache, verify_embedding_max=0.072)
        print(f"candidates {report.candidates_before_verify} -> kept "
              f"{len(report.pairs)}, rejected "
              f"{len(report.rejected_pairs)}; planted {len(planted)}")
        risk = build_review_queue(report, order="risk",
                                  include_rejected=True)
        kept = build_review_queue(report, order="risk")
        _show("full audit (89)",
              build_cleanup_plan(_label(risk, planted)), planted)
        _show("kept-only labels (39)",
              build_cleanup_plan(_label(kept, planted)), planted)
        _show("risk top-40 labels",
              build_cleanup_plan(_label(risk, planted, budget=40)),
              planted)
        _show("no labels + include_kept",
              build_cleanup_plan(_label(kept, planted, budget=0),
                                 include_kept=True), planted)
        _show("full audit, 5% flips",
              build_cleanup_plan(_label(risk, planted, flip=0.05)),
              planted)
        _show("full audit, keep_split=test",
              build_cleanup_plan(_label(risk, planted),
                                 keep_split="test"), planted)
        # Transitivity conflict: A~B, B~C duplicate but A!~C.
        chain = [
            {"a": "train/a.pgm", "b": "train/b.pgm",
             "decision": "duplicate", "status": "kept",
             "cross_split": False},
            {"a": "train/b.pgm", "b": "test/c.pgm",
             "decision": "duplicate", "status": "kept",
             "cross_split": True},
            {"a": "train/a.pgm", "b": "test/c.pgm",
             "decision": "not_duplicate", "status": "kept",
             "cross_split": True},
        ]
        plan = build_cleanup_plan(chain)
        s = plan["summary"]
        print(f"{'conflict chain (synthetic)':<26} components "
              f"{s['components']} conflict {s['conflict_components']} "
              f"remove {s['remove']} review {s['review_files']}f "
              f"(nothing removed until a human resolves the labels)")


if __name__ == "__main__":
    main()
