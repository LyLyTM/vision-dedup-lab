"""v0.16 benchmark: calibrate thresholds from review verdicts.

Same synthetic ground truth as bench_scan_verify / bench_review_queue
(40 planted duplicates, segment<=8 + embedding<=0.072: 89 candidates,
39 kept, 50 rejected, 1 planted wrongly rejected).  A simulated
reviewer labels from ground truth under four budgets -- full audit
(all 89), risk top-40, uncertainty top-40, kept-only -- and
``calibrate_thresholds`` must recover usable cut-offs while flagging
the biased budgets.  A fifth scenario flips 5% of full-audit labels
(reviewer error) to measure how much the suggested cut-off moves.
"""
from __future__ import annotations

import os
import random
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

from bench_scan_verify import build  # noqa: E402
from vision_dedup.review import build_review_queue  # noqa: E402
from vision_dedup.scan import scan  # noqa: E402
from vision_dedup.verdicts import calibrate_thresholds  # noqa: E402

CURRENT = {"distance": 8, "embedding_distance": 0.072}


def _label(queue, planted, budget=None, flip=0.0, seed=7):
    rng = random.Random(seed)
    items = []
    for item in queue:
        labelled = budget is None or item["rank"] <= budget
        dup = frozenset((item["a"], item["b"])) in planted
        if labelled and flip and rng.random() < flip:
            dup = not dup
        items.append({**item,
                      "distance": item["distance"],
                      "embedding_distance":
                          (item["verification"] or {}).get(
                              "embedding_distance"),
                      "nmad16": (item["verification"] or {}).get(
                          "nmad16"),
                      "decision": ("duplicate" if dup
                                   else "not_duplicate")
                      if labelled else ""})
    return items


def _show(name, items):
    result = calibrate_thresholds(items, current=CURRENT)
    conf = result["filter_confusion"] or {}
    emb = result["signals"].get("embedding_distance", {})
    dist = result["signals"].get("distance", {})
    print(f"{name:<22} labelled {result['labelled']:>3} "
          f"(dup {result['duplicate']}, not {result['not_duplicate']}) "
          f"filter P {conf.get('precision')} R {conf.get('recall')}")
    if emb:
        y = emb["youden"]
        print(f"{'':<22} embedding AUC {emb['auc']:.3f} youden "
              f"<={y['threshold']:.4f} P {y['precision']:.3f} "
              f"R {y['recall']:.3f} | current <=0.072 "
              f"P {emb['current']['precision']:.3f} "
              f"R {emb['current']['recall']:.3f}")
    if dist:
        y = dist["youden"]
        print(f"{'':<22} distance  AUC {dist['auc']:.3f} youden "
              f"<={y['threshold']:.0f} P {y['precision']:.3f} "
              f"R {y['recall']:.3f}")
    for warning in result["warnings"]:
        print(f"{'':<22} warning: {warning.split(':')[0]}")
    return result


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
        unc = build_review_queue(report, order="uncertainty",
                                 include_rejected=True)
        kept = build_review_queue(report, order="risk")
        _show("full audit (89)", _label(risk, planted))
        _show("risk top-40", _label(risk, planted, budget=40))
        _show("uncertainty top-40", _label(unc, planted, budget=40))
        _show("kept only (39)", _label(kept, planted))
        # Stratified budget 40: 20 risk head (confirm leakage) +
        # 20 uncertainty head not already picked (audit the filter).
        picked = {(i["a"], i["b"]) for i in risk[:20]}
        extra = [i for i in unc
                 if (i["a"], i["b"]) not in picked][:20]
        chosen = picked | {(i["a"], i["b"]) for i in extra}
        strat = [{**i, "rank": 1 if (i["a"], i["b"]) in chosen
                  else 999} for i in risk]
        _show("stratified 20+20", _label(strat, planted, budget=40))
        _show("full audit, 5% flips",
              _label(risk, planted, flip=0.05))
        _show("full audit, 10% flips",
              _label(risk, planted, flip=0.10))


if __name__ == "__main__":
    main()
