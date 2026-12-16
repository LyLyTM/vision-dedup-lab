"""Benchmark the evidence trail (v0.5): does the explanation match truth?

Segment hashing says *that* two images match; explain_pair claims
*how* (same frame / crop of the other / shared sub-region) and, for a
crop, *where*. This benchmark applies transformation chains with known
ground truth to synthetic images and measures:

* recall@8 of the underlying segment distance;
* relation accuracy — strict (exact relation) and lenient (a crop
  explained as ``shared_subregion`` still localises a common region,
  so it counts as partially right, reported separately);
* IoU between the estimated crop rectangle and the true crop
  rectangle, when a crop relation is inferred (the estimate is
  quantised to the window ladder, so IoU < 1 by construction);
* false claims on unrelated pairs (relation must be ``no_match``);
* distance growth along a cumulative chain
  crop -> brightness -> noise -> quantise -> resize, the
  "transformation sequence" setting: each step is mild, the chain
  is not.

Crop fractions deliberately fall between ladder rungs, as in bench.py.
Run: PYTHONPATH=src python3 benchmarks/bench_evidence.py [n_images]
"""
from __future__ import annotations

import os
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

from synth import brightness, crop_frac, make_image, noise  # noqa: E402
from vision_dedup.evidence import explain_pair  # noqa: E402
from vision_dedup.hashes import resize_bilinear, segment_hashes  # noqa: E402

THRESHOLD = 8


def quantise(img, levels=16):
    step = 255.0 / (levels - 1)
    return [[round(v / step) * step for v in row] for row in img]


def resize_roundtrip(img, factor=0.5):
    h, w = len(img), len(img[0])
    small = resize_bilinear(img, max(8, int(w * factor)),
                            max(8, int(h * factor)))
    return resize_bilinear(small, w, h)


def iou(a, b) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    union = ((a[2] - a[0]) * (a[3] - a[1])
             + (b[2] - b[0]) * (b[3] - b[1]) - inter)
    return inter / union if union else 0.0


# name -> (transform, expected relation, true crop rect of B inside A)
SCENARIOS = {
    "bright+noise": (
        lambda im, s: noise(brightness(im, 20), 6, s),
        "same_frame", None),
    "resize+quantise": (
        lambda im, s: quantise(resize_roundtrip(im)),
        "same_frame", None),
    "center_crop78": (
        lambda im, s: crop_frac(im, .11, .11, .89, .89),
        "b_is_crop_of_a", (.11, .11, .89, .89)),
    "corner_crop78": (
        lambda im, s: crop_frac(im, 0, 0, .78, .78),
        "b_is_crop_of_a", (0.0, 0.0, .78, .78)),
    "wide_top70": (
        lambda im, s: crop_frac(im, 0, 0, 1, .70),
        "b_is_crop_of_a", (0.0, 0.0, 1.0, .70)),
    "tall_left70": (
        lambda im, s: crop_frac(im, 0, 0, .70, 1),
        "b_is_crop_of_a", (0.0, 0.0, .70, 1.0)),
    "crop+bright+noise": (
        lambda im, s: noise(brightness(
            crop_frac(im, .11, .11, .89, .89), -18), 7, s),
        "b_is_crop_of_a", (.11, .11, .89, .89)),
    "crop_then_crop": (  # centre 78% of centre 78% => 60.8% frame
        lambda im, s: crop_frac(crop_frac(im, .11, .11, .89, .89),
                                .11, .11, .89, .89),
        "b_is_crop_of_a", (.1958, .1958, .8042, .8042)),
}


def main() -> int:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    images = [make_image(1000 + i, size=80) for i in range(n)]
    base_hashes = [segment_hashes(im) for im in images]

    print(f"# Evidence trail benchmark (n={n} ảnh gốc 80x80, "
          f"ngưỡng {THRESHOLD})\n")
    print("| Chuỗi biến đổi | recall@8 | dist TB | quan hệ đúng "
          "(strict) | crop-or-shared | IoU khung crop TB |")
    print("|---|---|---|---|---|---|")
    for name, (fn, expected, true_rect) in SCENARIOS.items():
        dists, relations, ious = [], Counter(), []
        for i, img in enumerate(images):
            ev = explain_pair(base_hashes[i],
                              segment_hashes(fn(img, 5000 + i)),
                              threshold=THRESHOLD)
            dists.append(ev.distance)
            relations[ev.relation] += 1
            if true_rect is not None and ev.estimated_crop_rect:
                ious.append(iou(ev.estimated_crop_rect, true_rect))
        recall = sum(d <= THRESHOLD for d in dists) / n
        strict = relations[expected] / n
        lenient = (relations[expected]
                   + (relations["shared_subregion"]
                      if expected == "b_is_crop_of_a" else 0)) / n
        iou_str = f"{sum(ious) / len(ious):.3f} (n={len(ious)})" \
            if ious else "—"
        print(f"| {name} | {recall:.3f} | {sum(dists) / n:.1f} | "
              f"{strict:.3f} | {lenient:.3f} | {iou_str} |")
        extra = {k: v for k, v in relations.items() if k != expected}
        if extra:
            print(f"  quan hệ khác: {extra}")

    # Both reframed from a common original: A top-left 80%, B bottom-right 80%
    relations, dists = Counter(), []
    for img in images:
        a = segment_hashes(crop_frac(img, 0, 0, .80, .80))
        b = segment_hashes(crop_frac(img, .20, .20, 1, 1))
        ev = explain_pair(a, b, threshold=THRESHOLD)
        relations[ev.relation] += 1
        dists.append(ev.distance)
    print(f"\nboth_reframed (A góc TL 80%, B góc BR 80%): "
          f"recall@8={sum(d <= THRESHOLD for d in dists) / n:.3f} "
          f"dist TB={sum(dists) / n:.1f} quan hệ={dict(relations)}")

    # Unrelated pairs must not claim a relation.
    relations, dists = Counter(), []
    for i in range(n):
        ev = explain_pair(base_hashes[i], base_hashes[(i + 1) % n],
                          threshold=THRESHOLD)
        relations[ev.relation] += 1
        dists.append(ev.distance)
    print(f"unrelated ({n} cặp kề): dist TB={sum(dists) / n:.1f} "
          f"min={min(dists)} quan hệ={dict(relations)}")

    # Cumulative chain: distance after each mild step.
    steps = [
        ("crop78", lambda im, s: crop_frac(im, .11, .11, .89, .89)),
        ("+brightness", lambda im, s: brightness(im, 22)),
        ("+noise", lambda im, s: noise(im, 8, s)),
        ("+quantise16", lambda im, s: quantise(im)),
        ("+resize0.5", lambda im, s: resize_roundtrip(im)),
    ]
    print("\nChuỗi tích lũy (dist TB / recall@8 sau mỗi bước):")
    current = list(images)
    for name, fn in steps:
        current = [fn(im, 7000 + i) for i, im in enumerate(current)]
        evs = [explain_pair(base_hashes[i], segment_hashes(current[i]),
                            threshold=THRESHOLD) for i in range(n)]
        dists = [e.distance for e in evs]
        rel = Counter(e.relation for e in evs)
        print(f"  {name}: dist TB={sum(dists) / n:.1f} "
              f"recall@8={sum(d <= THRESHOLD for d in dists) / n:.3f} "
              f"quan hệ={dict(rel)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
