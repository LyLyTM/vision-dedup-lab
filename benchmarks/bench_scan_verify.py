"""v0.11 benchmark: verification filter inside `scan`, end to end.

Builds a synthetic dataset with ground truth -- 40 train images,
40 planted test duplicates (centre crop 78%, corner crop 74%,
crop+brightness+noise, photometric) and 40 unrelated test images --
then scans it four ways: segment <= 8 alone, + nMAD16 <= 15,
+ embedding <= 0.072, + both (the v0.9/v0.10 CIFAR-10 operating
point, applied unchanged to 96x96 synthetic photos).

Reports planted-duplicate recall, false-positive pairs (any kept
pair that is not a planted duplicate), leakage pairs, and wall time.
A warm-up scan fills the incremental hash cache first, so the time
difference isolates the verification filter's own cost (lazy pixel
loads + embedding/nMAD per candidate pair).
"""
from __future__ import annotations

import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

from synth import brightness, crop_frac, make_image, noise, write_pgm  # noqa: E402
from vision_dedup.scan import scan  # noqa: E402

N_BASE = 40
N_UNRELATED = 40


def build(root: str) -> set:
    """Write the dataset; return planted (train, test) path pairs."""
    os.makedirs(os.path.join(root, "train"))
    os.makedirs(os.path.join(root, "test"))
    planted = set()
    for i in range(N_BASE):
        img = make_image(1000 + i)
        train_rel = f"train/base_{i:02d}.pgm"
        write_pgm(img, os.path.join(root, train_rel))
        kind = i % 4
        if kind == 0:
            variant = crop_frac(img, .11, .11, .89, .89)      # centre 78%
        elif kind == 1:
            variant = crop_frac(img, .26, .26, 1, 1)          # corner 74%
        elif kind == 2:
            variant = noise(brightness(
                crop_frac(img, .11, .11, .89, .89), 20), 6, 5000 + i)
        else:
            variant = noise(brightness(img, -20), 6, 6000 + i)
        test_rel = f"test/dup_{i:02d}.pgm"
        write_pgm(variant, os.path.join(root, test_rel))
        planted.add(frozenset((train_rel, test_rel)))
    for i in range(N_UNRELATED):
        write_pgm(make_image(2000 + i),
                  os.path.join(root, "test", f"other_{i:02d}.pgm"))
    return planted


def main() -> None:
    with tempfile.TemporaryDirectory() as root:
        planted = build(root)
        cache = os.path.join(root, "cache.json")
        configs = [
            ("segment<=8", {}),
            ("+ nMAD16<=15", {"verify_nmad_max": 15.0}),
            ("+ embedding<=0.072", {"verify_embedding_max": 0.072}),
            ("+ both", {"verify_embedding_max": 0.072,
                        "verify_nmad_max": 15.0}),
        ]
        scan(root, method="segment", threshold=8, cache_path=cache)
        print(f"dataset: {N_BASE} train + {N_BASE} planted dup + "
              f"{N_UNRELATED} unrelated test (96x96 synthetic)")
        print(f"{'config':<22} {'cand':>5} {'kept':>5} {'rej':>4} "
              f"{'recall':>7} {'FP':>4} {'leak':>5} {'time':>7}")
        for name, kwargs in configs:
            t0 = time.perf_counter()
            report = scan(root, method="segment", threshold=8,
                          cache_path=cache, **kwargs)
            elapsed = time.perf_counter() - t0
            kept = {frozenset((a, b)) for a, b, _ in report.pairs}
            recall = len(kept & planted) / len(planted)
            fp = len(kept - planted)
            print(f"{name:<22} {report.candidates_before_verify:>5} "
                  f"{len(report.pairs):>5} {len(report.rejected_pairs):>4} "
                  f"{recall:>7.3f} {fp:>4} {len(report.leakage):>5} "
                  f"{elapsed:>6.2f}s")
            if kwargs:
                embs = [v["embedding_distance"]
                        for v in report.verification.values()
                        if v["embedding_distance"] is not None]
                print(f"  embedding distances over candidates: "
                      f"min {min(embs):.4f} max {max(embs):.4f}")


if __name__ == "__main__":
    main()
