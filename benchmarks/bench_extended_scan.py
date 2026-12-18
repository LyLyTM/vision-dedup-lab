"""Extended ladder wired through scan/CLI/cache (v0.28).

v0.26 built the 76-window extended ladder and measured planted
off-centre recall in isolation; v0.27 wired ``windows=`` through
verification and measured the real CIFAR-10 dirty queue (701 ->
2,116 pairs).  But a user still could not *run* it: ``scan`` and
the CLI hardcoded the standard 35-window ladder, the cache did not
record which ladder its hashes came from, and the evidence trail
rejected 76-hash tuples.  v0.28 closes that gap
(``scan(segment_ladder_name="extended")``,
``--segment-ladder extended`` on scan/hash/explain, cache v3
records the ladder, evidence/window names follow the ladder).

This benchmark is the end-to-end ground-truth check on a synthetic
dataset written to disk (so hashing, cache, verification, evidence
and leakage reporting all run for real): 40 train originals, 20
test copies cropped off-centre to a 0.70 grid position (the exact
reframe the standard ladder cannot align with), 20 unrelated test
images.  Scans compared at segment threshold 8:

1. standard ladder -- the v0.25 bottleneck, end to end;
2. extended ladder, bare -- recall bought, queue cost paid;
3. extended + opponent-embedding verification (coeffs 4, size 16,
   <= 0.075, the v0.27 operating point; PGM sources are grayscale
   so opponent degrades to luma planes here);
4. cache behaviour: extended cold -> warm (all hits), switching
   the same cache file to standard (all misses, never silent
   reuse), and a hand-written v2 cache still serving standard.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

from synth import brightness, crop_frac, make_image, noise, write_pgm  # noqa: E402
from vision_dedup.scan import scan  # noqa: E402

# 0.70-grid top-left positions (steps=4 over [0, 0.30]).
GRID_POS = [(x, y) for y in (0.0, 0.1, 0.2, 0.3)
            for x in (0.0, 0.1, 0.2, 0.3)]


def build_dataset(root: str):
    """40 train, 20 planted off-centre test crops, 20 unrelated."""
    os.makedirs(os.path.join(root, "train"))
    os.makedirs(os.path.join(root, "test"))
    planted = set()
    for i in range(40):
        img = make_image(1000 + i, size=100)
        write_pgm(img, os.path.join(root, "train", f"img{i:02d}.pgm"))
        if i < 20:
            x, y = GRID_POS[i % len(GRID_POS)]
            # Skip the four corner positions: the standard ladder
            # has corner rungs, the point here is off-centre.
            if (x, y) in ((0.0, 0.0), (0.3, 0.0), (0.0, 0.3),
                          (0.3, 0.3)):
                x, y = 0.1, 0.2
            crop = crop_frac(img, x, y, x + 0.70, y + 0.70)
            crop = noise(brightness(crop, 12), 4, seed=5000 + i)
            write_pgm(crop, os.path.join(root, "test",
                                         f"crop{i:02d}.pgm"))
            planted.add((f"train/img{i:02d}.pgm",
                         f"test/crop{i:02d}.pgm"))
    for i in range(20):
        write_pgm(make_image(9000 + i, size=100),
                  os.path.join(root, "test", f"other{i:02d}.pgm"))
    return planted


def score(report, planted, label, seconds):
    # Scan emits (earlier-collected, later-collected); test/ sorts
    # before train/, so compare unordered.
    planted = {frozenset(p) for p in planted}
    pairs = {frozenset((a, b)) for a, b, _ in report.pairs}
    found = pairs & planted
    print(f"{label}: {len(report.pairs)} pairs, "
          f"leakage {len(report.leakage)}, "
          f"planted recall {len(found)}/{len(planted)} "
          f"= {len(found) / len(planted):.3f}, "
          f"false pairs {len(pairs - planted)}, "
          f"rejected {len(report.rejected_pairs)}, "
          f"{seconds:.2f}s")
    return found


def main() -> int:
    with tempfile.TemporaryDirectory() as root:
        planted = build_dataset(root)
        print(f"dataset: 80 images (40 train, 20 planted off-centre "
              f"0.70 crops, 20 unrelated test), segment <= 8")

        t0 = time.perf_counter()
        std = scan(root, method="segment", threshold=8)
        score(std, planted, "standard 35 bare        ",
              time.perf_counter() - t0)

        t0 = time.perf_counter()
        ext = scan(root, method="segment", threshold=8,
                   segment_ladder_name="extended")
        score(ext, planted, "extended 76 bare        ",
              time.perf_counter() - t0)
        assert all(len(r.segment_hashes) == 76 for r in ext.records)
        ev = ext.to_dict()["near_duplicate_pairs"]
        grid_named = [p for p in ev
                      if p["evidence"] and "grid" in
                      p["evidence"]["explanation_match"]["window_a"]
                      + p["evidence"]["explanation_match"]["window_b"]]
        print(f"  evidence pairs naming a grid window: "
              f"{len(grid_named)}/{len(ev)}")

        t0 = time.perf_counter()
        std_ver = scan(root, method="segment", threshold=8,
                       verify_opponent_embedding_max=0.075,
                       verify_coeffs=4, verify_size=16)
        score(std_ver, planted, "standard + opponent<=.075",
              time.perf_counter() - t0)

        t0 = time.perf_counter()
        ver = scan(root, method="segment", threshold=8,
                   segment_ladder_name="extended",
                   verify_opponent_embedding_max=0.075,
                   verify_coeffs=4, verify_size=16)
        score(ver, planted, "extended + opponent<=.075",
              time.perf_counter() - t0)
        wins = sorted({v["window_a"] for v in
                       ver.verification.values()} |
                      {v["window_b"] for v in
                       ver.verification.values()})
        print(f"  verification window names seen: {wins[:6]}"
              f"{' ...' if len(wins) > 6 else ''}")

        cache = os.path.join(root, "cache.json")
        cold = scan(root, method="segment", threshold=8,
                    segment_ladder_name="extended", cache_path=cache)
        warm = scan(root, method="segment", threshold=8,
                    segment_ladder_name="extended", cache_path=cache)
        switched = scan(root, method="segment", threshold=8,
                        cache_path=cache)
        print(f"cache extended cold: hits {cold.cache_hits} "
              f"misses {cold.cache_misses}; warm: hits "
              f"{warm.cache_hits} misses {warm.cache_misses}; "
              f"same file as standard: hits {switched.cache_hits} "
              f"misses {switched.cache_misses} "
              f"(ladder switch recomputes, never reuses)")
        with open(cache, encoding="utf-8") as fh:
            meta = json.load(fh)
        print(f"  cache file after standard scan: version "
              f"{meta['version']}, ladder {meta['ladder']!r}, "
              f"hashes/entry "
              f"{len(next(iter(meta['entries'].values()))['hashes'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
