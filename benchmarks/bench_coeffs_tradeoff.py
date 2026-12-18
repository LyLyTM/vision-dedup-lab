"""v0.13 benchmark: DCT coefficient-block size vs verification quality.

The v0.10-v0.12 verifiers all embed the winning window pair with an
8x8 low-frequency DCT block (63 dims per plane after dropping DC).
This benchmark asks what a smaller block buys and costs: coeffs in
{2, 3, 4, 6, 8, 12} for the luma, per-channel RGB and opponent
embeddings, on synthetic colour photos with planted duplicates
(centre crop 78%, crop+brightness+noise, white-balance gains) versus
unrelated pairs. Winning windows come from the real segment hashes,
exactly as in scan's verification filter.

Reports, per coeffs: AUC separating planted from unrelated, median
planted distance, the threshold keeping 95% of planted pairs and how
many unrelated pairs survive it, and wall time per pair (both sides
embedded). Synthetic ground truth only -- recalibrate on real data.
"""
from __future__ import annotations

import os
import statistics
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

from synth import brightness, crop_frac, make_image, noise  # noqa: E402
from vision_dedup.hashes import hamming, segment_hashes  # noqa: E402
from vision_dedup.verify import (  # noqa: E402
    opponent_channels, region_color_embedding_distance,
    region_embedding_distance, region_opponent_embedding_distance)

N_BASE = 40
COEFFS = (2, 3, 4, 6, 8, 12)


def make_colour(seed: int):
    """Three correlated-but-distinct planes from one synthetic field."""
    base = make_image(seed)
    tint_r = make_image(seed + 7000)
    tint_b = make_image(seed + 9000)
    r = [[min(255.0, max(0.0, 0.75 * base[y][x] + 0.45 * tint_r[y][x]))
          for x in range(len(base[0]))] for y in range(len(base))]
    g = base
    b = [[min(255.0, max(0.0, 0.75 * base[y][x] + 0.45 * tint_b[y][x]))
          for x in range(len(base[0]))] for y in range(len(base))]
    return (r, g, b)


def luma(rgb):
    r, g, b = rgb
    return [[0.299 * r[y][x] + 0.587 * g[y][x] + 0.114 * b[y][x]
             for x in range(len(r[0]))] for y in range(len(r))]


def planted_variant(rgb, kind: int, seed: int):
    if kind == 0:      # centre crop 78%
        return tuple(crop_frac(c, .11, .11, .89, .89) for c in rgb)
    if kind == 1:      # crop + brightness + noise, per channel
        return tuple(noise(brightness(
            crop_frac(c, .11, .11, .89, .89), 20), 6, seed + i)
            for i, c in enumerate(rgb))
    # white-balance gains (per-channel gain: RGB embedding invariant)
    gains = (1.25, 1.0, 0.8)
    return tuple([[min(255.0, v * gains[i]) for v in row] for row in c]
                 for i, c in enumerate(rgb))


def winning_windows(a_rgb, b_rgb):
    sa = segment_hashes(luma(a_rgb))
    sb = segment_hashes(luma(b_rgb))
    best = min((hamming(ha, hb), i, j)
               for i, ha in enumerate(sa) for j, hb in enumerate(sb))
    return best[1], best[2]


def auc(planted, unrelated):
    wins = sum(1.0 if p < u else 0.5 if p == u else 0.0
               for p in planted for u in unrelated)
    return wins / (len(planted) * len(unrelated))


def main() -> None:
    bases = [make_colour(1000 + i) for i in range(N_BASE)]
    planted_pairs = []
    for i, rgb in enumerate(bases):
        variant = planted_variant(rgb, i % 3, 5000 + i)
        planted_pairs.append((rgb, variant, *winning_windows(rgb, variant)))
    unrelated_pairs = []
    for i in range(N_BASE):
        other = bases[(i + 17) % N_BASE]
        unrelated_pairs.append(
            (bases[i], other, *winning_windows(bases[i], other)))
    # Hard negatives: same base field (near-identical luma structure)
    # but different colour tints -- luma cannot separate these, the
    # colour signals must.
    hard_pairs = []
    for i in range(N_BASE):
        base = make_image(1000 + i)
        tint_r = make_image(31000 + i)
        tint_b = make_image(33000 + i)
        r = [[min(255.0, max(0.0, 0.75 * base[y][x]
                              + 0.45 * tint_r[y][x]))
              for x in range(len(base[0]))] for y in range(len(base))]
        b = [[min(255.0, max(0.0, 0.75 * base[y][x]
                              + 0.45 * tint_b[y][x]))
              for x in range(len(base[0]))] for y in range(len(base))]
        hard = (r, base, b)
        hard_pairs.append((bases[i], hard,
                           *winning_windows(bases[i], hard)))

    print(f"pairs: {len(planted_pairs)} planted (crop78 / "
          f"crop+bright+noise / white-balance) vs "
          f"{len(unrelated_pairs)} unrelated, 96x96 synthetic colour")
    print(f"{'coeffs':>6} {'dims':>5} {'signal':<9} {'AUC':>6} "
          f"{'med planted':>11} {'thr@95%':>8} {'unrel kept':>10} "
          f"{'ms/pair':>8}")
    signals = {
        "luma": lambda a, wa, b, wb, c: region_embedding_distance(
            luma(a), wa, luma(b), wb, coeffs=c),
        "rgb": lambda a, wa, b, wb, c: region_color_embedding_distance(
            a, wa, b, wb, coeffs=c),
        "opponent": lambda a, wa, b, wb, c:
            region_opponent_embedding_distance(a, wa, b, wb, coeffs=c),
        # v0.12 route (full-image opponent planes) for the cost delta
        "opp-slow": lambda a, wa, b, wb, c:
            region_color_embedding_distance(
                opponent_channels(a), wa, opponent_channels(b), wb,
                coeffs=c),
    }
    for coeffs in COEFFS:
        for name, fn in signals.items():
            t0 = time.perf_counter()
            planted = [fn(a, wa, b, wb, coeffs)
                       for a, b, wa, wb in planted_pairs]
            unrelated = [fn(a, wa, b, wb, coeffs)
                         for a, b, wa, wb in unrelated_pairs]
            elapsed = time.perf_counter() - t0
            hard = [fn(a, wa, b, wb, coeffs)
                    for a, b, wa, wb in hard_pairs]
            thr = sorted(planted)[int(0.95 * len(planted)) - 1]
            kept = sum(1 for u in unrelated if u <= thr)
            dims = coeffs * coeffs - 1
            print(f"{coeffs:>6} {dims:>5} {name:<9} "
                  f"{auc(planted, unrelated):>6.3f} "
                  f"{statistics.median(planted):>11.4f} {thr:>8.4f} "
                  f"{kept:>4}/{len(unrelated):<5} "
                  f"{elapsed / (len(planted) + len(unrelated)) * 1000:>8.2f} "
                  f"hardAUC={auc(planted, hard):.3f}")


if __name__ == "__main__":
    main()
