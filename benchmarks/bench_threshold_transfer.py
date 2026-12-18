"""Do CIFAR-calibrated verification cut-offs transfer to 64x64? (v0.25)

v0.24 found the opponent-embedding cut-offs calibrated on CIFAR
(coeffs=4/size=16: 0.026 planted-crop, v0.14; 0.035/0.075 full-frame
cleanup, v0.19) keep 0 of 271 Tiny ImageNet dirty-queue pairs.  Two
explanations: the pairs really are collisions, or the distance
distribution moves when images double in each dimension.  This
benchmark separates them with planted ground truth on real images:

  * Four variants of the same question: CIFAR-10 test at native
    32x32, CIFAR upscaled to 64x64, Tiny ImageNet val at native
    64x64, Tiny downscaled to 32x32.  If thresholds follow the
    pixel count, tiny32 matches cifar32 and cifar64 matches tiny64;
    if they follow image content, tiny32 matches tiny64.
  * Two regimes: full-frame photometric duplicates (brightness,
    contrast, noise, blur, white balance, 16-level quantize) scored
    at window 0, and crop duplicates (centre/corner/off-centre/wide)
    scored at the segment-hash winning window pair -- the dirty
    queue's actual operating point.
  * Positives are planted transforms of 400 sampled images per
    source; negatives are random pairs of distinct images (for the
    crop regime, scored at their own winning window pair, plus the
    subset conditioned on segment distance <= 8, which is the
    dirty queue itself).
  * Signals: opponent coeffs4/size16 (the v0.14 recommendation),
    opponent coeffs8/size32 (the scan default), luma coeffs4/size16,
    RGB coeffs4/size16.

Reported per variant/regime/signal: AUC, threshold at recall
0.90/0.95 with achieved FPR, bootstrap CI for the recall-0.95
threshold (opponent c4), recall/FPR at the legacy CIFAR cut-offs,
and the full transfer matrix of recall-0.95 thresholds between
variants.  Transforms are applied at the variant's resolution, the
way a duplicate at that size would actually be produced.

Datasets are not bundled.  Usage:

  python3 benchmarks/bench_threshold_transfer.py \
      /path/to/cifar-10-batches-bin /path/to/tiny-imagenet-200
"""
from __future__ import annotations

import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

from synth import blur, brightness, contrast, crop_frac, noise  # noqa: E402
from vision_dedup.datasets import (cifar10_record_to_rgb,  # noqa: E402
                                   iter_tiny_imagenet)
from vision_dedup.hashes import (hamming, load_rgb, resize_bilinear,  # noqa: E402
                                 segment_hashes)
from vision_dedup.thresholds import (  # noqa: E402
    bootstrap_threshold_ci, calibrate_from_distances, fpr_at,
    quantile, recall_at, threshold_at_recall)
from vision_dedup.verify import (color_embedding, embedding_distance,  # noqa: E402
                                 opponent_embedding, region_embedding)

SAMPLE = 400
NEG_PAIRS = 4000
CROP_NEG_PAIRS = 2000
LEGACY_CUTOFFS = (0.026, 0.035, 0.075)
SIGNALS = ("opponent_c4s16", "opponent_c8s32", "luma_c4s16",
           "rgb_c4s16")


def gray_of(rgb):
    r, g, b = rgb
    return [[0.299 * r[y][x] + 0.587 * g[y][x] + 0.114 * b[y][x]
             for x in range(len(r[0]))] for y in range(len(r))]


def resize_rgb(rgb, size):
    return tuple(resize_bilinear(chan, size, size) for chan in rgb)


def embed(signal, rgb, window=0):
    if signal == "opponent_c4s16":
        return opponent_embedding(rgb, window, coeffs=4, size=16)
    if signal == "opponent_c8s32":
        return opponent_embedding(rgb, window, coeffs=8, size=32)
    if signal == "luma_c4s16":
        return region_embedding(gray_of(rgb), window, coeffs=4,
                                size=16)
    if signal == "rgb_c4s16":
        return color_embedding(rgb, window, coeffs=4, size=16)
    raise ValueError(signal)


def quantize(chan, levels=16):
    step = 255.0 / (levels - 1)
    return [[round(v / step) * step for v in row] for row in chan]


def white_balance(rgb):
    gains = (1.15, 1.0, 0.85)
    return tuple([[min(255.0, v * gain) for v in row] for row in chan]
                 for chan, gain in zip(rgb, gains))


PHOTOMETRIC = {
    "brightness+25": lambda rgb, s: tuple(
        brightness(c, 25) for c in rgb),
    "contrast1.25": lambda rgb, s: tuple(
        contrast(c, 1.25) for c in rgb),
    "noise_sigma8": lambda rgb, s: tuple(
        noise(c, 8, s + 17 * k) for k, c in enumerate(rgb)),
    "blur3x3": lambda rgb, s: tuple(blur(c) for c in rgb),
    "white_balance": lambda rgb, s: white_balance(rgb),
    "quantize16": lambda rgb, s: tuple(quantize(c) for c in rgb),
}

CROPS = {
    "center_crop78": lambda rgb, s: tuple(
        crop_frac(c, .11, .11, .89, .89) for c in rgb),
    "corner_crop78": lambda rgb, s: tuple(
        crop_frac(c, 0, 0, .78, .78) for c in rgb),
    "offcenter_crop": lambda rgb, s: tuple(
        crop_frac(c, .18, .04, .93, .79) for c in rgb),
    "wide_top70": lambda rgb, s: tuple(
        crop_frac(c, 0, 0, 1, .70) for c in rgb),
}


def load_cifar(directory):
    path = os.path.join(directory, "test_batch.bin")
    with open(path, "rb") as fh:
        data = fh.read()
    record = 1 + 3 * 32 * 32
    stride = (len(data) // record) // SAMPLE
    return [cifar10_record_to_rgb(data[i * record:(i + 1) * record])
            for i in range(0, len(data) // record, stride)][:SAMPLE]


def load_tiny(directory):
    paths = [path for split, index, _label, _wnid, path
             in iter_tiny_imagenet(directory)
             if split == "val" and index % (10000 // SAMPLE) == 0]
    return [load_rgb(p) for p in paths[:SAMPLE]]


def winning_window(query_segments, reference_segments):
    best = None
    for qi, q in enumerate(query_segments):
        for ri, r in enumerate(reference_segments):
            d = hamming(q, r)
            if best is None or d < best[0]:
                best = (d, qi, ri)
    return best  # (segment distance, query window, reference window)


def measure_variant(name, images, rng):
    """Return {(regime, signal): (positives, negatives, per_transform)}"""
    n = len(images)
    grays = [gray_of(rgb) for rgb in images]
    segments = [segment_hashes(g) for g in grays]
    base = {sig: [embed(sig, rgb) for rgb in images]
            for sig in SIGNALS}
    neg_pairs = []
    while len(neg_pairs) < NEG_PAIRS:
        a, b = rng.randrange(n), rng.randrange(n)
        if a != b:
            neg_pairs.append((a, b))
    out = {}

    # ---- full-frame photometric regime
    for sig in SIGNALS:
        per_transform = {}
        positives = []
        for tname, fn in PHOTOMETRIC.items():
            dists = [embedding_distance(
                base[sig][k], embed(sig, fn(rgb, 3000 + k)))
                for k, rgb in enumerate(images)]
            per_transform[tname] = dists
            positives.extend(dists)
        negatives = [embedding_distance(base[sig][a], base[sig][b])
                     for a, b in neg_pairs]
        out[("full", sig)] = (positives, negatives, per_transform)

    # ---- segment-window crop regime (opponent c4s16 + luma c4s16)
    # Cache every base image's window embeddings for the two signals.
    window_emb = {
        sig: [[embed(sig, rgb, w) for w in range(len(segments[0]))]
              for rgb in images]
        for sig in ("opponent_c4s16", "luma_c4s16")}
    crop_neg_pairs = neg_pairs[:CROP_NEG_PAIRS]
    neg_winning = [winning_window(segments[a], segments[b])
                   for a, b in crop_neg_pairs]
    seg_recall = {}
    for sig in ("opponent_c4s16", "luma_c4s16"):
        per_transform = {}
        positives = []
        for tname, fn in CROPS.items():
            dists = []
            hits = 0
            for k, rgb in enumerate(images):
                cropped = fn(rgb, 4000 + k)
                dist, qw, rw = winning_window(
                    segments[k], segment_hashes(gray_of(cropped)))
                hits += dist <= 8
                dists.append(embedding_distance(
                    window_emb[sig][k][qw],
                    embed(sig, cropped, rw)))
            per_transform[tname] = dists
            positives.extend(dists)
            if sig == "opponent_c4s16":
                seg_recall[tname] = hits / n
        negatives = [embedding_distance(
            window_emb[sig][a][qw], window_emb[sig][b][rw])
            for (a, b), (_d, qw, rw)
            in zip(crop_neg_pairs, neg_winning)]
        out[("crop", sig)] = (positives, negatives, per_transform)
    dirty = [d for d, _qw, _rw in neg_winning if d <= 8]
    print(f"{name}: segment<=8 share of random pairs "
          f"{len(dirty)}/{len(neg_winning)} "
          f"({len(dirty) / len(neg_winning):.3f}); planted-crop "
          f"segment recall " + ", ".join(
              f"{k} {v:.3f}" for k, v in seg_recall.items()))
    if dirty:
        sig = "opponent_c4s16"
        dirty_opp = [embedding_distance(
            window_emb[sig][a][qw], window_emb[sig][b][rw])
            for (a, b), (d, qw, rw)
            in zip(crop_neg_pairs, neg_winning) if d <= 8]
        print(f"  dirty-queue negatives (segment<=8): opponent "
              f"quantiles q10/50/90 "
              f"{quantile(dirty_opp, 0.1):.4f}/"
              f"{quantile(dirty_opp, 0.5):.4f}/"
              f"{quantile(dirty_opp, 0.9):.4f}, share <=0.075 "
              f"{fpr_at(dirty_opp, 0.075):.3f}")
    return out


def report(variants):
    for regime in ("full", "crop"):
        signals = SIGNALS if regime == "full" else (
            "opponent_c4s16", "luma_c4s16")
        for sig in signals:
            print(f"\n== {regime} / {sig} ==")
            print("variant      AUC    thr@R90 (FPR)      "
                  "thr@R95 (FPR)      pos q50   neg q10")
            thresholds = {}
            for name, data in variants.items():
                pos, neg, _per = data[(regime, sig)]
                cal = calibrate_from_distances(pos, neg)
                thresholds[name] = cal.by_recall[0.95][0]
                print(f"{name:12s} {cal.auc:.3f}  "
                      f"{cal.by_recall[0.90][0]:.4f} "
                      f"({cal.by_recall[0.90][2]:.4f})   "
                      f"{cal.by_recall[0.95][0]:.4f} "
                      f"({cal.by_recall[0.95][2]:.4f})   "
                      f"{cal.positive_quantiles[0.5]:.4f}   "
                      f"{cal.negative_quantiles[0.1]:.4f}")
                if sig == "opponent_c4s16":
                    lo, hi = bootstrap_threshold_ci(
                        pos, 0.95, reps=400, seed=20261218)
                    legacy = ", ".join(
                        f"<={c}: R {recall_at(pos, c):.3f}/"
                        f"FPR {fpr_at(neg, c):.4f}"
                        for c in LEGACY_CUTOFFS)
                    print(f"             thr@R95 bootstrap 95% CI "
                          f"[{lo:.4f}, {hi:.4f}]; legacy {legacy}")
            if sig == "opponent_c4s16":
                print("transfer of thr@R95 (rows: calibrated on, "
                      "cols: applied to; recall/FPR):")
                names = list(variants)
                print("             " + "  ".join(
                    f"{name:>15s}" for name in names))
                for src in names:
                    cells = []
                    for dst in names:
                        pos, neg, _per = variants[dst][(regime, sig)]
                        cells.append(
                            f"{recall_at(pos, thresholds[src]):.3f}/"
                            f"{fpr_at(neg, thresholds[src]):.4f}")
                    print(f"{src:12s} " + "  ".join(
                        f"{c:>15s}" for c in cells))
                print("per-transform recall at cifar32 thr@R95 / "
                      "own thr@R95:")
                src_thr = thresholds["cifar32"]
                for name, data in variants.items():
                    _pos, _neg, per = data[(regime, sig)]
                    own = thresholds[name]
                    print(f"  {name:12s} " + ", ".join(
                        f"{t} {recall_at(d, src_thr):.3f}/"
                        f"{recall_at(d, own):.3f}"
                        for t, d in per.items()))


def main(cifar_dir: str, tiny_dir: str) -> None:
    t0 = time.perf_counter()
    cifar = load_cifar(cifar_dir)
    tiny = load_tiny(tiny_dir)
    print(f"loaded {len(cifar)} CIFAR-10 test + {len(tiny)} "
          f"Tiny ImageNet val images ({time.perf_counter() - t0:.1f}s)")
    rng = random.Random(20261218)
    variants = {}
    for name, images in (
            ("cifar32", cifar),
            ("cifar64up", [resize_rgb(rgb, 64) for rgb in cifar]),
            ("tiny64", tiny),
            ("tiny32down", [resize_rgb(rgb, 32) for rgb in tiny])):
        t = time.perf_counter()
        variants[name] = measure_variant(name, images, rng)
        print(f"{name} measured in {time.perf_counter() - t:.1f}s")
    report(variants)
    print(f"\ntotal {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
