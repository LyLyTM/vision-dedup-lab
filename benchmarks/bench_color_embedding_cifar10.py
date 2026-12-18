"""Per-channel colour DCT embedding on CIFAR-10 (v0.12).

v0.10's winner was the luma DCT embedding (AUC 0.997 separating
planted crops from diff-label collisions; 21 pairs at same-label
1.000 at planted-crop recall 0.75). But luma is a projection: colour
layout is discarded before verification ever sees it, and the
runner-up signal was per-channel colour nMAD (AUC 0.982). This
benchmark asks whether embedding the colour channels themselves --
the same light DCT embedding applied per plane -- beats both, on
the *same* exact 1,000 x 10,000 subset and planted transforms:

  * embedding8        luma DCT embedding (v0.10 winner)
  * color_embedding   RGB planes, equal weight, each plane
                      L2-normalised on its own (per-channel gain /
                      white balance cancels exactly)
  * color_luma_w      RGB planes weighted (0.299, 0.587, 0.114)
  * opponent_embedding  Y / R-G / B-(R+G)/2 planes, equal weight
  * color_nmad, nmad16  pixel-space references from v0.9/v0.10

Planted transforms add colour-specific ones on top of the v0.10 set:
white balance (per-channel gain), saturation x0.5 / x1.5 around
luma, a grayscale copy (colour removed), an R/B channel swap, and
crop + white balance. A duplicate whose colour was edited is still
a duplicate, so per-transform recall shows what each signal charges
for colour edits; the operating point stays calibrated on pooled
planted *crops* exactly as in v0.10. Same-label is a noisy proxy,
read as a precision lower bound, as in v0.7-v0.10.

The dataset is not bundled. Download cifar-10-binary.tar.gz from
https://www.cs.toronto.edu/~kriz/cifar.html, extract, and run:

  python3 benchmarks/bench_color_embedding_cifar10.py /path/to/cifar-10-batches-bin
"""
from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

from bench_verify_cifar10 import auc, luma, median, quantile_threshold  # noqa: E402
from synth import brightness, crop_frac, noise  # noqa: E402
from vision_dedup.datasets import (cifar10_record_to_gray,  # noqa: E402
                                   cifar10_record_to_rgb,
                                   iter_cifar10_binary)
from vision_dedup.hashes import hamming, segment_hashes  # noqa: E402
from vision_dedup.twostage import segment_match_search  # noqa: E402
from vision_dedup.verify import (pair_features,  # noqa: E402
                                 region_color_embedding_distance)

TEST_STRIDE = 10    # 1,000 test images (same subset as v0.9/v0.10)
TRAIN_STRIDE = 5    # 10,000 train images
LUMA_WEIGHTS = (0.299, 0.587, 0.114)

SIGNALS = ("embedding8", "color_embedding", "color_luma_w",
           "opponent_embedding", "color_nmad", "nmad16")


def signal_value(name, rec):
    feats = rec["feats"]
    if name == "embedding8":
        return feats.embedding_distance
    if name == "color_embedding":
        return feats.color_embedding_distance
    if name == "opponent_embedding":
        return feats.opponent_embedding_distance
    if name == "color_nmad":
        return feats.color_nmad
    if name == "nmad16":
        return feats.nmad16
    return rec["color_luma_w"]


def clip(v):
    return min(255.0, max(0.0, v))


def main(directory: str) -> None:
    t0 = time.perf_counter()
    labels = {"train": [], "test": []}
    raw = {"train": [], "test": []}
    segments = {"train": {}, "test": {}}
    seg_time = 0.0
    for split, index, label, gray, pixels in iter_cifar10_binary(directory):
        stride = TEST_STRIDE if split == "test" else TRAIN_STRIDE
        if index % stride:
            continue
        pos = len(labels[split])
        labels[split].append(label)
        raw[split].append(pixels)
        t = time.perf_counter()
        segments[split][str(pos)] = segment_hashes(gray)
        seg_time += time.perf_counter() - t
    n_test, n_train = len(labels["test"]), len(labels["train"])
    print(f"subset {n_test} test x {n_train} train; segment hashing "
          f"{n_test + n_train} images took {seg_time:.1f}s")

    t = time.perf_counter()
    result = segment_match_search(segments["test"], segments["train"],
                                  segment_threshold=8)
    print(f"segment-first <= 8: {len(result.matches)} pairs, "
          f"{result.distance_evals} exact distance evals, "
          f"{time.perf_counter() - t:.1f}s")

    cache = {"train": {}, "test": {}}

    def images_of(split, pos):
        if pos not in cache[split]:
            record = bytes([labels[split][pos]]) + raw[split][pos]
            cache[split][pos] = (cifar10_record_to_gray(record),
                                 cifar10_record_to_rgb(record))
        return cache[split][pos]

    def features(q_gray, q_seg, q_win, q_rgb,
                 r_gray, r_seg, r_win, r_rgb):
        feats = pair_features(q_gray, q_seg, q_win,
                              r_gray, r_seg, r_win,
                              query_channels=q_rgb,
                              reference_channels=r_rgb)
        luma_w = region_color_embedding_distance(
            q_rgb, q_win, r_rgb, r_win, weights=LUMA_WEIGHTS)
        return {"feats": feats, "color_luma_w": luma_w}

    t = time.perf_counter()
    pairs = []
    for m in result.matches:
        test_i, train_i = int(m.query_id), int(m.reference_id)
        q_gray, q_rgb = images_of("test", test_i)
        r_gray, r_rgb = images_of("train", train_i)
        rec = features(q_gray, segments["test"][m.query_id],
                       m.query_window, q_rgb,
                       r_gray, segments["train"][m.reference_id],
                       m.reference_window, r_rgb)
        rec.update({"test": test_i, "train": train_i,
                    "same": labels["test"][test_i]
                    == labels["train"][train_i]})
        pairs.append(rec)
    feat_time = time.perf_counter() - t
    print(f"features for {len(pairs)} candidate pairs: {feat_time:.2f}s "
          f"({feat_time / max(1, len(pairs)) * 1e3:.1f} ms/pair)")

    # ---- planted transforms of 300 real test photos (v0.10 + colour)
    def crop_channels(chans, *box):
        return tuple(crop_frac(c, *box) for c in chans)

    def bright_noise(chans):
        return tuple(noise(brightness(c, 20), 6, 7 + i)
                     for i, c in enumerate(chans))

    def white_balance(chans, gains=(1.25, 1.0, 0.75)):
        return tuple([[clip(v * gain) for v in row] for row in chan]
                     for chan, gain in zip(chans, gains))

    def saturation(chans, factor):
        gray = luma(chans)
        return tuple([[clip(gray[y][x] + factor * (chan[y][x]
                                                   - gray[y][x]))
                       for x in range(len(gray[0]))]
                      for y in range(len(gray))] for chan in chans)

    def grayscale_copy(chans):
        gray = luma(chans)
        return (gray, gray, gray)

    transforms = {
        "center75": lambda ch: crop_channels(ch, .125, .125, .875, .875),
        "corner66": lambda ch: crop_channels(ch, 0, 0, .66, .66),
        "band70": lambda ch: crop_channels(ch, 0, 0, 1, .70),
        "center75+bright+noise": lambda ch: bright_noise(
            crop_channels(ch, .125, .125, .875, .875)),
        "bright+noise (no crop)": bright_noise,
        "white_balance": white_balance,
        "saturation0.5": lambda ch: saturation(ch, 0.5),
        "saturation1.5": lambda ch: saturation(ch, 1.5),
        "grayscale_copy": grayscale_copy,
        "swap_rb": lambda ch: (ch[2], ch[1], ch[0]),
        "center75+white_balance": lambda ch: white_balance(
            crop_channels(ch, .125, .125, .875, .875)),
    }
    sources = []
    for split, index, label, gray, pixels in iter_cifar10_binary(directory):
        if split == "test" and index % 33 == 0 and len(sources) < 300:
            record = bytes([label]) + pixels
            sources.append((gray, cifar10_record_to_rgb(record)))
    planted = {name: [] for name in transforms}
    for gray, rgb in sources:
        rseg = segment_hashes(gray)
        for name, fn in transforms.items():
            moved_rgb = fn(rgb)
            moved = luma(moved_rgb)
            qseg = segment_hashes(moved)
            dist, qwin, rwin = min(
                (hamming(q, r), qi, ri)
                for qi, q in enumerate(qseg)
                for ri, r in enumerate(rseg))
            rec = features(moved, qseg, qwin, moved_rgb,
                           gray, rseg, rwin, rgb)
            rec["seg"] = dist
            planted[name].append(rec)
    crop_names = [n for n in transforms
                  if n in ("center75", "corner66", "band70",
                           "center75+bright+noise")]
    pooled = [rec for n in crop_names for rec in planted[n]
              if rec["seg"] <= 8]
    print(f"\nplanted: {len(sources)} sources x {len(transforms)} "
          f"transforms; pooled crop pairs with segment <= 8: "
          f"{len(pooled)}/{300 * len(crop_names)}")

    def summarise(name, kept):
        touched = len({p["test"] for p in kept})
        same = (sum(p["same"] for p in kept) / len(kept)) if kept \
            else float("nan")
        print(f"  {name:46s} {len(kept):5d} pairs, {touched:5d} test "
              f"({touched / n_test:.2%}), same-label {same:.3f}")
        return same

    diff_pairs = [p for p in pairs if not p["same"]]
    same_pairs = [p for p in pairs if p["same"]]
    print(f"\nper-signal separation (subset same-label {len(same_pairs)} "
          f"vs diff-label {len(diff_pairs)}; planted pooled crop "
          f"{len(pooled)} vs diff-label):")
    print(f"  {'signal':20s} {'AUC same':>9s} {'AUC planted':>11s} "
          f"{'med same':>9s} {'med diff':>9s} {'med planted':>11s}")
    for name in SIGNALS:
        get = lambda r, n=name: signal_value(n, r)  # noqa: E731
        print(f"  {name:20s} "
              f"{auc([get(p) for p in same_pairs], [get(p) for p in diff_pairs], True):9.3f} "
              f"{auc([get(r) for r in pooled], [get(p) for p in diff_pairs], True):11.3f} "
              f"{median([get(p) for p in same_pairs]):9.3f} "
              f"{median([get(p) for p in diff_pairs]):9.3f} "
              f"{median([get(r) for r in pooled]):11.3f}")

    print("\noperating points at matched planted-crop recall ~0.75 "
          "(threshold from pooled planted crops, segment <= 8 "
          "precondition):")
    thresholds = {}
    for name in SIGNALS:
        get = lambda r, n=name: signal_value(n, r)  # noqa: E731
        thr = quantile_threshold([get(r) for r in pooled], 0.75, True)
        thresholds[name] = thr
        kept = [p for p in pairs if get(p) <= thr]
        recall = sum(get(r) <= thr for r in pooled) / len(pooled)
        summarise(f"{name} <= {thr:.3f} (planted recall {recall:.3f})",
                  kept)

    print("\nAND-combinations with the v0.9 rule (nmad16 <= 15):")
    base = [p for p in pairs if p["feats"].nmad16 <= 15.0]
    base_planted = [r for r in pooled if r["feats"].nmad16 <= 15.0]
    print(f"  base {len(base)} pairs, planted recall "
          f"{len(base_planted) / len(pooled):.3f}")
    for name in SIGNALS:
        if name == "nmad16":
            continue
        get = lambda r, n=name: signal_value(n, r)  # noqa: E731
        for target in (0.95, 0.90):
            thr = quantile_threshold([get(r) for r in base_planted],
                                     target, True)
            kept = [p for p in base if get(p) <= thr]
            kept_planted = sum(get(r) <= thr for r in base_planted)
            summarise(
                f"+ {name} <= {thr:.3f} "
                f"(keeps {kept_planted / max(1, len(base_planted)):.3f} "
                f"of base planted)", kept)

    print("\nplanted recall per transform at each signal's pooled-crop "
          "threshold (segment <= 8 precondition included):")
    header = "  ".join(f"{name:>18s}" for name in SIGNALS)
    print(f"  {'transform':24s} {'seg<=8':>7s}  {header}")
    for tname, records in planted.items():
        seg_ok = [r for r in records if r["seg"] <= 8]
        cells = []
        for name in SIGNALS:
            get = lambda r, n=name: signal_value(n, r)  # noqa: E731
            thr = thresholds[name]
            cells.append(
                f"{sum(get(r) <= thr for r in seg_ok) / len(records):18.3f}")
        print(f"  {tname:24s} {len(seg_ok) / len(records):7.3f}  "
              + "  ".join(cells))

    print("\nmedian signal value per planted transform "
          "(segment <= 8 pairs only):")
    print(f"  {'transform':24s}  {header}")
    for tname, records in planted.items():
        seg_ok = [r for r in records if r["seg"] <= 8]
        cells = []
        for name in SIGNALS:
            get = lambda r, n=name: signal_value(n, r)  # noqa: E731
            cells.append(f"{median([get(r) for r in seg_ok]):18.3f}")
        print(f"  {tname:24s}  " + "  ".join(cells))

    print(f"\ntotal {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
