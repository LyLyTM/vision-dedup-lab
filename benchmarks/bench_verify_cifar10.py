"""Stronger verification of segment-first candidates on CIFAR-10 (v0.10).

v0.9 left segment <= 8 + nMAD16 <= 15 at 79 pairs / 3.50% of test
touched / same-label 0.696 on the exact 1,000 x 10,000 subset, keeping
0.75-0.80 of planted crops. This benchmark asks whether richer
verification signals (vision_dedup.verify) beat that single number on
the *same* subset and the *same* planted transforms:

  * window support -- how many window pairs / distinct windows agree
    within threshold, not just the winning pair (free: hashes only);
  * multi-scale nMAD (8/16/32);
  * gradient-magnitude MAD of the winning windows;
  * per-channel colour nMAD (luma discards colour);
  * light DCT embedding cosine distance (8x8 and 4x4 coefficients,
    DC dropped) -- the magnitudes pHash binarises away.

For each signal: AUC separating planted true duplicates from
diff-label candidate pairs, AUC on the same-label proxy inside the
subset, and the operating point at matched planted-crop recall
(threshold chosen for ~0.75 pooled planted recall, then subset pairs
kept / test touched / same-label). AND-combinations with the v0.9
rule are swept too. Same-label is a noisy proxy (a true duplicate
shares a label, but most same-label pairs are not duplicates), so
read it as a precision lower bound, exactly as in v0.7-v0.9.

The dataset is not bundled. Download cifar-10-binary.tar.gz from
https://www.cs.toronto.edu/~kriz/cifar.html, extract, and run:

  python3 benchmarks/bench_verify_cifar10.py /path/to/cifar-10-batches-bin
"""
from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

from synth import brightness, crop_frac, noise  # noqa: E402
from vision_dedup.datasets import (cifar10_record_to_gray,  # noqa: E402
                                   cifar10_record_to_rgb,
                                   iter_cifar10_binary)
from vision_dedup.hashes import hamming, segment_hashes  # noqa: E402
from vision_dedup.twostage import segment_match_search  # noqa: E402
from vision_dedup.verify import pair_features  # noqa: E402

TEST_STRIDE = 10    # 1,000 test images (same subset as v0.9)
TRAIN_STRIDE = 5    # 10,000 train images

# feature name -> (extractor, lower_is_better)
FEATURES = {
    "nmad8": (lambda f: f.nmad8, True),
    "nmad16": (lambda f: f.nmad16, True),
    "nmad32": (lambda f: f.nmad32, True),
    "gradient_mad": (lambda f: f.gradient_mad, True),
    "color_nmad": (lambda f: f.color_nmad, True),
    "embedding8": (lambda f: f.embedding_distance, True),
    "embedding4": (lambda f: f.embedding4_distance, True),
    "support_pairs": (lambda f: f.support.pairs_within, False),
    "support_qwindows": (lambda f: f.support.query_windows_within, False),
    "second_best": (lambda f: f.support.second_best, True),
}


def median(values):
    if not values:
        return float("nan")
    s = sorted(values)
    return s[len(s) // 2]


def auc(pos, neg, lower_is_better):
    """Rank AUC: P(pos scores better than neg), ties count 1/2."""
    if not pos or not neg:
        return float("nan")
    combined = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg],
                      reverse=not lower_is_better)
    # rank with ties, best score = rank 1
    ranks = {}
    i = 0
    while i < len(combined):
        j = i
        while j < len(combined) and combined[j][0] == combined[i][0]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[k] = avg_rank
        i = j
    rank_pos = sum(ranks[k] for k, (_, is_pos) in enumerate(combined)
                   if is_pos)
    n_pos, n_neg = len(pos), len(neg)
    # Mann-Whitney: AUC = 1 - (rank_pos - n_pos(n_pos+1)/2)/(n_pos*n_neg)
    return 1.0 - (rank_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def quantile_threshold(values, recall, lower_is_better):
    """Threshold keeping `recall` fraction of the given values."""
    s = sorted(values, reverse=not lower_is_better)
    idx = min(len(s) - 1, max(0, int(recall * len(s)) - 1))
    return s[idx]


def luma(channels):
    r, g, b = channels
    return [[0.299 * r[y][x] + 0.587 * g[y][x] + 0.114 * b[y][x]
             for x in range(len(r[0]))] for y in range(len(r))]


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

    t = time.perf_counter()
    pairs = []
    for m in result.matches:
        test_i, train_i = int(m.query_id), int(m.reference_id)
        q_gray, q_rgb = images_of("test", test_i)
        r_gray, r_rgb = images_of("train", train_i)
        feats = pair_features(
            q_gray, segments["test"][m.query_id], m.query_window,
            r_gray, segments["train"][m.reference_id], m.reference_window,
            query_channels=q_rgb, reference_channels=r_rgb)
        pairs.append({"test": test_i, "train": train_i,
                      "same": labels["test"][test_i]
                      == labels["train"][train_i],
                      "feats": feats})
    feat_time = time.perf_counter() - t
    print(f"features for {len(pairs)} candidate pairs: {feat_time:.2f}s "
          f"({feat_time / max(1, len(pairs)) * 1e3:.1f} ms/pair)")

    # ---- planted transforms of 300 real test photos (as v0.9)
    def crop_channels(chans, *box):
        return tuple(crop_frac(c, *box) for c in chans)

    def bright_noise(chans):
        return tuple(noise(brightness(c, 20), 6, 7 + i)
                     for i, c in enumerate(chans))

    transforms = {
        "center75": lambda ch: crop_channels(ch, .125, .125, .875, .875),
        "corner66": lambda ch: crop_channels(ch, 0, 0, .66, .66),
        "band70": lambda ch: crop_channels(ch, 0, 0, 1, .70),
        "center75+bright+noise": lambda ch: bright_noise(
            crop_channels(ch, .125, .125, .875, .875)),
        "bright+noise (no crop)": bright_noise,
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
            feats = pair_features(moved, qseg, qwin, gray, rseg, rwin,
                                  query_channels=moved_rgb,
                                  reference_channels=rgb)
            planted[name].append({"seg": dist, "feats": feats})
    crop_names = [n for n in transforms if "no crop" not in n]
    pooled = [rec for n in crop_names for rec in planted[n]
              if rec["seg"] <= 8]
    print(f"\nplanted: {len(sources)} sources x {len(transforms)} "
          f"transforms; pooled crop pairs with segment <= 8: "
          f"{len(pooled)}/{300 * len(crop_names)}")

    def summarise(name, kept):
        touched = len({p["test"] for p in kept})
        same = (sum(p["same"] for p in kept) / len(kept)) if kept \
            else float("nan")
        print(f"  {name:44s} {len(kept):5d} pairs, {touched:5d} test "
              f"({touched / n_test:.2%}), same-label {same:.3f}")
        return same

    print("\nbaselines (v0.9 operating point):")
    summarise("segment <= 8", pairs)
    summarise("segment <= 8 + nmad16 <= 15",
              [p for p in pairs if p["feats"].nmad16 <= 15.0])

    diff_pairs = [p for p in pairs if not p["same"]]
    same_pairs = [p for p in pairs if p["same"]]
    print(f"\nper-signal separation (subset same-label {len(same_pairs)} "
          f"vs diff-label {len(diff_pairs)}; planted pooled crop "
          f"{len(pooled)} vs diff-label):")
    print(f"  {'signal':20s} {'AUC same':>9s} {'AUC planted':>11s} "
          f"{'med same':>9s} {'med diff':>9s} {'med planted':>11s}")
    for name, (get, lower) in FEATURES.items():
        print(f"  {name:20s} "
              f"{auc([get(p['feats']) for p in same_pairs], [get(p['feats']) for p in diff_pairs], lower):9.3f} "
              f"{auc([get(r['feats']) for r in pooled], [get(p['feats']) for p in diff_pairs], lower):11.3f} "
              f"{median([get(p['feats']) for p in same_pairs]):9.3f} "
              f"{median([get(p['feats']) for p in diff_pairs]):9.3f} "
              f"{median([get(r['feats']) for r in pooled]):11.3f}")

    print("\noperating points at matched planted-crop recall ~0.75 "
          "(threshold from pooled planted, segment <= 8 precondition):")
    for name, (get, lower) in FEATURES.items():
        thr = quantile_threshold([get(r["feats"]) for r in pooled],
                                 0.75, lower)
        if lower:
            kept = [p for p in pairs if get(p["feats"]) <= thr]
            recall = sum(get(r["feats"]) <= thr for r in pooled) \
                / len(pooled)
        else:
            kept = [p for p in pairs if get(p["feats"]) >= thr]
            recall = sum(get(r["feats"]) >= thr for r in pooled) \
                / len(pooled)
        summarise(f"{name} {'<=' if lower else '>='} {thr:.3f} "
                  f"(planted recall {recall:.3f})", kept)

    print("\nAND-combinations with the v0.9 rule (nmad16 <= 15):")
    base = [p for p in pairs if p["feats"].nmad16 <= 15.0]
    base_planted = [r for r in pooled if r["feats"].nmad16 <= 15.0]
    print(f"  base planted recall {len(base_planted) / len(pooled):.3f}")
    for name in ("support_pairs", "support_qwindows", "color_nmad",
                 "embedding8", "gradient_mad", "nmad32", "second_best"):
        get, lower = FEATURES[name]
        for target in (0.95, 0.90):
            thr = quantile_threshold(
                [get(r["feats"]) for r in base_planted], target, lower)
            if lower:
                kept = [p for p in base if get(p["feats"]) <= thr]
                kept_planted = sum(get(r["feats"]) <= thr
                                   for r in base_planted)
            else:
                kept = [p for p in base if get(p["feats"]) >= thr]
                kept_planted = sum(get(r["feats"]) >= thr
                                   for r in base_planted)
            summarise(
                f"+ {name} {'<=' if lower else '>='} {thr:.3f} "
                f"(keeps {kept_planted / max(1, len(base_planted)):.3f} "
                f"of base planted)", kept)

    print("\nplanted recall per transform at v0.9 rule and best single "
          "signals (thresholds from pooled):")
    rules = {"nmad16<=15": lambda f: f.nmad16 <= 15.0}
    for name in ("color_nmad", "embedding8", "gradient_mad",
                 "support_pairs"):
        get, lower = FEATURES[name]
        thr = quantile_threshold([get(r["feats"]) for r in pooled],
                                 0.75, lower)
        rules[f"{name}{'<=' if lower else '>='}{thr:.3f}"] = (
            (lambda g, t: lambda f: g(f) <= t)(get, thr) if lower
            else (lambda g, t: lambda f: g(f) >= t)(get, thr))
    for tname, records in planted.items():
        seg_ok = [r for r in records if r["seg"] <= 8]
        line = "  ".join(
            f"{rname}: {sum(rule(r['feats']) for r in seg_ok) / len(records):.3f}"
            for rname, rule in rules.items())
        print(f"  {tname:24s} seg<=8 {len(seg_ok) / len(records):.3f} | "
              f"{line}")

    print(f"\ntotal {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
