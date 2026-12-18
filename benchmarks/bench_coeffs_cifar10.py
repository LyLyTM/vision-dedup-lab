"""Calibrate small DCT blocks on real CIFAR-10 (v0.14).

v0.13 showed coeffs 3-4 saturate on synthetic 96x96 images but left
the default at 8: synthetic hard negatives separate far more easily
than CIFAR-10 32x32 collisions, and the resize to 32x32 -- not the
coefficient count -- dominated verification cost. This benchmark
closes both questions on the *same* exact 1,000 x 10,000 subset and
planted crops as v0.9-v0.12:

  * coeffs 2/3/4/6/8 at resize size 32, for luma / RGB / opponent;
  * coeffs 3/4/8 at resize size 16 (v0.14 ``size=`` parameter):
    cheaper resize, but coeffs of a 16x16 DCT reach twice the
    relative frequency, so quality and thresholds both move.

For every variant: AUC separating planted crops from diff-label
candidate pairs, the operating point at matched planted-crop recall
0.75 (subset pairs kept / same-label), the AND-combination with the
v0.9 rule (segment <= 8 + nMAD16 <= 15, keeping 95% of its planted
crops), white-balance recall at the pooled-crop threshold (colour
edits are still duplicates), and measured embedding cost per item
(embeddings are cached per image-window, so cost is timed on cache
misses). Same-label is a noisy precision lower bound, as before.

The dataset is not bundled. Download cifar-10-binary.tar.gz from
https://www.cs.toronto.edu/~kriz/cifar.html, extract, and run:

  python3 benchmarks/bench_coeffs_cifar10.py /path/to/cifar-10-batches-bin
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
from vision_dedup.twostage import region_mad, segment_match_search  # noqa: E402
from vision_dedup.verify import (_opponent_embedding, color_embedding,  # noqa: E402
                                 embedding_distance, region_embedding)

TEST_STRIDE = 10    # 1,000 test images (same subset as v0.9-v0.12)
TRAIN_STRIDE = 5    # 10,000 train images

# (signal, coeffs, resize size)
VARIANTS = [(signal, coeffs, size)
            for signal in ("luma", "rgb", "opponent")
            for coeffs, size in ((2, 32), (3, 32), (4, 32), (6, 32),
                                 (8, 32), (3, 16), (4, 16), (8, 16))]


def variant_name(variant):
    signal, coeffs, size = variant
    return f"{signal} c{coeffs}/s{size}"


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

    # An item is (key, gray, rgb, window); embeddings cached per
    # (variant, key) and timed on misses.
    emb_cache = {}
    emb_time = {v: 0.0 for v in VARIANTS}
    emb_count = {v: 0 for v in VARIANTS}

    def embedding(variant, item):
        key = (variant, item[0])
        if key not in emb_cache:
            signal, coeffs, size = variant
            _, gray, rgb, window = item
            t = time.perf_counter()
            if signal == "luma":
                emb = region_embedding(gray, window, coeffs, size)
            elif signal == "rgb":
                emb = color_embedding(rgb, window, coeffs, size=size)
            else:
                emb = _opponent_embedding(rgb, window, coeffs, size)
            emb_time[variant] += time.perf_counter() - t
            emb_count[variant] += 1
            emb_cache[key] = emb
        return emb_cache[key]

    def distances(item_a, item_b):
        return {v: embedding_distance(embedding(v, item_a),
                                      embedding(v, item_b))
                for v in VARIANTS}

    pairs = []
    for m in result.matches:
        test_i, train_i = int(m.query_id), int(m.reference_id)
        q_gray, q_rgb = images_of("test", test_i)
        r_gray, r_rgb = images_of("train", train_i)
        q_item = (("test", test_i, m.query_window),
                  q_gray, q_rgb, m.query_window)
        r_item = (("train", train_i, m.reference_window),
                  r_gray, r_rgb, m.reference_window)
        pairs.append({
            "test": test_i,
            "same": labels["test"][test_i] == labels["train"][train_i],
            "nmad16": region_mad(q_gray, m.query_window,
                                 r_gray, m.reference_window,
                                 size=16, normalize=True),
            "dist": distances(q_item, r_item),
        })
    print(f"candidate pairs with all {len(VARIANTS)} variants: "
          f"{len(pairs)}")

    # ---- planted transforms of 300 real test photos (v0.10/v0.12 set)
    def crop_channels(chans, *box):
        return tuple(crop_frac(c, *box) for c in chans)

    def bright_noise(chans):
        return tuple(noise(brightness(c, 20), 6, 7 + i)
                     for i, c in enumerate(chans))

    def white_balance(chans, gains=(1.25, 1.0, 0.75)):
        return tuple([[clip(v * gain) for v in row] for row in chan]
                     for chan, gain in zip(chans, gains))

    transforms = {
        "center75": lambda ch: crop_channels(ch, .125, .125, .875, .875),
        "corner66": lambda ch: crop_channels(ch, 0, 0, .66, .66),
        "band70": lambda ch: crop_channels(ch, 0, 0, 1, .70),
        "center75+bright+noise": lambda ch: bright_noise(
            crop_channels(ch, .125, .125, .875, .875)),
        "white_balance": white_balance,
        "center75+white_balance": lambda ch: white_balance(
            crop_channels(ch, .125, .125, .875, .875)),
    }
    sources = []
    for split, index, label, gray, pixels in iter_cifar10_binary(directory):
        if split == "test" and index % 33 == 0 and len(sources) < 300:
            record = bytes([label]) + pixels
            sources.append((gray, cifar10_record_to_rgb(record)))
    planted = {name: [] for name in transforms}
    for src_i, (gray, rgb) in enumerate(sources):
        rseg = segment_hashes(gray)
        for name, fn in transforms.items():
            moved_rgb = fn(rgb)
            moved = luma(moved_rgb)
            qseg = segment_hashes(moved)
            dist, qwin, rwin = min(
                (hamming(q, r), qi, ri)
                for qi, q in enumerate(qseg)
                for ri, r in enumerate(rseg))
            q_item = (("planted", name, src_i, qwin),
                      moved, moved_rgb, qwin)
            r_item = (("source", src_i, rwin), gray, rgb, rwin)
            planted[name].append({
                "seg": dist,
                "nmad16": region_mad(moved, qwin, gray, rwin,
                                     size=16, normalize=True),
                "dist": distances(q_item, r_item),
            })
    crop_names = [n for n in transforms
                  if n in ("center75", "corner66", "band70",
                           "center75+bright+noise")]
    pooled = [rec for n in crop_names for rec in planted[n]
              if rec["seg"] <= 8]
    print(f"planted: {len(sources)} sources x {len(transforms)} "
          f"transforms; pooled crop pairs with segment <= 8: "
          f"{len(pooled)}/{300 * len(crop_names)}")

    diff_pairs = [p for p in pairs if not p["same"]]
    same_pairs = [p for p in pairs if p["same"]]
    base = [p for p in pairs if p["nmad16"] <= 15.0]
    base_planted = [r for r in pooled if r["nmad16"] <= 15.0]
    print(f"subset same-label {len(same_pairs)} vs diff-label "
          f"{len(diff_pairs)}; v0.9 base (nmad16<=15) {len(base)} pairs, "
          f"planted recall {len(base_planted) / len(pooled):.3f}")
    wb = [r for r in planted["white_balance"] if r["seg"] <= 8]

    print(f"\n{'variant':16s} {'AUC plant':>9s} {'AUC same':>8s} "
          f"{'thr@.75':>8s} {'kept':>5s} {'same-lab':>8s} "
          f"{'AND thr':>8s} {'AND kept':>8s} {'AND same':>8s} "
          f"{'WB rec':>7s} {'ms/item':>8s} {'med plant':>9s}")
    for v in VARIANTS:
        get = lambda r, v=v: r["dist"][v]  # noqa: E731
        thr = quantile_threshold([get(r) for r in pooled], 0.75, True)
        kept = [p for p in pairs if get(p) <= thr]
        same_lab = (sum(p["same"] for p in kept) / len(kept)
                    if kept else float("nan"))
        and_thr = quantile_threshold([get(r) for r in base_planted],
                                     0.95, True)
        and_kept = [p for p in base if get(p) <= and_thr]
        and_same = (sum(p["same"] for p in and_kept) / len(and_kept)
                    if and_kept else float("nan"))
        wb_rec = sum(get(r) <= thr for r in wb) / len(planted[
            "white_balance"])
        ms_item = emb_time[v] / max(1, emb_count[v]) * 1e3
        print(f"{variant_name(v):16s} "
              f"{auc([get(r) for r in pooled], [get(p) for p in diff_pairs], True):9.3f} "
              f"{auc([get(p) for p in same_pairs], [get(p) for p in diff_pairs], True):8.3f} "
              f"{thr:8.3f} {len(kept):5d} {same_lab:8.3f} "
              f"{and_thr:8.3f} {len(and_kept):8d} {and_same:8.3f} "
              f"{wb_rec:7.3f} {ms_item:8.2f} "
              f"{median([get(r) for r in pooled]):9.3f}")

    print("\nplanted recall per transform at each variant's pooled-crop "
          "threshold (segment <= 8 precondition included), "
          "selected variants:")
    selected = [v for v in VARIANTS if v[0] in ("rgb", "opponent")
                and v[1:] in ((3, 32), (4, 32), (8, 32), (4, 16))]
    header = "  ".join(f"{variant_name(v):>14s}" for v in selected)
    print(f"  {'transform':24s} {'seg<=8':>7s}  {header}")
    thresholds = {v: quantile_threshold(
        [r["dist"][v] for r in pooled], 0.75, True) for v in selected}
    for tname, records in planted.items():
        seg_ok = [r for r in records if r["seg"] <= 8]
        cells = []
        for v in selected:
            cells.append(
                f"{sum(r['dist'][v] <= thresholds[v] for r in seg_ok) / len(records):14.3f}")
        print(f"  {tname:24s} {len(seg_ok) / len(records):7.3f}  "
              + "  ".join(cells))

    print(f"\ntotal {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
