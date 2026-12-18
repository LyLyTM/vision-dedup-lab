"""Neural embeddings (CLIP / DINO) vs classical hashes on CIFAR-10 (v0.31).

The roadmap item open since v0.1: every signal so far is weight-free
and therefore blind to semantic near-duplicates (same thing,
re-photographed).  This benchmark runs two quantized pretrained
vision encoders -- CLIP ViT-B/32 (image tower) and DINOv2-small,
ONNX, CPU -- over the same 1,000 test x 10,000 train subset as
v0.9-v0.21 and asks where they actually differ from the classical
signals:

  * planted transforms of 300 real test photos (the v0.10 crops plus
    the v0.12 colour edits opponent embedding fails): median cosine
    distance per transform, AUC vs diff-label dirty-queue pairs;
  * as a verifier on the segment<=8 dirty queue (701 pairs), next to
    opponent / luma DCT embedding: AUC on the same-label proxy and
    the operating point at matched planted recall;
  * cross-split nearest neighbours over the full subset: same-label
    rate of the nearest train image, threshold sweeps (pairs /
    test touched / same-label / implied duplicates) next to the
    pHash radius sweep;
  * the disagreement region: neural-close but pHash-far pairs (the
    semantic duplicates hashes cannot see -- how same-label are
    they?) and pHash-close but neural-far pairs;
  * cost: ms/image embedded vs hashed.

Same-label is the usual noisy proxy (a true duplicate shares a
label, most same-label pairs are not duplicates): read same-label
rates as precision lower bounds, implied-duplicate fractions as
order-of-magnitude.  Models are user-supplied ONNX files; embeddings
are checkpointed to --cache-dir so an interrupted run resumes.

  python3 benchmarks/bench_neural_cifar10.py /path/to/cifar-10-batches-bin \
      --clip clip-vit-b32-vision-quantized.onnx \
      --dino dinov2-small-quantized.onnx --cache-dir /tmp/neural-cache
"""
from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from synth import brightness, crop_frac, noise  # noqa: E402
from vision_dedup.datasets import (cifar10_record_to_gray,  # noqa: E402
                                   cifar10_record_to_rgb,
                                   iter_cifar10_binary)
from vision_dedup.hashes import hamming, phash, segment_hashes  # noqa: E402
from vision_dedup.neural import OnnxEmbedder  # noqa: E402
from vision_dedup.ranking import average_precision, fuse_scores  # noqa: E402
from vision_dedup.thresholds import implied_duplicate_fraction  # noqa: E402
from vision_dedup.twostage import segment_match_search  # noqa: E402
from vision_dedup.verify import pair_features  # noqa: E402

TEST_STRIDE = 10
TRAIN_STRIDE = 5


def median(values):
    if not values:
        return float("nan")
    s = sorted(values)
    return s[len(s) // 2]


def auc(pos, neg):
    """Rank AUC, lower distance = more duplicate-like."""
    if not pos or not neg:
        return float("nan")
    combined = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    ranks = {}
    i = 0
    while i < len(combined):
        j = i
        while j < len(combined) and combined[j][0] == combined[i][0]:
            j += 1
        avg = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[k] = avg
        i = j
    rank_pos = sum(ranks[k] for k, (_, is_pos) in enumerate(combined)
                   if is_pos)
    return 1.0 - (rank_pos - len(pos) * (len(pos) + 1) / 2.0) / (
        len(pos) * len(neg))


def quantile_threshold(values, recall):
    s = sorted(values)
    return s[min(len(s) - 1, max(0, int(recall * len(s)) - 1))]


def pixels_to_pil(pixels: bytes) -> Image.Image:
    arr = np.frombuffer(pixels, dtype=np.uint8).reshape(3, 32, 32)
    return Image.fromarray(arr.transpose(1, 2, 0).copy())


def channels_to_pil(chans) -> Image.Image:
    arr = np.stack([np.asarray(c, dtype=np.float32) for c in chans],
                   axis=2)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def embed_cached(embedder, images, cache_path, label):
    """Embed with a checkpoint file; resume after interruption."""
    total = len(images)
    done = 0
    arr = None
    if os.path.exists(cache_path):
        saved = np.load(cache_path)
        arr, done = saved["emb"], int(saved["done"])
        if arr.shape[0] != total:
            arr, done = None, 0
    if arr is not None and done == total:
        print(f"{label}: {total} embeddings from cache")
        return arr, None
    t = time.perf_counter()
    while done < total:
        chunk = images[done:done + 512]
        vecs = np.asarray(embedder.embed_images(chunk), dtype=np.float32)
        if arr is None:
            arr = np.zeros((total, vecs.shape[1]), dtype=np.float32)
        arr[done:done + len(chunk)] = vecs
        done += len(chunk)
        np.savez(cache_path, emb=arr, done=done)
        print(f"{label}: {done}/{total} embedded "
              f"({time.perf_counter() - t:.0f}s)", flush=True)
    ms = (time.perf_counter() - t) / total * 1000
    return arr, ms


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory")
    parser.add_argument("--clip", required=True)
    parser.add_argument("--dino", required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    os.makedirs(args.cache_dir, exist_ok=True)
    t0 = time.perf_counter()

    labels = {"train": [], "test": []}
    raw = {"train": [], "test": []}
    for split, index, label, gray, pixels in iter_cifar10_binary(
            args.directory):
        stride = TEST_STRIDE if split == "test" else TRAIN_STRIDE
        if index % stride:
            continue
        labels[split].append(label)
        raw[split].append(pixels)
    n_test, n_train = len(labels["test"]), len(labels["train"])
    print(f"subset {n_test} test x {n_train} train")

    images = [pixels_to_pil(p) for p in raw["test"] + raw["train"]]
    models = [("clip", args.clip, "clip-vit-b32"),
              ("dino", args.dino, "dinov2-small")]
    embeddings, embed_ms = {}, {}
    for name, path, preset in models:
        embedder = OnnxEmbedder(path, preset,
                                batch_size=args.batch_size)
        arr, ms = embed_cached(
            embedder, images,
            os.path.join(args.cache_dir, f"subset_{name}.npz"), name)
        embeddings[name] = arr
        embed_ms[name] = ms
        if ms:
            print(f"{name}: {arr.shape[1]} dims, {ms:.0f} ms/image")

    # ---- planted transforms of 300 real test photos (v0.10 + v0.12)
    def crop_channels(chans, *box):
        return tuple(crop_frac(c, *box) for c in chans)

    def bright_noise(chans):
        return tuple(noise(brightness(c, 20), 6, 7 + i)
                     for i, c in enumerate(chans))

    def white_balance(chans, gains=(1.25, 1.0, 0.75)):
        return tuple([[min(255.0, v * g) for v in row] for row in c]
                     for c, g in zip(chans, gains))

    def saturation(chans, factor):
        r, g, b = chans
        out = [[], [], []]
        for y in range(len(r)):
            rows = [[], [], []]
            for x in range(len(r[0])):
                grey = 0.299 * r[y][x] + 0.587 * g[y][x] + 0.114 * b[y][x]
                for i, c in enumerate(chans):
                    rows[i].append(grey + factor * (c[y][x] - grey))
            for i in range(3):
                out[i].append(rows[i])
        return tuple(out)

    def grayscale_copy(chans):
        r, g, b = chans
        grey = [[0.299 * r[y][x] + 0.587 * g[y][x] + 0.114 * b[y][x]
                 for x in range(len(r[0]))] for y in range(len(r))]
        return (grey, grey, grey)

    transforms = {
        "center75": lambda ch: crop_channels(ch, .125, .125, .875, .875),
        "corner66": lambda ch: crop_channels(ch, 0, 0, .66, .66),
        "band70": lambda ch: crop_channels(ch, 0, 0, 1, .70),
        "center75+bright+noise": lambda ch: bright_noise(
            crop_channels(ch, .125, .125, .875, .875)),
        "bright+noise": bright_noise,
        "white_balance": white_balance,
        "saturation0.5": lambda ch: saturation(ch, 0.5),
        "grayscale": grayscale_copy,
    }
    sources = []
    for split, index, label, gray, pixels in iter_cifar10_binary(
            args.directory):
        if split == "test" and index % 33 == 0 and len(sources) < 300:
            sources.append(cifar10_record_to_rgb(bytes([label]) + pixels))
    planted_images = []
    for rgb in sources:
        planted_images.append(channels_to_pil(rgb))
        for fn in transforms.values():
            planted_images.append(channels_to_pil(fn(rgb)))
    stride = 1 + len(transforms)
    planted_dist = {name: {t: [] for t in transforms} for name, _, _ in models}
    for name, path, preset in models:
        embedder = OnnxEmbedder(path, preset,
                                batch_size=args.batch_size)
        arr, _ = embed_cached(
            embedder, planted_images,
            os.path.join(args.cache_dir, f"planted_{name}.npz"),
            f"planted {name}")
        for i in range(len(sources)):
            base = arr[i * stride]
            for j, tname in enumerate(transforms):
                vec = arr[i * stride + 1 + j]
                planted_dist[name][tname].append(
                    float(1.0 - base @ vec))

    # ---- classical signals on the subset: pHash + segment dirty queue
    t = time.perf_counter()
    phashes = {"test": [], "train": []}
    segments = {"test": {}, "train": {}}
    grays = {"test": [], "train": []}
    for split in ("test", "train"):
        for pos, pixels in enumerate(raw[split]):
            record = bytes([labels[split][pos]]) + pixels
            gray = cifar10_record_to_gray(record)
            grays[split].append(gray)
            phashes[split].append(phash(gray))
            segments[split][str(pos)] = segment_hashes(gray)
    hash_s = time.perf_counter() - t
    print(f"pHash+segment hashing {n_test + n_train} images: "
          f"{hash_s:.0f}s ({hash_s / (n_test + n_train) * 1000:.1f} "
          f"ms/image)")
    result = segment_match_search(segments["test"], segments["train"],
                                  segment_threshold=8)
    pairs = []
    for m in result.matches:
        test_i, train_i = int(m.query_id), int(m.reference_id)
        q_record = bytes([labels["test"][test_i]]) + raw["test"][test_i]
        r_record = bytes([labels["train"][train_i]]) + raw["train"][train_i]
        feats = pair_features(
            grays["test"][test_i], segments["test"][m.query_id],
            m.query_window, grays["train"][train_i],
            segments["train"][m.reference_id], m.reference_window,
            query_channels=cifar10_record_to_rgb(q_record),
            reference_channels=cifar10_record_to_rgb(r_record))
        pair = {"test": test_i, "train": train_i,
                "same": labels["test"][test_i] == labels["train"][train_i],
                "opponent": feats.opponent_embedding_distance,
                "luma": feats.embedding_distance,
                "phash": hamming(phashes["test"][test_i],
                                 phashes["train"][train_i])}
        for name, _, _ in models:
            pair[name] = float(1.0 - embeddings[name][test_i]
                               @ embeddings[name][n_test + train_i])
        pairs.append(pair)
    same_pairs = [p for p in pairs if p["same"]]
    diff_pairs = [p for p in pairs if not p["same"]]
    print(f"\ndirty queue segment<=8: {len(pairs)} pairs, "
          f"{len(same_pairs)} same-label")

    print("\nplanted transforms: median cosine distance "
          f"({len(sources)} sources)")
    print(f"  {'transform':24s} {'clip':>7s} {'dino':>7s}")
    for tname in transforms:
        print(f"  {tname:24s} "
              f"{median(planted_dist['clip'][tname]):7.3f} "
              f"{median(planted_dist['dino'][tname]):7.3f}")

    pooled = {name: [d for tname in transforms
                     for d in planted_dist[name][tname]]
              for name, _, _ in models}
    print("\ndirty-queue verification (lower = more duplicate-like):")
    print(f"  {'signal':10s} {'AUC same':>9s} {'AUC planted':>11s} "
          f"{'thr@R75':>8s} {'kept':>6s} {'same-label':>10s}")
    for signal in ("opponent", "luma", "clip", "dino"):
        if signal in pooled:
            planted_vals = pooled[signal]
        else:
            planted_vals = None
        auc_same = auc([p[signal] for p in same_pairs],
                       [p[signal] for p in diff_pairs])
        if planted_vals is None:
            print(f"  {signal:10s} {auc_same:9.3f} {'(v0.10)':>11s}")
            continue
        auc_planted = auc(planted_vals,
                          [p[signal] for p in diff_pairs])
        thr = quantile_threshold(planted_vals, 0.75)
        kept = [p for p in pairs if p[signal] <= thr]
        same_rate = (sum(p["same"] for p in kept) / len(kept)
                     if kept else float("nan"))
        print(f"  {signal:10s} {auc_same:9.3f} {auc_planted:11.3f} "
              f"{thr:8.3f} {len(kept):6d} {same_rate:10.3f}")

    # ---- queue ordering quality (v0.20/v0.21 comparison: luma AP
    # 0.681, best RRF 0.716 on this same queue)
    def ap_of(scores):
        order = sorted(range(len(pairs)), key=lambda i: scores[i])
        labels_sorted = [1 if pairs[i]["same"] else 0 for i in order]
        p40 = sum(labels_sorted[:40]) / 40
        return average_precision(labels_sorted), p40

    print("\ndirty-queue ordering (same-label proxy):")
    for signal in ("opponent", "luma", "clip", "dino"):
        ap, p40 = ap_of([p[signal] for p in pairs])
        print(f"  {signal:24s} AP {ap:.3f}  P@40 {p40:.3f}")
    for label, keys in (("rrf opponent+luma", ("opponent", "luma")),
                        ("rrf +clip", ("opponent", "luma", "clip")),
                        ("rrf +dino", ("opponent", "luma", "dino")),
                        ("rrf all four",
                         ("opponent", "luma", "clip", "dino"))):
        fused = fuse_scores(pairs, score_keys=list(keys), method="rrf")
        ap, p40 = ap_of(fused)
        print(f"  {label:24s} AP {ap:.3f}  P@40 {p40:.3f}")

    # ---- cross-split nearest neighbours + threshold sweeps
    test_labels = np.asarray(labels["test"])
    train_labels = np.asarray(labels["train"])
    floor = float(sum((test_labels == c).mean()
                      * (train_labels == c).mean() for c in range(10)))
    print(f"\nsame-label floor (random pair): {floor:.3f}")
    phash_dist = np.empty((n_test, n_train), dtype=np.int16)
    for i in range(n_test):
        hi = phashes["test"][i]
        phash_dist[i] = [hamming(hi, hj) for hj in phashes["train"]]
    nn_phash = phash_dist.argmin(axis=1)
    print(f"nearest-neighbour same-label: phash "
          f"{(train_labels[nn_phash] == test_labels).mean():.3f} "
          f"(median NN distance "
          f"{float(np.median(phash_dist.min(axis=1))):.0f} bits)")
    for name, _, _ in models:
        test_emb = embeddings[name][:n_test]
        train_emb = embeddings[name][n_test:]
        dist = 1.0 - test_emb @ train_emb.T
        nn = dist.argmin(axis=1)
        nn_dist = dist[np.arange(n_test), nn]
        nn_same = train_labels[nn] == test_labels
        print(f"nearest-neighbour same-label: {name} "
              f"{nn_same.mean():.3f} (median NN cosine distance "
              f"{float(np.median(nn_dist)):.3f}; same-label NN "
              f"{float(np.median(nn_dist[nn_same])):.3f} vs diff-label "
              f"{float(np.median(nn_dist[~nn_same])):.3f})")
        print(f"  {name} threshold sweep:")
        print(f"    {'thr':>6s} {'pairs':>7s} {'touched':>8s} "
              f"{'same-label':>10s} {'implied':>8s}")
        for thr in (0.02, 0.05, 0.08, 0.10, 0.15, 0.20, 0.25, 0.30,
                    0.40, 0.50):
            mask = dist <= thr
            count = int(mask.sum())
            if not count:
                print(f"    {thr:6.2f} {0:7d}")
                continue
            touched = int(mask.any(axis=1).sum())
            same_count = int((test_labels[:, None]
                              == train_labels[None, :])[mask].sum())
            same = same_count / count
            implied = implied_duplicate_fraction(same_count, count, floor)
            print(f"    {thr:6.2f} {count:7d} {touched / n_test:8.2%} "
                  f"{same:10.3f} {implied.implied:8.3f} "
                  f"[{implied.ci_low:.3f}, {implied.ci_high:.3f}]")
        # disagreement with pHash at the planted-recall-0.95 threshold
        thr95 = quantile_threshold(pooled[name], 0.95)
        neural_close = dist <= thr95
        hash_close = phash_dist <= 8
        same_mask = test_labels[:, None] == train_labels[None, :]
        for label, mask in (
                (f"{name}<= {thr95:.3f} (planted R95) & phash>12",
                 neural_close & (phash_dist > 12)),
                (f"phash<=8 & {name}>{thr95:.3f}",
                 hash_close & ~neural_close),
                (f"both close ({name}<={thr95:.3f} & phash<=8)",
                 neural_close & hash_close)):
            count = int(mask.sum())
            same = float(same_mask[mask].mean()) if count else float("nan")
            print(f"  disagreement: {label}: {count} pairs, "
                  f"same-label {same:.3f}")
    print("  phash radius sweep:")
    print(f"    {'r':>3s} {'pairs':>7s} {'touched':>8s} "
          f"{'same-label':>10s} {'implied':>8s}")
    for radius in (4, 6, 8, 10, 12):
        mask = phash_dist <= radius
        count = int(mask.sum())
        touched = int(mask.any(axis=1).sum())
        same_count = int((test_labels[:, None]
                          == train_labels[None, :])[mask].sum())
        same = same_count / count
        implied = implied_duplicate_fraction(same_count, count, floor)
        print(f"    {radius:3d} {count:7d} {touched / n_test:8.2%} "
              f"{same:10.3f} {implied.implied:8.3f} "
              f"[{implied.ci_low:.3f}, {implied.ci_high:.3f}]")

    print(f"\ncost: embed clip {embed_ms['clip']} ms/image, "
          f"dino {embed_ms['dino']} ms/image (None = cached); "
          f"pHash+segment {hash_s / (n_test + n_train) * 1000:.1f} "
          f"ms/image")
    print(f"total {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
