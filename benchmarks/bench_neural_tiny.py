"""Neural embeddings (CLIP / DINO) on Tiny ImageNet-200 (v0.33).

v0.31 measured CLIP ViT-B/32 + DINOv2-small on CIFAR-10 (32x32,
10 classes): DINO verified the segment<=8 dirty queue at AUC 0.929
/ AP 0.935, beating every classical signal and their fusion, but
neural-close pairs were mostly same-class-different-photo, so the
implied-duplicate proxy broke there.  Tiny ImageNet-200 changes
both terms of that result:

* 200 balanced classes drop the random-pair same-label floor from
  0.10 to 0.005, so a same-label rate is a far tighter duplicate
  proxy -- and the classical queues are nearly empty of it
  (standard segment<=8: 271 pairs, 7 same-label, v0.24; extended
  76-window: 1,429 pairs, same-label 0.027, v0.29; opponent AUC
  0.727 / 0.620).  Does a neural verifier find signal where the
  classical queue is almost all collisions?
* The proxy is known to undercount here: all 27 exact file
  duplicates in the full release carry *different* labels
  (lemon/orange, banana/orange, coral reef/brain coral, ...), so
  same-label rates are lower bounds and ``implied`` can read ~0
  on a queue containing real duplicates.  ``--exact-scan``
  recounts them.
* Images are 64x64 JPEGs, not 32x32 raw: do the CIFAR-calibrated
  neural cut-offs (planted-recall-0.75: CLIP <= 0.127,
  DINO <= 0.252, v0.31) transfer, the way the opponent cut-off
  did in v0.25?

Same subset shape as v0.24/v0.29 (every 10th val x every 10th
train = 1,000 x 10,000), extended-ladder segment hashes so both
the standard and extended dirty queues come from one pass, the
v0.31 planted transforms on 300 real val photos, cross-split
nearest neighbours + threshold sweeps (``distance_label_sweep``)
next to the pHash radius sweep, and the neural/hash disagreement
region.  Models are user-supplied ONNX files; embeddings are
checkpointed to --cache-dir so an interrupted run resumes.

  python3 benchmarks/bench_neural_tiny.py /path/to/tiny-imagenet-200 \
      --clip clip-vit-b32-vision-quantized.onnx \
      --dino dinov2-small-quantized.onnx --cache-dir /tmp/neural-tiny
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from vision_dedup.datasets import iter_tiny_imagenet  # noqa: E402
from vision_dedup.hashes import (EXTENDED_SEGMENT_WINDOWS,  # noqa: E402
                                 SEGMENT_WINDOWS, hamming,
                                 load_grayscale, load_rgb, phash,
                                 segment_distance, segment_hashes)
from vision_dedup.index import MultiIndex  # noqa: E402
from vision_dedup.neural import OnnxEmbedder, distance_label_sweep  # noqa: E402
from vision_dedup.ranking import average_precision, budget_for_recall  # noqa: E402
from vision_dedup.thresholds import (auc_lower_is_positive,  # noqa: E402
                                     implied_duplicate_fraction)
from vision_dedup.twostage import region_mad  # noqa: E402
from vision_dedup.verify import region_opponent_embedding_distance  # noqa: E402

VAL_STRIDE = 10
TRAIN_STRIDE = 10
N_STD = len(SEGMENT_WINDOWS)
BASE = 0.005  # 200 balanced classes
# v0.31 CIFAR-10 planted-recall-0.75 cut-offs, pooled transforms.
CIFAR_R75 = {"clip": 0.127, "dino": 0.252}


def median(values):
    if not values:
        return float("nan")
    s = sorted(values)
    return s[len(s) // 2]


def quantile_threshold(values, recall):
    s = sorted(values)
    return s[min(len(s) - 1, max(0, int(recall * len(s)) - 1))]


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


def load_pil(path):
    with Image.open(path) as im:
        return im.convert("RGB").copy()


def planted_variants(img: Image.Image, seed: int):
    """The v0.31 transform set, on a PIL image via numpy."""
    arr = np.asarray(img).astype(np.float32)
    h, w = arr.shape[:2]
    rng = np.random.default_rng(seed)

    def crop(fx0, fy0, fx1, fy1):
        return Image.fromarray(arr[int(fy0 * h):int(fy1 * h),
                                   int(fx0 * w):int(fx1 * w)]
                               .astype(np.uint8))

    def to_img(a):
        return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))

    center = arr[int(.125 * h):int(.875 * h), int(.125 * w):int(.875 * w)]
    grey = (0.299 * arr[..., 0] + 0.587 * arr[..., 1]
            + 0.114 * arr[..., 2])[..., None]
    return {
        "center75": crop(.125, .125, .875, .875),
        "corner66": crop(0, 0, .66, .66),
        "band70": crop(0, 0, 1, .70),
        "center75+bright+noise": to_img(
            center + 20 + rng.normal(0, 6, center.shape)),
        "bright+noise": to_img(arr + 20 + rng.normal(0, 6, arr.shape)),
        "white_balance": to_img(arr * np.array([1.25, 1.0, 0.75])),
        "saturation0.5": to_img(grey + 0.5 * (arr - grey)),
        "grayscale": to_img(np.repeat(grey, 3, axis=2)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory")
    parser.add_argument("--clip", required=True)
    parser.add_argument("--dino", required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--time-budget", type=float, default=0,
                        help="seconds per invocation for the "
                             "hashing+search stages; state is "
                             "checkpointed in --cache-dir and the "
                             "next invocation resumes (0 = no limit)")
    parser.add_argument("--exact-scan", action="store_true",
                        help="recount exact file duplicates (full "
                             "110k release, ~1 min)")
    args = parser.parse_args()
    os.makedirs(args.cache_dir, exist_ok=True)
    t0 = time.perf_counter()

    if args.exact_scan:
        groups = collections.defaultdict(list)
        for split, index, label, wnid, path in iter_tiny_imagenet(
                args.directory):
            with open(path, "rb") as fh:
                digest = hashlib.sha1(fh.read()).hexdigest()
            groups[digest].append((split, label))
        dups = [g for g in groups.values() if len(g) > 1]
        cross = sum(1 for g in dups
                    if len({s for s, _ in g}) > 1)
        same = sum(1 for g in dups if len({l for _, l in g}) == 1)
        print(f"exact file duplicates: {len(dups)} groups, "
              f"{cross} cross-split, {same} same-label "
              f"(proxy undercounts by construction)")

    labels = {"train": [], "val": []}
    paths = {"train": [], "val": []}
    for split, index, label, _wnid, path in iter_tiny_imagenet(
            args.directory):
        stride = VAL_STRIDE if split == "val" else TRAIN_STRIDE
        if index % stride:
            continue
        labels[split].append(label)
        paths[split].append(path)
    n_val, n_train = len(labels["val"]), len(labels["train"])
    print(f"subset {n_val} val x {n_train} train")

    images = [load_pil(p) for p in paths["val"] + paths["train"]]
    models = [("clip", args.clip, "clip-vit-b32"),
              ("dino", args.dino, "dinov2-small")]
    embeddings, embed_ms = {}, {}
    for name, path, preset in models:
        embedder = OnnxEmbedder(path, preset,
                                batch_size=args.batch_size)
        arr, ms = embed_cached(
            embedder, images,
            os.path.join(args.cache_dir, f"tiny_subset_{name}.npz"),
            name)
        embeddings[name] = arr
        embed_ms[name] = ms
        if ms:
            print(f"{name}: {arr.shape[1]} dims, {ms:.0f} ms/image")
    del images  # 11k PIL images; embeddings are checkpointed

    # ---- planted transforms of 300 real val photos (v0.31 set)
    sources = []
    for split, index, label, _wnid, path in iter_tiny_imagenet(
            args.directory):
        if split == "val" and index % 33 == 0 and len(sources) < 300:
            sources.append(load_pil(path))
    planted_images = []
    transform_names = None
    for i, img in enumerate(sources):
        variants = planted_variants(img, seed=1000 + i)
        transform_names = list(variants)
        planted_images.append(img)
        planted_images.extend(variants.values())
    stride = 1 + len(transform_names)
    planted_dist = {name: {t: [] for t in transform_names}
                    for name, _, _ in models}
    for name, path, preset in models:
        embedder = OnnxEmbedder(path, preset,
                                batch_size=args.batch_size)
        arr, _ = embed_cached(
            embedder, planted_images,
            os.path.join(args.cache_dir, f"tiny_planted_{name}.npz"),
            f"planted {name}")
        for i in range(len(sources)):
            base = arr[i * stride]
            for j, tname in enumerate(transform_names):
                planted_dist[name][tname].append(
                    float(1.0 - base @ arr[i * stride + 1 + j]))
    n_sources = len(sources)
    del planted_images, sources
    pooled = {name: [d for t in transform_names
                     for d in planted_dist[name][t]]
              for name, _, _ in models}
    print(f"\nplanted transforms: median cosine distance "
          f"({n_sources} sources)")
    print(f"  {'transform':24s} {'clip':>7s} {'dino':>7s}")
    for tname in transform_names:
        print(f"  {tname:24s} "
              f"{median(planted_dist['clip'][tname]):7.3f} "
              f"{median(planted_dist['dino'][tname]):7.3f}")
    for name, _, _ in models:
        print(f"  {name} planted R75 thr "
              f"{quantile_threshold(pooled[name], 0.75):.3f} "
              f"(CIFAR-10 v0.31: {CIFAR_R75[name]:.3f}), R95 thr "
              f"{quantile_threshold(pooled[name], 0.95):.3f}")

    # ---- classical signals: extended segment hashes + pHash.
    # Hashing + exact search is ~30 min on this CPU, so the pair
    # table (with pHashes for the NN sweep) is checkpointed next
    # to the embeddings; a rerun after a reporting bug resumes
    # from the cache instead of rehashing.
    pairs_cache = os.path.join(args.cache_dir,
                               "neural_tiny_pairs.json")
    deadline = t0 + args.time_budget if args.time_budget else None

    def out_of_budget(stage):
        if deadline is not None and time.perf_counter() > deadline:
            print(f"\ntime budget reached during {stage}; state "
                  f"checkpointed in {args.cache_dir} -- rerun the "
                  f"same command to resume")
            return True
        return False

    if os.path.exists(pairs_cache):
        with open(pairs_cache) as fh:
            saved = json.load(fh)
        pairs, phashes = saved["pairs"], saved["phashes"]
        hash_s = saved["hash_s"]
        print(f"\n{len(pairs)} extended-queue pairs from cache "
              f"(hashing was {hash_s:.0f}s, search "
              f"{saved['search_evals']} evals / "
              f"{saved['search_s']:.0f}s)")
    else:
        # Hashing (~850s) and exact search (~1,000s) each exceed a
        # single short invocation, so both checkpoint in blocks:
        # hashes to an .npz, search matches to JSON.  Chunked
        # search queries the same train-window MultiIndex as
        # segment_match_search, so matches are identical.
        n_win = len(EXTENDED_SEGMENT_WINDOWS)
        hash_cache = os.path.join(args.cache_dir,
                                  "neural_tiny_hashes.npz")
        seg = {"val": np.zeros((n_val, n_win), dtype=np.uint64),
               "train": np.zeros((n_train, n_win), dtype=np.uint64)}
        ph_arr = {"val": np.zeros(n_val, dtype=np.uint64),
                  "train": np.zeros(n_train, dtype=np.uint64)}
        done = {"val": 0, "train": 0}
        hash_s = 0.0
        if os.path.exists(hash_cache):
            saved = np.load(hash_cache)
            if saved["val_seg"].shape == seg["val"].shape:
                seg = {"val": saved["val_seg"],
                       "train": saved["train_seg"]}
                ph_arr = {"val": saved["val_phash"],
                          "train": saved["train_phash"]}
                done = {"val": int(saved["done_val"]),
                        "train": int(saved["done_train"])}
                hash_s = float(saved["hash_s"])
        for split in ("val", "train"):
            while done[split] < len(paths[split]):
                t = time.perf_counter()
                block = paths[split][done[split]:done[split] + 250]
                for j, path in enumerate(block):
                    gray = load_grayscale(path)
                    ph_arr[split][done[split] + j] = phash(gray)
                    seg[split][done[split] + j] = segment_hashes(
                        gray, windows=EXTENDED_SEGMENT_WINDOWS)
                done[split] += len(block)
                hash_s += time.perf_counter() - t
                np.savez(hash_cache, val_seg=seg["val"],
                         train_seg=seg["train"],
                         val_phash=ph_arr["val"],
                         train_phash=ph_arr["train"],
                         done_val=done["val"],
                         done_train=done["train"], hash_s=hash_s)
                print(f"hashed {split} {done[split]}/"
                      f"{len(paths[split])} "
                      f"(hashing {hash_s:.0f}s so far)", flush=True)
                if out_of_budget("hashing"):
                    return
        phashes = {split: [int(v) for v in ph_arr[split]]
                   for split in ("val", "train")}
        print(f"\nextended segment+pHash hashing {n_val + n_train} "
              f"images: {hash_s:.0f}s "
              f"({hash_s / (n_val + n_train) * 1000:.1f} ms/image)")

        match_cache = os.path.join(args.cache_dir,
                                   "neural_tiny_matches.json")
        next_val, matches, evals, search_s = 0, [], 0, 0.0
        if os.path.exists(match_cache):
            with open(match_cache) as fh:
                saved = json.load(fh)
            next_val = saved["next_val"]
            matches = saved["matches"]
            evals, search_s = saved["evals"], saved["search_s"]
            print(f"resuming search at val {next_val}/{n_val}, "
                  f"{len(matches)} matches so far")
        if next_val < n_val:
            t = time.perf_counter()
            index = MultiIndex()
            for ref in range(n_train):
                for win in range(n_win):
                    index.add(int(seg["train"][ref][win]),
                              f"{ref}\x00{win}")
            print(f"indexed {n_train * n_win} train windows in "
                  f"{time.perf_counter() - t:.0f}s", flush=True)
            while next_val < n_val:
                t = time.perf_counter()
                evals_before = index.distance_evals
                for val_i in range(next_val,
                                   min(n_val, next_val + 50)):
                    best = {}
                    for qwin in range(n_win):
                        for item_id, dist in index.search(
                                int(seg["val"][val_i][qwin]), 8):
                            ref_s, _, rwin_s = item_id.rpartition(
                                "\x00")
                            cand = (dist, qwin, int(rwin_s))
                            ref = int(ref_s)
                            if ref not in best or cand < best[ref]:
                                best[ref] = cand
                    for ref, (dist, qwin, rwin) in best.items():
                        matches.append([val_i, ref, dist, qwin, rwin])
                next_val = min(n_val, next_val + 50)
                evals += index.distance_evals - evals_before
                search_s += time.perf_counter() - t
                with open(match_cache, "w") as fh:
                    json.dump({"next_val": next_val,
                               "matches": matches, "evals": evals,
                               "search_s": search_s}, fh)
                print(f"searched val {next_val}/{n_val}, "
                      f"{len(matches)} matches, {evals} evals "
                      f"(search {search_s:.0f}s so far)",
                      flush=True)
                if out_of_budget("search"):
                    return
        print(f"extended segment-first search: {evals} exact "
              f"evals, {search_s:.0f}s")

        gray_cache, rgb_cache = {}, {}

        def gray_of(split, pos):
            key = (split, pos)
            if key not in gray_cache:
                gray_cache[key] = load_grayscale(paths[split][pos])
            return gray_cache[key]

        def rgb_of(split, pos):
            key = (split, pos)
            if key not in rgb_cache:
                rgb_cache[key] = load_rgb(paths[split][pos])
            return rgb_cache[key]

        pairs = []
        for val_i, train_i, ext, qwin, rwin in matches:
            pair = {
                "val": val_i, "train": train_i, "ext": ext,
                "std": segment_distance(
                    [int(v) for v in seg["val"][val_i][:N_STD]],
                    [int(v) for v in seg["train"][train_i][:N_STD]]),
                "same": labels["val"][val_i] == labels["train"][train_i],
                "opp": region_opponent_embedding_distance(
                    rgb_of("val", val_i), qwin,
                    rgb_of("train", train_i), rwin,
                    coeffs=4, size=16, windows=EXTENDED_SEGMENT_WINDOWS),
                "nmad": region_mad(
                    gray_of("val", val_i), qwin,
                    gray_of("train", train_i), rwin,
                    size=16, normalize=True,
                    windows=EXTENDED_SEGMENT_WINDOWS),
                "phash": hamming(phashes["val"][val_i],
                                 phashes["train"][train_i]),
            }
            for name, _, _ in models:
                pair[name] = float(1.0 - embeddings[name][val_i]
                                   @ embeddings[name][n_val + train_i])
            pairs.append(pair)
        with open(pairs_cache, "w") as fh:
            json.dump({"pairs": pairs, "phashes": phashes,
                       "hash_s": hash_s, "search_evals": evals,
                       "search_s": search_s}, fh)

    def queue_report(title, group):
        same = [p for p in group if p["same"]]
        diff = [p for p in group if not p["same"]]
        print(f"\n{title}: {len(group)} pairs, {len(same)} same-label "
              f"({len(same) / max(1, len(group)):.3f})")
        if not same or not diff:
            print("  single-class queue, no AUC/AP")
            return
        print(f"  {'signal':10s} {'AUC same':>9s} {'AUC planted':>11s} "
              f"{'AP':>6s} {'P@40':>6s} {'R50@':>6s} {'R90@':>6s}")
        for signal in ("opp", "nmad", "clip", "dino"):
            auc_same = auc_lower_is_positive(
                [p[signal] for p in same], [p[signal] for p in diff])
            if signal in pooled:
                auc_planted = auc_lower_is_positive(
                    pooled[signal], [p[signal] for p in diff])
                planted_s = f"{auc_planted:11.3f}"
            else:
                planted_s = f"{'(v0.29)':>11s}"
            order = sorted(group, key=lambda p: p[signal])
            labs = [1 if p["same"] else 0 for p in order]
            budgets = budget_for_recall(labs, (0.5, 0.9))
            print(f"  {signal:10s} {auc_same:9.3f} {planted_s} "
                  f"{average_precision(labs):6.3f} "
                  f"{sum(labs[:40]) / 40:6.3f} "
                  f"{budgets['0.50'] or -1:6d} "
                  f"{budgets['0.90'] or -1:6d}")
        # cut-offs: CIFAR transfer vs Tiny-calibrated planted R75
        for name, _, _ in models:
            tiny_r75 = quantile_threshold(pooled[name], 0.75)
            rows = distance_label_sweep(
                [p[name] for p in group], [p["same"] for p in group],
                [CIFAR_R75[name], tiny_r75], BASE,
                query_ids=[p["val"] for p in group])
            for label, row in (("CIFAR R75", rows[0]),
                               ("Tiny R75", rows[1])):
                rate = (f"{row.rate:.3f}" if row.rate is not None
                        else "  n/a")
                impl = (f"{row.implied:.3f} "
                        f"[{row.ci_low:.3f}, {row.ci_high:.3f}]"
                        if row.implied is not None else "n/a")
                print(f"  {name} <= {row.threshold:.3f} ({label}): "
                      f"{row.pairs} pairs, {row.queries_touched} val "
                      f"touched, same-label {rate} "
                      f"({row.same_label}), implied {impl}")
        kept = [p for p in group if p["opp"] <= 0.075]
        print(f"  opp <= 0.075 (v0.29 cut-off): {len(kept)} pairs, "
              f"{sum(p['same'] for p in kept)} same-label")

    queue_report("standard dirty queue segment<=8",
                 [p for p in pairs if p["std"] <= 8])
    queue_report("extended dirty queue segment<=8",
                 [p for p in pairs if p["ext"] <= 8])

    # ---- cross-split nearest neighbours + threshold sweeps
    val_labels = np.asarray(labels["val"])
    train_labels = np.asarray(labels["train"])
    floor = float(sum((val_labels == c).mean()
                      * (train_labels == c).mean()
                      for c in range(200)))
    print(f"\nsame-label floor (random pair): {floor:.4f}")
    phash_dist = np.empty((n_val, n_train), dtype=np.int16)
    for i in range(n_val):
        phash_dist[i] = [hamming(phashes["val"][i], hj)
                         for hj in phashes["train"]]
    nn_phash = phash_dist.argmin(axis=1)
    print(f"nearest-neighbour same-label: phash "
          f"{(train_labels[nn_phash] == val_labels).mean():.3f} "
          f"(median NN distance "
          f"{float(np.median(phash_dist.min(axis=1))):.0f} bits)")
    same_mask = val_labels[:, None] == train_labels[None, :]
    for name, _, _ in models:
        dist = 1.0 - embeddings[name][:n_val] @ embeddings[name][n_val:].T
        nn = dist.argmin(axis=1)
        nn_dist = dist[np.arange(n_val), nn]
        nn_same = train_labels[nn] == val_labels
        print(f"nearest-neighbour same-label: {name} "
              f"{nn_same.mean():.3f} (median NN cosine distance "
              f"{float(np.median(nn_dist)):.3f}; same-label NN "
              f"{float(np.median(nn_dist[nn_same])):.3f} vs "
              f"diff-label {float(np.median(nn_dist[~nn_same])):.3f})")
        # full-matrix sweep in numpy; distance_label_sweep is the
        # same instrument for queue-sized inputs (used above)
        print(f"  {name} threshold sweep (full subset matrix):")
        print(f"    {'thr':>6s} {'pairs':>8s} {'touched':>8s} "
              f"{'same-label':>10s} {'implied':>8s}")
        for thr in (0.02, 0.05, 0.08, 0.10, 0.15, 0.20, 0.25, 0.30,
                    0.40, 0.50):
            mask = dist <= thr
            count = int(mask.sum())
            if not count:
                print(f"    {thr:6.2f} {0:8d}")
                continue
            est = implied_duplicate_fraction(
                int(same_mask[mask].sum()), count, floor)
            print(f"    {thr:6.2f} {count:8d} "
                  f"{int(mask.any(axis=1).sum()) / n_val:8.2%} "
                  f"{est.rate:10.3f} {est.implied:8.3f} "
                  f"[{est.ci_low:.3f}, {est.ci_high:.3f}]")
        thr95 = quantile_threshold(pooled[name], 0.95)
        neural_close = dist <= thr95
        for label, mask in (
                (f"{name}<={thr95:.3f} (planted R95) & phash>12",
                 neural_close & (phash_dist > 12)),
                (f"phash<=8 & {name}>{thr95:.3f}",
                 (phash_dist <= 8) & ~neural_close),
                (f"both close ({name}<={thr95:.3f} & phash<=8)",
                 neural_close & (phash_dist <= 8))):
            count = int(mask.sum())
            same = float(same_mask[mask].mean()) if count else float("nan")
            print(f"  disagreement: {label}: {count} pairs, "
                  f"same-label {same:.3f}")
    print("  phash radius sweep:")
    for radius in (4, 6, 8, 10, 12):
        mask = phash_dist <= radius
        count = int(mask.sum())
        if not count:
            print(f"    r={radius:2d} {0:8d}")
            continue
        est = implied_duplicate_fraction(
            int(same_mask[mask].sum()), count, floor)
        print(f"    r={radius:2d} {count:8d} "
              f"{int(mask.any(axis=1).sum()) / n_val:8.2%} "
              f"same-label {est.rate:.3f} implied {est.implied:.3f} "
              f"[{est.ci_low:.3f}, {est.ci_high:.3f}]")

    print(f"\ncost: embed clip {embed_ms['clip']} ms/image, "
          f"dino {embed_ms['dino']} ms/image (None = cached); "
          f"extended segment+pHash "
          f"{hash_s / (n_val + n_train) * 1000:.1f} ms/image")
    print(f"total {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
