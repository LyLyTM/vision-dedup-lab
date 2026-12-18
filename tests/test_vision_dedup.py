import contextlib
import csv
import io
import json
import struct
import os
import random
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "benchmarks"))

from synth import (CROP_TRANSFORMS, TRANSFORMS, brightness,  # noqa: E402
                   crop_frac, make_image, noise, write_pgm)
from vision_dedup.index import BKTree, MultiIndex, UnionFind            # noqa: E402
from vision_dedup.cli import main as cli_main                # noqa: E402
from vision_dedup.hashes import (EXTENDED_SEGMENT_WINDOWS,  # noqa: E402
                                 HASHERS, SEGMENT_LADDERS,
                                 SEGMENT_WINDOWS,
                                 crop_fraction, edge_mid_windows,
                                 grid_windows, hamming, hash_image,
                                 load_grayscale, load_rgb, phash,
                                 segment_distance, segment_hashes,
                                 segment_ladder)
from vision_dedup.evidence import (compose_rect, explain_images,  # noqa: E402
                                   explain_pair, window_name)
from vision_dedup.scan import scan                           # noqa: E402
from vision_dedup.review import (build_review_queue,         # noqa: E402
                                 export_review_queue)
from vision_dedup.cleanup import (actions_by_split,          # noqa: E402
                                   build_cleanup_plan,
                                   export_cleanup_plan,
                                   percolation_cliff,
                                   sweep_cleanup_plans,
                                   sweep_cleanup_plans_by_threshold)
from vision_dedup.verdicts import (calibrate_thresholds,      # noqa: E402
                                   load_review_verdicts,
                                   normalize_decision)
from vision_dedup.sampling import (stratified_review_sample,  # noqa: E402
                                   weighted_estimates,
                                   weighted_to_markdown)
from vision_dedup.neural import (PRESETS, OnnxEmbedder,  # noqa: E402
                                 cosine_distance, cosine_similarity,
                                 distance_label_sweep,
                                 load_embeddings, nearest_neighbours,
                                 normalize_vector, pairs_below_threshold,
                                 save_embeddings)
from vision_dedup.datasets import (CIFAR10_CLASSES,          # noqa: E402
                                   cifar10_class_counts,
                                   cifar10_record_to_gray,
                                   cifar10_record_to_rgb,
                                   cifar100_class_counts,
                                   cifar100_label_names,
                                   cifar100_record_to_gray,
                                   cifar100_record_to_rgb,
                                   iter_cifar10_binary,
                                   iter_cifar100_binary,
                                   iter_tiny_imagenet,
                                   tiny_imagenet_class_counts,
                                   tiny_imagenet_wnids,
                                   tiny_imagenet_words)
from vision_dedup.verify import (color_embedding, embedding_distance,  # noqa: E402
                                 opponent_channels, pair_features,
                                 region_color_embedding_distance,
                                 region_color_mad, region_embedding,
                                 region_embedding_distance,
                                 opponent_embedding,
                                 region_opponent_embedding_distance,
                                 region_gradient_mad, window_support)
from vision_dedup.thresholds import (auc_lower_is_positive,      # noqa: E402
                                     bootstrap_threshold_ci,
                                     calibrate_from_distances, fpr_at,
                                     implied_duplicate_fraction,
                                     quantile, recall_at,
                                     threshold_at_fpr,
                                     threshold_at_recall,
                                     threshold_calibration_to_markdown,
                                     transfer_report)
from vision_dedup.ranking import (average_precision,  # noqa: E402
                                  budget_for_recall, calibration_bins,
                                  evaluate_rankings, fit_fusion_weights,
                                  fuse_scores, fusion_to_markdown,
                                  precision_recall_at_k,
                                  rank_percentiles, ranking_to_markdown)
from vision_dedup.twostage import (SegmentMatch, region_mad,  # noqa: E402
                                   segment_index_search,
                                   segment_match_search, two_stage_search,
                                   verify_segment_matches)


class TestHashes(unittest.TestCase):
    def test_identical_image_distance_zero(self):
        img = make_image(7)
        for hasher in HASHERS.values():
            self.assertEqual(hamming(hasher(img), hasher(img)), 0)

    def test_transforms_stay_close(self):
        # Photometric transforms (brightness/contrast/noise/blur) must
        # stay very close. Reframing (crop/shift) is the known hard case
        # for all three global hashes — the benchmark quantifies it —
        # so it only gets a loose sanity bound here.
        img = make_image(11)
        for name, hasher in HASHERS.items():
            base = hasher(img)
            for tname, fn in TRANSFORMS.items():
                d = hamming(base, hasher(fn(img, 99)))
                bound = 22 if tname == "crop_shift" else 8
                self.assertLessEqual(d, bound, f"{name}/{tname}: {d}")

    def test_different_images_far_apart(self):
        a, b = make_image(1), make_image(2)
        for name, hasher in HASHERS.items():
            self.assertGreater(hamming(hasher(a), hasher(b)), 12, name)

    def test_hash_is_64_bit(self):
        img = make_image(3)
        for hasher in HASHERS.values():
            self.assertTrue(0 <= hasher(img) < 2 ** 64)


class TestSegmentHash(unittest.TestCase):
    def test_window_ladder_shape(self):
        self.assertEqual(len(SEGMENT_WINDOWS), 35)
        self.assertEqual(SEGMENT_WINDOWS[0], (0.0, 0.0, 1.0, 1.0))
        # Edge strips: full-width / full-height bands are present.
        self.assertTrue(any(w[0] == 0.0 and w[2] == 1.0 and w[3] < 1.0
                            for w in SEGMENT_WINDOWS))
        self.assertTrue(any(w[1] == 0.0 and w[3] == 1.0 and w[2] < 1.0
                            for w in SEGMENT_WINDOWS))
        self.assertEqual(len(segment_hashes(make_image(3))), 35)

    def test_crops_stay_close_unlike_global(self):
        # The v0.1 weak spot: a centre/corner crop moves the global
        # pHash far beyond threshold, segment distance must stay <= 8.
        for seed in (11, 12, 13):
            img = make_image(seed)
            seg = segment_hashes(img)
            for name in ("center_crop78", "center_crop66",
                         "corner_crop78", "cornerBR_crop74"):
                cropped = CROP_TRANSFORMS[name](img, 1)
                self.assertGreater(hamming(phash(img), phash(cropped)), 10,
                                   f"{name} should fool global pHash")
                self.assertLessEqual(
                    segment_distance(seg, segment_hashes(cropped)), 8,
                    f"seed={seed} {name}")

    def test_wide_tall_edge_crops_stay_close(self):
        # v0.4 edge strips: aspect-ratio crops (wide/tall) and crops
        # flush to one edge aligned with no square window before;
        # measured recall@8 was 0.05-0.65 with the 17-window ladder.
        for seed in (11, 12, 13):
            img = make_image(seed)
            seg = segment_hashes(img)
            for name in ("wide_crop", "wide_top70", "wide_bottom70",
                         "wide_center59", "tall_center75",
                         "tall_left70", "tall_right70"):
                cropped = CROP_TRANSFORMS[name](img, 1)
                self.assertLessEqual(
                    segment_distance(seg, segment_hashes(cropped)), 8,
                    f"seed={seed} {name}")

    def test_different_images_stay_apart(self):
        a = segment_hashes(make_image(1))
        b = segment_hashes(make_image(2))
        self.assertGreater(segment_distance(a, b), 8)

    def test_segment_scan_finds_cropped_leakage(self):
        with tempfile.TemporaryDirectory() as root:
            for split in ("train", "test"):
                os.makedirs(os.path.join(root, split))
            base = make_image(31)
            write_pgm(base, os.path.join(root, "train", "a.pgm"))
            # Same image reframed (centre crop 78%) leaked into test:
            # invisible to global pHash, caught by segment mode.
            write_pgm(crop_frac(base, .11, .11, .89, .89),
                      os.path.join(root, "test", "a_crop.pgm"))
            write_pgm(make_image(32), os.path.join(root, "train", "b.pgm"))
            write_pgm(make_image(33), os.path.join(root, "test", "c.pgm"))
            glob = scan(root, method="phash", threshold=10)
            self.assertEqual(glob.leakage, [])
            seg = scan(root, method="segment", threshold=8)
            self.assertEqual(len(seg.leakage), 1)
            a, b, d = seg.leakage[0]
            self.assertEqual({a, b}, {"train/a.pgm", "test/a_crop.pgm"})
            self.assertLessEqual(d, 8)
            # JSON report carries all 35 window hashes per image.
            hashes = seg.to_dict()["hashes"]
            self.assertTrue(all(len(v) == 35 for v in hashes.values()))


class TestBKTree(unittest.TestCase):
    def test_matches_brute_force(self):
        rng = random.Random(123)
        hashes = [rng.getrandbits(64) for _ in range(800)]
        for i in range(0, 800, 25):  # plant near-duplicates
            h = hashes[i]
            for bit in rng.sample(range(64), 5):
                h ^= 1 << bit
            hashes.append(h)
        tree = BKTree()
        for i, h in enumerate(hashes):
            tree.add(h, str(i))
        for radius in (0, 4, 8, 12):
            for q in hashes[::37]:
                got = sorted(tree.search(q, radius))
                want = sorted((str(i), hamming(q, h))
                              for i, h in enumerate(hashes)
                              if hamming(q, h) <= radius)
                self.assertEqual(got, want)

    def test_multi_index_matches_brute_force(self):
        rng = random.Random(321)
        hashes = [rng.getrandbits(64) for _ in range(3000)]
        for i in range(0, 3000, 17):  # plant near-duplicates
            h = hashes[i]
            for bit in rng.sample(range(64), rng.randint(0, 12)):
                h ^= 1 << bit
            hashes.append(h)
        index = MultiIndex()
        for i, h in enumerate(hashes):
            index.add(h, str(i))
        for radius in (0, 4, 6, 8, 10, 12, 20):
            for q in hashes[::101]:
                got = sorted(index.search(q, radius))
                want = sorted((str(i), hamming(q, h))
                              for i, h in enumerate(hashes)
                              if hamming(q, h) <= radius)
                self.assertEqual(got, want, f"radius={radius}")

    def test_multi_index_verifies_few_candidates(self):
        rng = random.Random(9)
        index = MultiIndex()
        for i in range(20000):
            index.add(rng.getrandbits(64), str(i))
        list(index.search(rng.getrandbits(64), 10))
        # Exact verification must touch only a small candidate set.
        self.assertLess(index.distance_evals, 20000 // 20)

    def test_duplicate_hash_keeps_all_ids(self):
        tree = BKTree()
        tree.add(42, "a")
        tree.add(42, "b")
        self.assertEqual(sorted(tree.search(42, 0)), [("a", 0), ("b", 0)])

    def test_union_find_clusters(self):
        uf = UnionFind()
        uf.union("a", "b")
        uf.union("b", "c")
        uf.union("x", "y")
        self.assertEqual(sorted(uf.groups()), [["a", "b", "c"], ["x", "y"]])


class TestScan(unittest.TestCase):
    def _dataset(self, root):
        for split in ("train", "val", "test"):
            os.makedirs(os.path.join(root, split))
        base = make_image(21)
        write_pgm(base, os.path.join(root, "train", "a.pgm"))
        # near-duplicate of train/a leaked into test
        write_pgm(TRANSFORMS["brightness+25"](base, 1),
                  os.path.join(root, "test", "a_copy.pgm"))
        write_pgm(make_image(22), os.path.join(root, "train", "b.pgm"))
        write_pgm(make_image(23), os.path.join(root, "val", "c.pgm"))
        with open(os.path.join(root, "train", "broken.pgm"), "wb") as fh:
            fh.write(b"not an image")

    def test_scan_finds_leakage_and_errors(self):
        with tempfile.TemporaryDirectory() as root:
            self._dataset(root)
            report = scan(root, method="phash", threshold=10)
            self.assertEqual(len(report.records), 4)
            self.assertEqual(len(report.leakage), 1)
            a, b, d = report.leakage[0]
            self.assertEqual({a, b},
                             {"train/a.pgm", "test/a_copy.pgm"})
            self.assertLessEqual(d, 10)
            self.assertEqual(len(report.errors), 1)
            self.assertEqual(report.clusters,
                             [["test/a_copy.pgm", "train/a.pgm"]])

    def test_cli_fail_on_leakage_exit_code(self):
        with tempfile.TemporaryDirectory() as root:
            self._dataset(root)
            out = os.path.join(root, "report.json")
            code = cli_main(["scan", root, "--format", "json",
                             "--output", out, "--fail-on-leakage"])
            self.assertEqual(code, 2)
            self.assertTrue(os.path.exists(out))

    def test_hash_image_roundtrip_pgm(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "x.pgm")
            write_pgm(make_image(5), path)
            self.assertEqual(hash_image(path, "phash"),
                             hash_image(path, "phash"))


class TestIncrementalCache(unittest.TestCase):
    def _dataset(self, root):
        for split in ("train", "test"):
            os.makedirs(os.path.join(root, split))
        base = make_image(31)
        write_pgm(base, os.path.join(root, "train", "a.pgm"))
        write_pgm(TRANSFORMS["brightness+25"](base, 1),
                  os.path.join(root, "test", "a_copy.pgm"))
        write_pgm(make_image(32), os.path.join(root, "train", "b.pgm"))

    def test_second_scan_reuses_all_hashes(self):
        with tempfile.TemporaryDirectory() as root:
            self._dataset(root)
            cache = os.path.join(root, "cache.json")
            first = scan(root, method="segment", threshold=8,
                         cache_path=cache)
            self.assertEqual((first.cache_hits, first.cache_misses), (0, 3))
            second = scan(root, method="segment", threshold=8,
                          cache_path=cache)
            self.assertEqual((second.cache_hits, second.cache_misses), (3, 0))
            self.assertEqual(first.pairs, second.pairs)
            self.assertEqual(first.leakage, second.leakage)
            self.assertEqual(second.to_dict()["cache"]["hits"], 3)

    def test_changed_and_deleted_files(self):
        with tempfile.TemporaryDirectory() as root:
            self._dataset(root)
            cache = os.path.join(root, "cache.json")
            scan(root, method="phash", threshold=10, cache_path=cache)
            changed = os.path.join(root, "train", "b.pgm")
            write_pgm(make_image(33), changed)
            st = os.stat(changed)
            os.utime(changed, ns=(st.st_atime_ns,
                                  st.st_mtime_ns + 1_000_000_000))
            os.remove(os.path.join(root, "test", "a_copy.pgm"))
            report = scan(root, method="phash", threshold=10,
                          cache_path=cache)
            self.assertEqual((report.cache_hits, report.cache_misses), (1, 1))
            with open(cache, encoding="utf-8") as fh:
                entries = json.load(fh)["entries"]
            self.assertEqual(sorted(entries),
                             ["train/a.pgm", "train/b.pgm"])

    def test_corrupt_or_wrong_method_cache_recomputes(self):
        with tempfile.TemporaryDirectory() as root:
            self._dataset(root)
            cache = os.path.join(root, "cache.json")
            with open(cache, "w", encoding="utf-8") as fh:
                fh.write("{not json")
            report = scan(root, method="phash", threshold=10,
                          cache_path=cache)
            self.assertEqual((report.cache_hits, report.cache_misses), (0, 3))
            other = scan(root, method="ahash", threshold=10,
                         cache_path=cache)
            self.assertEqual((other.cache_hits, other.cache_misses), (0, 3))

    def test_stale_ladder_cache_recomputes(self):
        # A cache written by an older segment ladder (17 hashes per
        # image, pre-v0.4) must never be reused as if it were the
        # current 35-window ladder: length mismatch -> recompute.
        with tempfile.TemporaryDirectory() as root:
            self._dataset(root)
            cache = os.path.join(root, "cache.json")
            scan(root, method="segment", threshold=8, cache_path=cache)
            with open(cache, encoding="utf-8") as fh:
                data = json.load(fh)
            for entry in data["entries"].values():
                entry["hashes"] = entry["hashes"][:17]
            with open(cache, "w", encoding="utf-8") as fh:
                json.dump(data, fh)
            report = scan(root, method="segment", threshold=8,
                          cache_path=cache)
            self.assertEqual((report.cache_hits, report.cache_misses),
                             (0, 3))
            self.assertTrue(all(len(r.segment_hashes) == 35
                                for r in report.records))


class TestEvidence(unittest.TestCase):
    """Evidence trail: the explanation must match the known transform."""

    @classmethod
    def setUpClass(cls):
        cls.img = make_image(5)
        cls.base = segment_hashes(cls.img)

    def explain(self, other):
        return explain_pair(self.base, segment_hashes(other))

    def test_window_names_unique(self):
        names = [window_name(i) for i in range(len(SEGMENT_WINDOWS))]
        self.assertEqual(len(set(names)), len(names))
        self.assertEqual(names[0], "full")
        self.assertIn("band-top88", names)
        self.assertIn("center76", names)

    def test_compose_rect_algebra(self):
        # B = top 70% of A; band-top88 of B covers top 61.6% of A.
        r = compose_rect((0.0, 0.0, 1.0, 0.616), (0.0, 0.0, 1.0, 0.88))
        self.assertAlmostEqual(r[3], 0.70, places=9)
        # Identical windows compose to the full frame.
        r = compose_rect((0.12, 0.12, 0.88, 0.88),
                         (0.12, 0.12, 0.88, 0.88))
        for got, want in zip(r, (0.0, 0.0, 1.0, 1.0)):
            self.assertAlmostEqual(got, want, places=9)

    def test_identical_and_photometric_are_same_frame(self):
        self.assertEqual(self.explain(self.img).relation, "same_frame")
        ev = self.explain(noise(brightness(self.img, 20), 6, 1))
        self.assertEqual(ev.relation, "same_frame")
        self.assertIsNone(ev.estimated_crop_rect)

    def test_center_crop_relation_and_rect(self):
        ev = self.explain(crop_frac(self.img, .11, .11, .89, .89))
        self.assertEqual(ev.relation, "b_is_crop_of_a")
        rect = ev.estimated_crop_rect
        self.assertIsNotNone(rect)
        # True rect (.11,.11,.89,.89); estimate within one ladder rung.
        for got, want in zip(rect, (.11, .11, .89, .89)):
            self.assertAlmostEqual(got, want, delta=0.07)
        self.assertAlmostEqual(ev.retained_area, 0.78 ** 2, delta=0.12)
        d = ev.to_dict()
        self.assertEqual(d["relation"], "b_is_crop_of_a")
        self.assertTrue(d["is_match"])
        self.assertEqual(len(d["trail"]), 3)
        json.dumps(d)  # must be JSON-serialisable

    def test_wide_crop_relation(self):
        ev = self.explain(crop_frac(self.img, 0, 0, 1, .70))
        self.assertEqual(ev.relation, "b_is_crop_of_a")
        self.assertAlmostEqual(ev.estimated_crop_rect[3], 0.70,
                               delta=0.08)

    def test_both_reframed_is_not_a_crop_claim(self):
        a = crop_frac(self.img, 0, 0, .80, .80)
        b = crop_frac(self.img, .20, .20, 1, 1)
        ev = explain_images(a, b)
        self.assertIn(ev.relation, ("shared_subregion", "no_match"))
        self.assertIsNone(ev.estimated_crop_rect)

    def test_unrelated_is_no_match(self):
        ev = self.explain(make_image(6))
        self.assertEqual(ev.relation, "no_match")
        self.assertFalse(ev.is_match)
        self.assertIsNone(ev.estimated_crop_rect)

    def test_wrong_hash_count_rejected(self):
        with self.assertRaises(ValueError):
            explain_pair(self.base[:17], self.base)

    def test_scan_report_carries_evidence(self):
        with tempfile.TemporaryDirectory() as root:
            os.makedirs(os.path.join(root, "train"))
            os.makedirs(os.path.join(root, "test"))
            write_pgm(self.img, os.path.join(root, "train", "a.pgm"))
            write_pgm(crop_frac(self.img, .11, .11, .89, .89),
                      os.path.join(root, "test", "a_crop.pgm"))
            report = scan(root, method="segment", threshold=8)
            self.assertEqual(len(report.leakage), 1)
            pair = report.to_dict()["leakage_pairs"][0]
            ev = pair["evidence"]
            # Pair order follows scan order (test/ before train/), so
            # the crop is side A here; direction must match the paths.
            self.assertEqual(pair["a"], "test/a_crop.pgm")
            self.assertEqual(ev["relation"], "a_is_crop_of_b")
            self.assertIn("Bằng chứng biến đổi", report.to_markdown())

    def test_cli_explain(self):
        with tempfile.TemporaryDirectory() as root:
            a = os.path.join(root, "a.pgm")
            b = os.path.join(root, "b.pgm")
            write_pgm(self.img, a)
            write_pgm(crop_frac(self.img, .11, .11, .89, .89), b)
            self.assertEqual(cli_main(["explain", a, b]), 0)
            write_pgm(make_image(6), b)
            self.assertEqual(cli_main(["explain", a, b]), 1)


class TestHashSpeedOptimisations(unittest.TestCase):
    """v0.6 speedups must not change a single hash bit.

    The reference implementations here are the pre-v0.6 algorithms:
    full 32x32 DCT for pHash, crop-copy-then-hash per segment window,
    bin(x).count("1") Hamming distance.
    """

    @staticmethod
    def _ref_phash(img, size=8, highfreq=32):
        import math

        from vision_dedup.hashes import resize_bilinear
        small = resize_bilinear(img, highfreq, highfreq)
        n = highfreq
        cos = [[math.cos((2 * x + 1) * u * math.pi / (2 * n))
                for x in range(n)] for u in range(n)]

        def dct1d(vec):
            return [sum(vec[x] * cos[u][x] for x in range(n))
                    for u in range(n)]

        tmp = [dct1d(row) for row in small]
        cols = [dct1d([tmp[y][x] for y in range(n)]) for x in range(n)]
        dct = [[cols[x][y] for x in range(n)] for y in range(n)]
        coeffs = [dct[y][x] for y in range(size) for x in range(size)]
        rest = sorted(coeffs[1:])
        median = rest[len(rest) // 2]
        value = 0
        for c in coeffs:
            value = (value << 1) | (1 if c > median else 0)
        return value

    def test_phash_low_dct_matches_full_dct(self):
        rng = random.Random(20261218)
        images = [make_image(i) for i in range(4)]
        images.append([[rng.uniform(0, 255) for _ in range(37)]
                       for _ in range(53)])  # non-square, odd size
        images.append([[128.0] * 16 for _ in range(16)])  # constant
        for img in images:
            self.assertEqual(phash(img), self._ref_phash(img))
            self.assertEqual(phash(img, size=4, highfreq=16),
                             self._ref_phash(img, size=4, highfreq=16))

    def test_segment_hashes_match_crop_then_hash(self):
        rng = random.Random(7)
        images = [make_image(3),
                  [[rng.uniform(0, 255) for _ in range(61)]
                   for _ in range(43)]]
        for img in images:
            for method, hasher in HASHERS.items():
                want = tuple(hasher(crop_fraction(img, *win))
                             for win in SEGMENT_WINDOWS)
                self.assertEqual(segment_hashes(img, method), want)

    def test_hamming_and_segment_distance_match_reference(self):
        rng = random.Random(11)
        for _ in range(200):
            a, b = rng.getrandbits(64), rng.getrandbits(64)
            self.assertEqual(hamming(a, b), bin(a ^ b).count("1"))
        for _ in range(50):
            a = [rng.getrandbits(64) for _ in range(35)]
            b = [rng.getrandbits(64) for _ in range(35)]
            want = min(bin(x ^ y).count("1") for x in a for y in b)
            self.assertEqual(segment_distance(a, b), want)
        self.assertEqual(segment_distance([5, 9], [9, 12]), 0)

    def test_empty_image_rejected(self):
        for hasher in HASHERS.values():
            with self.assertRaises(ValueError):
                hasher([])
            with self.assertRaises(ValueError):
                hasher([[]])
        with self.assertRaises(ValueError):
            segment_hashes([])


class TestCifar10BinaryReader(unittest.TestCase):
    def _record(self, label, r, g, b):
        return bytes([label]) + bytes([r]) * 1024 + bytes([g]) * 1024 \
            + bytes([b]) * 1024

    def _write_dataset(self, root, train_records, test_records):
        # Five train batches; put everything in batch 1, rest empty.
        with open(os.path.join(root, "data_batch_1.bin"), "wb") as fh:
            fh.write(b"".join(train_records))
        for i in range(2, 6):
            open(os.path.join(root, f"data_batch_{i}.bin"), "wb").close()
        with open(os.path.join(root, "test_batch.bin"), "wb") as fh:
            fh.write(b"".join(test_records))

    def test_record_to_gray_luma_weights(self):
        gray = cifar10_record_to_gray(self._record(3, 100, 150, 200))
        self.assertEqual((len(gray), len(gray[0])), (32, 32))
        self.assertAlmostEqual(gray[0][0],
                               0.299 * 100 + 0.587 * 150 + 0.114 * 200)
        # Pure red/green/blue pin each weight separately.
        self.assertAlmostEqual(
            cifar10_record_to_gray(self._record(0, 255, 0, 0))[5][5],
            0.299 * 255)
        self.assertAlmostEqual(
            cifar10_record_to_gray(self._record(0, 0, 255, 0))[5][5],
            0.587 * 255)
        self.assertAlmostEqual(
            cifar10_record_to_gray(self._record(0, 0, 0, 255))[5][5],
            0.114 * 255)

    def test_record_wrong_size_rejected(self):
        with self.assertRaises(ValueError):
            cifar10_record_to_gray(b"\x00" * 3072)

    def test_iter_splits_indices_labels_raw(self):
        with tempfile.TemporaryDirectory() as root:
            self._write_dataset(
                root,
                [self._record(1, 10, 20, 30), self._record(2, 40, 50, 60)],
                [self._record(9, 70, 80, 90)])
            rows = list(iter_cifar10_binary(root))
        self.assertEqual([(s, i, lab) for s, i, lab, _g, _r in rows],
                         [("train", 0, 1), ("train", 1, 2),
                          ("test", 0, 9)])
        self.assertEqual(len(rows[0][4]), 3072)
        self.assertEqual(rows[0][4][0], 10)      # red plane first
        self.assertEqual(rows[0][4][1024], 20)   # then green
        self.assertEqual(rows[0][4][2048], 30)   # then blue

    def test_iter_rejects_truncated_file(self):
        with tempfile.TemporaryDirectory() as root:
            self._write_dataset(root, [self._record(1, 0, 0, 0) + b"x"],
                                [])
            with self.assertRaises(ValueError):
                list(iter_cifar10_binary(root))

    def test_iter_missing_file_raises(self):
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises(FileNotFoundError):
                list(iter_cifar10_binary(root))

    def test_class_counts(self):
        with tempfile.TemporaryDirectory() as root:
            self._write_dataset(
                root,
                [self._record(1, 0, 0, 0), self._record(1, 0, 0, 0),
                 self._record(4, 0, 0, 0)],
                [self._record(9, 0, 0, 0)])
            counts = cifar10_class_counts(root)
        self.assertEqual(len(CIFAR10_CLASSES), 10)
        self.assertEqual(counts["train"][1], 2)
        self.assertEqual(counts["train"][4], 1)
        self.assertEqual(counts["test"][9], 1)
        self.assertEqual(sum(counts["train"]), 3)


class TestCifar100BinaryReader(unittest.TestCase):
    def _record(self, coarse, fine, r, g, b):
        # On-disk order is coarse label first, fine label second.
        return bytes([coarse, fine]) + bytes([r]) * 1024 \
            + bytes([g]) * 1024 + bytes([b]) * 1024

    def _write_dataset(self, root, train_records, test_records):
        with open(os.path.join(root, "train.bin"), "wb") as fh:
            fh.write(b"".join(train_records))
        with open(os.path.join(root, "test.bin"), "wb") as fh:
            fh.write(b"".join(test_records))

    def test_record_to_gray_matches_cifar10_pixels(self):
        record = self._record(7, 42, 100, 150, 200)
        gray = cifar100_record_to_gray(record)
        self.assertEqual((len(gray), len(gray[0])), (32, 32))
        self.assertAlmostEqual(gray[0][0],
                               0.299 * 100 + 0.587 * 150 + 0.114 * 200)
        # Same pixels through the CIFAR-10 path (one label byte less).
        self.assertEqual(gray, cifar10_record_to_gray(record[1:]))
        r, g, b = cifar100_record_to_rgb(record)
        self.assertEqual((r[0][0], g[0][0], b[0][0]), (100.0, 150.0, 200.0))

    def test_record_wrong_size_rejected(self):
        with self.assertRaises(ValueError):
            cifar100_record_to_gray(b"\x00" * 3073)
        with self.assertRaises(ValueError):
            cifar100_record_to_rgb(b"\x00" * 3075)

    def test_iter_fine_before_coarse_in_tuple(self):
        with tempfile.TemporaryDirectory() as root:
            self._write_dataset(
                root,
                [self._record(3, 41, 10, 20, 30),
                 self._record(3, 42, 40, 50, 60)],
                [self._record(19, 99, 70, 80, 90)])
            rows = list(iter_cifar100_binary(root))
        self.assertEqual([(s, i, fine, coarse)
                          for s, i, fine, coarse, _g, _r in rows],
                         [("train", 0, 41, 3), ("train", 1, 42, 3),
                          ("test", 0, 99, 19)])
        self.assertEqual(len(rows[0][5]), 3072)
        self.assertEqual(rows[0][5][0], 10)
        self.assertEqual(rows[0][5][1024], 20)
        self.assertEqual(rows[0][5][2048], 30)

    def test_iter_rejects_truncated_and_missing(self):
        with tempfile.TemporaryDirectory() as root:
            self._write_dataset(root, [self._record(1, 2, 0, 0, 0) + b"x"],
                                [])
            with self.assertRaises(ValueError):
                list(iter_cifar100_binary(root))
            with self.assertRaises(ValueError):
                cifar100_class_counts(root)
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises(FileNotFoundError):
                list(iter_cifar100_binary(root))

    def test_class_counts_and_label_names(self):
        with tempfile.TemporaryDirectory() as root:
            self._write_dataset(
                root,
                [self._record(3, 41, 0, 0, 0), self._record(3, 41, 0, 0, 0),
                 self._record(4, 42, 0, 0, 0)],
                [self._record(19, 99, 0, 0, 0)])
            with open(os.path.join(root, "fine_label_names.txt"), "w") as fh:
                fh.write("\n".join(f"fine{i}" for i in range(100)) + "\n")
            with open(os.path.join(root, "coarse_label_names.txt"), "w") as fh:
                fh.write("\n".join(f"coarse{i}" for i in range(20)) + "\n")
            counts = cifar100_class_counts(root)
            fine_names, coarse_names = cifar100_label_names(root)
        self.assertEqual(len(counts["train"]["fine"]), 100)
        self.assertEqual(len(counts["train"]["coarse"]), 20)
        self.assertEqual(counts["train"]["fine"][41], 2)
        self.assertEqual(counts["train"]["coarse"][3], 2)
        self.assertEqual(counts["test"]["fine"][99], 1)
        self.assertEqual((len(fine_names), len(coarse_names)), (100, 20))
        self.assertEqual(fine_names[41], "fine41")


class TestTinyImagenetReader(unittest.TestCase):
    def _write_dataset(self, root, wnids=("n00000001", "n00000002"),
                       train_files=None, val_annotations=None,
                       val_files=None):
        with open(os.path.join(root, "wnids.txt"), "w") as fh:
            fh.write("\n".join(wnids) + "\n")
        with open(os.path.join(root, "words.txt"), "w") as fh:
            fh.write("n00000001\tfirst thing\nn00000002\tsecond\n"
                     "n99999999\tnot a class\n")
        train_files = train_files or {wnids[0]: ["a.JPEG", "b.JPEG"],
                                      wnids[1]: ["c.JPEG"]}
        for wnid, names in train_files.items():
            folder = os.path.join(root, "train", wnid, "images")
            os.makedirs(folder)
            for name in names:
                with open(os.path.join(folder, name), "wb") as fh:
                    fh.write(b"jpeg-bytes")
        os.makedirs(os.path.join(root, "val", "images"))
        val_annotations = val_annotations or [
            ("val_1.JPEG", wnids[1]), ("val_0.JPEG", wnids[0])]
        with open(os.path.join(root, "val", "val_annotations.txt"),
                  "w") as fh:
            for name, wnid in val_annotations:
                fh.write(f"{name}\t{wnid}\t0\t0\t10\t10\n")
        for name in (val_files if val_files is not None
                     else [n for n, _w in val_annotations]):
            with open(os.path.join(root, "val", "images", name),
                      "wb") as fh:
                fh.write(b"jpeg-bytes")

    def test_iter_order_labels_and_paths(self):
        with tempfile.TemporaryDirectory() as root:
            # wnids order (not alphabetical) defines label order.
            self._write_dataset(root, wnids=("n00000002", "n00000001"))
            rows = list(iter_tiny_imagenet(root))
        self.assertEqual([(s, i, label, wnid)
                          for s, i, label, wnid, _p in rows],
                         [("train", 0, 0, "n00000002"),
                          ("train", 1, 0, "n00000002"),
                          ("train", 2, 1, "n00000001"),
                          ("val", 0, 0, "n00000002"),
                          ("val", 1, 1, "n00000001")])
        self.assertTrue(rows[0][4].endswith(
            os.path.join("train", "n00000002", "images", "a.JPEG")))
        self.assertTrue(rows[3][4].endswith(
            os.path.join("val", "images", "val_0.JPEG")))

    def test_wnids_words_and_counts(self):
        with tempfile.TemporaryDirectory() as root:
            self._write_dataset(root)
            self.assertEqual(tiny_imagenet_wnids(root),
                             ["n00000001", "n00000002"])
            words = tiny_imagenet_words(root)
            counts = tiny_imagenet_class_counts(root)
        self.assertEqual(words["n00000001"], "first thing")
        self.assertEqual(counts, {"train": [2, 1], "val": [1, 1]})

    def test_unknown_val_wnid_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            self._write_dataset(
                root, val_annotations=[("val_0.JPEG", "n12345678")])
            with self.assertRaises(ValueError):
                list(iter_tiny_imagenet(root))

    def test_missing_and_unannotated_val_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            self._write_dataset(root, val_files=["val_0.JPEG"])
            with self.assertRaises(ValueError):
                list(iter_tiny_imagenet(root))
        with tempfile.TemporaryDirectory() as root:
            self._write_dataset(
                root, val_files=["val_0.JPEG", "val_1.JPEG",
                                 "val_2.JPEG"])
            with self.assertRaises(ValueError):
                list(iter_tiny_imagenet(root))

    def test_duplicate_wnids_and_missing_layout_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            self._write_dataset(root, wnids=("n00000001", "n00000001"))
            with self.assertRaises(ValueError):
                tiny_imagenet_wnids(root)
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises(FileNotFoundError):
                list(iter_tiny_imagenet(root))


class TestTwoStage(unittest.TestCase):
    def test_lazy_providers_only_for_candidate_images(self):
        img, far_q, far_r = make_image(21), make_image(22), make_image(23)
        moved = brightness(img, 25)
        queries = {"q": phash(img), "q_far": phash(far_q)}
        refs = {"r": phash(moved), "r_far": phash(far_r)}
        # Precondition: only q/r are within the candidate radius.
        for qid, qh in queries.items():
            for rid, rh in refs.items():
                if (qid, rid) != ("q", "r"):
                    self.assertGreater(hamming(qh, rh), 12, (qid, rid))
        images = {"q": img, "q_far": far_q, "r": moved, "r_far": far_r}
        calls = []

        def provider(item_id):
            calls.append(item_id)
            return segment_hashes(images[item_id])

        result = two_stage_search(queries, refs, provider, provider,
                                  candidate_radius=12, segment_threshold=8)
        self.assertEqual([(m.query_id, m.reference_id)
                          for m in result.matches], [("q", "r")])
        self.assertEqual(result.candidate_pairs, 1)
        self.assertEqual(sorted(calls), ["q", "r"])  # far images untouched
        self.assertEqual(result.segment_hashed_queries, 1)
        self.assertEqual(result.segment_hashed_references, 1)
        match = result.matches[0]
        self.assertLessEqual(match.segment_distance,
                             match.global_distance)

    def test_margin_pairs_kept_only_when_a_window_matches(self):
        # Both references sit at global distance 10 (inside candidate
        # radius 12, outside segment threshold 8). One has a window
        # 3 bits from a query window (reframed duplicate signature),
        # the other has no close window (hash collision) and must be
        # rejected by stage 2.
        query_hash = 0
        ref_hash = (1 << 10) - 1  # 10 bits set
        queries = {"q": query_hash}
        refs = {"crop_like": ref_hash, "collision": ref_hash}
        q_segments = {"q": (query_hash, 0)}
        r_segments = {"crop_like": (ref_hash, 0b111),
                      "collision": (ref_hash, ref_hash)}
        result = two_stage_search(
            queries, refs,
            lambda i: q_segments[i], lambda i: r_segments[i],
            candidate_radius=12, segment_threshold=8)
        self.assertEqual(result.candidate_pairs, 2)
        self.assertEqual([(m.reference_id, m.global_distance,
                           m.segment_distance) for m in result.matches],
                         [("crop_like", 10, 3)])

    def test_hard_crop_missed_by_stage1_found_by_segment_index(self):
        # The documented hard limit: a centre crop moves the global
        # pHash beyond any usable candidate radius, so stage 1 never
        # proposes the pair; indexing segment windows directly finds it.
        img = make_image(31)
        cropped = CROP_TRANSFORMS["center_crop66"](img, 1)
        self.assertGreater(hamming(phash(img), phash(cropped)), 12)
        calls = []
        result = two_stage_search(
            {"q": phash(cropped)}, {"r": phash(img)},
            lambda i: calls.append(i) or segment_hashes(cropped),
            lambda i: calls.append(i) or segment_hashes(img),
            candidate_radius=12, segment_threshold=8)
        self.assertEqual(result.matches, ())
        self.assertEqual(calls, [])
        found = segment_index_search(
            {"q": segment_hashes(cropped)}, {"r": segment_hashes(img)},
            segment_threshold=8)
        self.assertEqual(len(found), 1)
        self.assertLessEqual(found[0].segment_distance, 8)
        self.assertGreater(found[0].global_distance, 12)

    def test_segment_index_matches_brute_force(self):
        rng = random.Random(20261218)
        refs = {f"r{i}": tuple(rng.getrandbits(64) for _ in range(5))
                for i in range(40)}
        queries = {}
        for i in range(30):
            if i % 3 == 0:  # plant a near copy of a reference window
                base = list(refs[f"r{i}"])
                base[2] ^= 0b101  # flip 2 bits in one window
                queries[f"q{i}"] = tuple(base)
            else:
                queries[f"q{i}"] = tuple(rng.getrandbits(64)
                                         for _ in range(5))
        found = {(m.query_id, m.reference_id): m.segment_distance
                 for m in segment_index_search(queries, refs, 6)}
        brute = {}
        for qid, qseg in queries.items():
            for rid, rseg in refs.items():
                d = segment_distance(qseg, rseg)
                if d <= 6:
                    brute[(qid, rid)] = d
        self.assertEqual(found, brute)
        self.assertTrue(brute)  # planted pairs really are there

    def test_validation_and_empty_inputs(self):
        with self.assertRaises(ValueError):
            two_stage_search({}, {}, lambda i: (), lambda i: (),
                             candidate_radius=-1)
        with self.assertRaises(ValueError):
            segment_index_search({}, {}, segment_threshold=-1)
        result = two_stage_search({}, {}, lambda i: (), lambda i: ())
        self.assertEqual(result.matches, ())
        self.assertEqual(result.candidate_pairs, 0)
        self.assertEqual(segment_index_search({}, {}), ())


class TestSegmentFirst(unittest.TestCase):
    """v0.9: segment-first with winning windows + region verification."""

    def test_match_search_matches_brute_force_with_windows(self):
        rng = random.Random(20261219)
        refs = {f"r{i}": tuple(rng.getrandbits(64) for _ in range(6))
                for i in range(40)}
        queries = {}
        for i in range(30):
            if i % 3 == 0:  # plant a near copy of a reference window
                base = list(refs[f"r{i}"])
                base[4] ^= 0b101  # flip 2 bits in window 4
                queries[f"q{i}"] = tuple(base)
            else:
                queries[f"q{i}"] = tuple(rng.getrandbits(64)
                                         for _ in range(6))
        result = segment_match_search(queries, refs, segment_threshold=6)
        brute = {}
        for qid, qseg in queries.items():
            for rid, rseg in refs.items():
                cand = min((hamming(q, r), qi, ri)
                           for qi, q in enumerate(qseg)
                           for ri, r in enumerate(rseg))
                if cand[0] <= 6:
                    brute[(qid, rid)] = cand
        found = {(m.query_id, m.reference_id):
                 (m.segment_distance, m.query_window, m.reference_window)
                 for m in result.matches}
        self.assertEqual(found, brute)
        self.assertTrue(brute)  # planted pairs really are there
        self.assertEqual(result.indexed_windows, 40 * 6)
        for m in result.matches:
            self.assertEqual(
                m.global_distance,
                hamming(queries[m.query_id][0], refs[m.reference_id][0]))
            self.assertEqual(
                m.segment_distance,
                hamming(queries[m.query_id][m.query_window],
                        refs[m.reference_id][m.reference_window]))

    def test_tie_breaking_is_deterministic(self):
        # Two window pairs at the same distance: smallest query window,
        # then smallest reference window, must win regardless of the
        # order the index returns candidates in.
        query = {"q": (0, 0b11, 0b11)}
        ref = {"r": (0b11, 0b11, 0)}
        (match,) = segment_match_search(query, ref, 2).matches
        self.assertEqual(match.segment_distance, 0)
        self.assertEqual((match.query_window, match.reference_window),
                         (0, 2))

    def test_region_mad_identical_and_unrelated(self):
        img = make_image(41)
        other = make_image(42)
        self.assertEqual(region_mad(img, 0, img, 0), 0.0)
        self.assertEqual(region_mad(img, 3, img, 3), 0.0)
        self.assertGreater(region_mad(img, 0, other, 0), 15.0)
        # A crop of the image vs the matching ladder window of the
        # original: same content, so MAD stays small even though the
        # frames differ.
        cropped = crop_frac(img, 0.11, 0.11, 0.89, 0.89)
        self.assertLess(region_mad(cropped, 0, img, 2), 12.0)

    def test_region_mad_normalize_ignores_brightness(self):
        img = make_image(44)
        brighter = brightness(img, 20)
        # Raw MAD is saturated by the +20 shift alone; the normalized
        # variant sees through it (clipping at 255 leaves a residue).
        self.assertGreater(region_mad(brighter, 0, img, 0), 15.0)
        self.assertLess(
            region_mad(brighter, 0, img, 0, normalize=True), 5.0)
        self.assertEqual(
            region_mad(img, 0, img, 0, normalize=True), 0.0)

    def test_region_mad_validation(self):
        img = make_image(43)
        with self.assertRaises(ValueError):
            region_mad(img, -1, img, 0)
        with self.assertRaises(ValueError):
            region_mad(img, 0, img, len(SEGMENT_WINDOWS))
        with self.assertRaises(ValueError):
            region_mad(img, 0, img, 0, size=0)

    def test_verify_keeps_crop_rejects_collision(self):
        img = make_image(51)
        cropped = CROP_TRANSFORMS["center_crop66"](img, 1)
        unrelated = make_image(52)
        queries = {"crop": segment_hashes(cropped),
                   "other": segment_hashes(unrelated)}
        refs = {"orig": segment_hashes(img)}
        result = segment_match_search(queries, refs, segment_threshold=64)
        self.assertEqual(len(result.matches), 2)
        decoded = []

        def q_provider(item_id):
            decoded.append(item_id)
            return {"crop": cropped, "other": unrelated}[item_id]

        kept = verify_segment_matches(
            result.matches, q_provider, lambda i: img, mad_threshold=20.0)
        self.assertEqual([v.match.query_id for v in kept], ["crop"])
        self.assertLessEqual(kept[0].region_mad, 20.0)
        # Providers are lazy + cached: each query decoded at most once.
        self.assertEqual(sorted(decoded), ["crop", "other"])

    def test_verify_validation_and_empty(self):
        with self.assertRaises(ValueError):
            verify_segment_matches((), lambda i: [], lambda i: [],
                                   mad_threshold=-1)
        self.assertEqual(
            verify_segment_matches((), lambda i: [], lambda i: []), ())
        with self.assertRaises(ValueError):
            segment_match_search({}, {}, segment_threshold=-1)
        empty = segment_match_search({}, {})
        self.assertEqual(empty.matches, ())
        self.assertEqual(empty.indexed_windows, 0)


class TestVerify(unittest.TestCase):
    """v0.10 stronger verification features."""

    def test_window_support_matches_brute_force(self):
        rng = random.Random(7)
        for _ in range(30):
            q = tuple(rng.getrandbits(64) for _ in range(35))
            r = tuple(rng.getrandbits(64) for _ in range(35))
            sup = window_support(q, r, threshold=20)
            dists = sorted(hamming(a, b) for a in q for b in r)
            self.assertEqual(sup.best, dists[0])
            self.assertEqual(sup.second_best, dists[1])
            self.assertEqual(sup.pairs_within,
                             sum(d <= 20 for d in dists))
            self.assertEqual(
                sup.query_windows_within,
                sum(any(hamming(a, b) <= 20 for b in r) for a in q))
            self.assertEqual(
                sup.reference_windows_within,
                sum(any(hamming(a, b) <= 20 for a in q) for b in r))

    def test_window_support_crop_beats_collision(self):
        img = make_image(61)
        cropped = CROP_TRANSFORMS["center_crop66"](img, 1)
        unrelated = make_image(62)
        sup_crop = window_support(segment_hashes(cropped),
                                  segment_hashes(img))
        sup_other = window_support(segment_hashes(unrelated),
                                   segment_hashes(img))
        self.assertLessEqual(sup_crop.best, 8)
        self.assertGreaterEqual(sup_crop.pairs_within, 1)
        self.assertGreater(sup_other.best, sup_crop.best)
        self.assertEqual(sup_other.pairs_within, 0)

    def test_window_support_validation(self):
        with self.assertRaises(ValueError):
            window_support((), (1,))
        with self.assertRaises(ValueError):
            window_support((1,), (2,), threshold=-1)
        single = window_support((0,), (0,))
        self.assertEqual((single.best, single.second_best), (0, 0))

    def test_gradient_mad_brightness_invariant(self):
        img = make_image(63)
        # No clipping at these levels for the smooth synthetic image
        # is not guaranteed, so allow a small residue; unrelated
        # images must be far larger.
        self.assertLess(region_gradient_mad(brightness(img, 20), 0,
                                            img, 0), 3.0)
        self.assertEqual(region_gradient_mad(img, 0, img, 0), 0.0)
        self.assertGreater(
            region_gradient_mad(make_image(64), 0, img, 0), 10.0)
        with self.assertRaises(ValueError):
            region_gradient_mad(img, 0, img, 0, size=2)
        with self.assertRaises(ValueError):
            region_gradient_mad(img, -1, img, 0)

    def test_color_mad_sees_what_luma_misses(self):
        # Same luma pattern, swapped colour layout: channel planes
        # permuted. Luma of (r,g,b) vs (b,g,r) differs unless r=b,
        # so build channels where luma is identical by construction:
        # gray base + red/blue offsets that cancel in luma weights
        # is fragile; instead compare colour MAD of a permuted copy
        # against itself and against the original ordering.
        base = make_image(65)
        inv = [[255.0 - v for v in row] for row in base]
        chans_a = (base, inv, base)
        chans_b = (inv, base, inv)  # every channel flipped
        self.assertEqual(region_color_mad(chans_a, 0, chans_a, 0), 0.0)
        self.assertGreater(region_color_mad(chans_a, 0, chans_b, 0),
                           20.0)
        # Per-channel brightness shift is normalized away.
        shifted = tuple(brightness(c, 15) for c in chans_a)
        self.assertLess(region_color_mad(shifted, 0, chans_a, 0), 5.0)
        with self.assertRaises(ValueError):
            region_color_mad((), 0, chans_a, 0)
        with self.assertRaises(ValueError):
            region_color_mad(chans_a, 0, chans_a[:2], 0)

    def test_embedding_properties(self):
        img = make_image(66)
        emb = region_embedding(img, 0)
        self.assertEqual(len(emb), 63)
        self.assertAlmostEqual(sum(v * v for v in emb), 1.0, places=9)
        self.assertEqual(region_embedding_distance(img, 0, img, 0), 0.0)
        # Brightness shift only moves DC, which is dropped (clipping
        # leaves a small residue).
        self.assertLess(
            region_embedding_distance(brightness(img, 20), 0, img, 0),
            0.05)
        self.assertGreater(
            region_embedding_distance(make_image(67), 0, img, 0), 0.3)
        self.assertEqual(len(region_embedding(img, 0, coeffs=4)), 15)
        # Flat window: zero embedding, distance rules.
        flat = [[128.0] * 32 for _ in range(32)]
        self.assertTrue(all(v == 0.0
                            for v in region_embedding(flat, 0)))
        self.assertEqual(region_embedding_distance(flat, 0, flat, 0),
                         0.0)
        self.assertEqual(region_embedding_distance(flat, 0, img, 0),
                         1.0)
        with self.assertRaises(ValueError):
            region_embedding(img, 0, coeffs=1)
        with self.assertRaises(ValueError):
            embedding_distance((1.0,), (1.0, 2.0))

    def test_embedding_signs_match_phash_bits(self):
        # The embedding keeps the coefficients pHash thresholds:
        # sign pattern vs median must reproduce the pHash bits.
        img = make_image(68)
        emb = region_embedding(img, 0)
        # DC dropped and L2-normalised: relative order preserved.
        coeffs = [0.0] + list(emb)  # DC placeholder, excluded below
        rest = sorted(coeffs[1:])
        median = rest[len(rest) // 2]
        bits = [c > median for c in coeffs[1:]]
        hash_bits = [(phash(img) >> (62 - i)) & 1 == 1
                     for i in range(63)]
        self.assertEqual(bits, hash_bits)

    def test_pair_features_bundle(self):
        img = make_image(69)
        cropped = CROP_TRANSFORMS["center_crop66"](img, 1)
        feats = pair_features(cropped, segment_hashes(cropped), 0,
                              img, segment_hashes(img), 2)
        self.assertEqual(feats.segment_distance, feats.support.best)
        self.assertLessEqual(feats.segment_distance, 8)
        self.assertTrue(feats.color_nmad != feats.color_nmad)  # NaN
        chans = (img, img, img)
        crop_chans = (cropped, cropped, cropped)
        feats_c = pair_features(cropped, segment_hashes(cropped), 0,
                                img, segment_hashes(img), 2,
                                query_channels=crop_chans,
                                reference_channels=chans)
        self.assertAlmostEqual(feats_c.color_nmad, feats_c.nmad16,
                               places=9)

    def test_cifar10_record_to_rgb(self):
        record = bytes([3]) + bytes([10]) * 1024 + bytes([20]) * 1024 \
            + bytes([30]) * 1024
        r, g, b = cifar10_record_to_rgb(record)
        self.assertEqual((r[0][0], g[0][0], b[0][0]), (10.0, 20.0, 30.0))
        self.assertEqual((len(r), len(r[0])), (32, 32))
        with self.assertRaises(ValueError):
            cifar10_record_to_rgb(b"short")


class TestColorEmbedding(unittest.TestCase):
    """v0.12: per-channel DCT colour embedding + opponent planes."""

    def _channels(self, seed=5):
        # three independent patterns, mid-range so gains do not clip
        planes = []
        for k in range(3):
            img = make_image(seed + k)
            planes.append([[40.0 + 0.7 * v for v in row] for row in img])
        return tuple(planes)

    def test_identical_and_gain_invariant(self):
        chans = self._channels()
        self.assertAlmostEqual(
            region_color_embedding_distance(chans, 0, chans, 0), 0.0,
            places=9)
        # per-channel gain (white balance) cancels exactly: each
        # channel embedding is normalised on its own, DC dropped
        gained = tuple([[v * gain for v in row] for row in chan]
                       for chan, gain in zip(chans, (1.4, 0.8, 1.1)))
        self.assertAlmostEqual(
            region_color_embedding_distance(chans, 0, gained, 0), 0.0,
            places=9)

    def test_channel_swap_is_far(self):
        chans = self._channels()
        swapped = (chans[2], chans[1], chans[0])
        self.assertGreater(
            region_color_embedding_distance(chans, 0, swapped, 0), 0.4)

    def test_sees_colour_luma_misses(self):
        # coloured copy with exactly the same luma plane
        base = make_image(9)
        # low-frequency half-plane: survives the 8x8 DCT block
        pattern = [[1 if x < 48 else -1 for x in range(96)]
                   for _ in range(96)]
        gray = (base, base, base)
        coloured = (
            [[base[y][x] + 100 * pattern[y][x] for x in range(96)]
             for y in range(96)],
            [[base[y][x] - 100 * 0.299 / 0.587 * pattern[y][x]
              for x in range(96)] for y in range(96)],
            base)
        self.assertAlmostEqual(
            region_embedding_distance(base, 0, base, 0), 0.0, places=9)
        self.assertGreater(
            region_color_embedding_distance(gray, 0, coloured, 0), 0.2)
        # opponent chroma planes are normalised on their own, so
        # the colour signal is not diluted by the shared structure
        self.assertGreater(
            region_color_embedding_distance(
                opponent_channels(gray), 0,
                opponent_channels(coloured), 0), 0.4)

    def test_grayscale_degrades_to_luma(self):
        a, b = make_image(3), make_image(4)
        self.assertAlmostEqual(
            region_color_embedding_distance((a, a, a), 0, (b, b, b), 0),
            region_embedding_distance(a, 0, b, 0), places=9)
        # opponent of a gray image: chroma planes are flat, so the
        # distance is the luma distance again
        self.assertAlmostEqual(
            region_color_embedding_distance(
                opponent_channels((a, a, a)), 0,
                opponent_channels((b, b, b)), 0),
            region_embedding_distance(a, 0, b, 0), places=9)

    def test_weights_and_validation(self):
        chans = self._channels()
        emb = color_embedding(chans, 0)
        self.assertEqual(len(emb), 3 * 63)
        # zero-weighting two channels leaves the third one's geometry
        only_r = region_color_embedding_distance(
            chans, 0, self._channels(20), 0, weights=(1.0, 0.0, 0.0))
        self.assertAlmostEqual(
            only_r,
            region_embedding_distance(chans[0], 0,
                                      self._channels(20)[0], 0),
            places=9)
        with self.assertRaises(ValueError):
            color_embedding((), 0)
        with self.assertRaises(ValueError):
            color_embedding(chans, 0, weights=(1.0, 1.0))
        with self.assertRaises(ValueError):
            color_embedding(chans, 0, weights=(0.0, 0.0, 0.0))
        with self.assertRaises(ValueError):
            region_color_embedding_distance(chans, 0, chans[:2], 0)
        with self.assertRaises(ValueError):
            opponent_channels(chans[:2])

    def test_load_rgb_pnm(self):
        with tempfile.TemporaryDirectory() as root:
            ppm = os.path.join(root, "c.ppm")
            with open(ppm, "wb") as fh:
                fh.write(b"P6\n2 1\n255\n")
                fh.write(bytes([255, 0, 0, 0, 0, 255]))
            r, g, b = load_rgb(ppm)
            self.assertEqual((r[0], g[0], b[0]),
                             ([255.0, 0.0], [0.0, 0.0], [0.0, 255.0]))
            pgm = os.path.join(root, "g.pgm")
            write_pgm([[10.0, 200.0]], pgm)
            r, g, b = load_rgb(pgm)
            self.assertEqual(r, g)
            self.assertEqual(g, b)
            self.assertEqual(load_grayscale(pgm), r)

    def test_pair_features_colour_fields(self):
        chans = self._channels()
        gray = chans[1]
        segs = segment_hashes(gray)
        feats = pair_features(gray, segs, 0, gray, segs, 0)
        self.assertNotEqual(feats.color_embedding_distance,
                            feats.color_embedding_distance)  # nan
        feats = pair_features(gray, segs, 0, gray, segs, 0,
                              query_channels=chans,
                              reference_channels=chans)
        self.assertAlmostEqual(feats.color_embedding_distance, 0.0,
                               places=9)
        self.assertAlmostEqual(feats.opponent_embedding_distance, 0.0,
                               places=9)


class TestScanVerification(unittest.TestCase):
    """v0.11: embedding/nMAD verification filter inside scan + CLI."""

    def _dataset(self, root):
        for split in ("train", "test"):
            os.makedirs(os.path.join(root, split))
        base = make_image(71)
        write_pgm(base, os.path.join(root, "train", "a.pgm"))
        # exact copy leaked into test: embedding distance 0, nMAD 0
        write_pgm(base, os.path.join(root, "test", "a_copy.pgm"))
        # crop of the same image: segment candidate, embedding > 0
        write_pgm(crop_frac(base, .11, .11, .89, .89),
                  os.path.join(root, "test", "a_crop.pgm"))
        write_pgm(make_image(72), os.path.join(root, "train", "b.pgm"))

    def test_no_filter_keeps_all_candidates(self):
        with tempfile.TemporaryDirectory() as root:
            self._dataset(root)
            report = scan(root, method="segment", threshold=8)
            self.assertFalse(report.verification_enabled)
            self.assertEqual(report.rejected_pairs, [])
            self.assertEqual(report.candidates_before_verify,
                             len(report.pairs))
            self.assertIsNone(report.to_dict()["verification_filter"])

    def test_strict_embedding_keeps_exact_rejects_crop(self):
        with tempfile.TemporaryDirectory() as root:
            self._dataset(root)
            report = scan(root, method="segment", threshold=8,
                          verify_embedding_max=0.0)
            kept = {frozenset((a, b)) for a, b, _ in report.pairs}
            self.assertIn(frozenset(("train/a.pgm", "test/a_copy.pgm")),
                          kept)
            rejected = {frozenset((a, b))
                        for a, b, _ in report.rejected_pairs}
            self.assertIn(frozenset(("train/a.pgm", "test/a_crop.pgm")),
                          rejected)
            # leakage/clusters only count kept pairs
            self.assertTrue(all("a_crop" not in a + b
                                for a, b, _ in report.leakage))
            self.assertTrue(all("a_crop" not in path
                                for cluster in report.clusters
                                for path in cluster))
            self.assertEqual(report.candidates_before_verify,
                             len(report.pairs) + len(report.rejected_pairs))

    def test_loose_thresholds_keep_crop_and_report_features(self):
        with tempfile.TemporaryDirectory() as root:
            self._dataset(root)
            report = scan(root, method="segment", threshold=8,
                          verify_embedding_max=0.072, verify_nmad_max=15.0)
            crop_pairs = [v for (a, b), v in report.verification.items()
                          if "a_crop" in a + b and "train/a" in a + b]
            self.assertTrue(crop_pairs)
            v = crop_pairs[0]
            self.assertTrue(v["kept"])
            self.assertGreater(v["embedding_distance"], 0.0)
            self.assertLessEqual(v["embedding_distance"], 0.072)
            self.assertIn("window_a", v)
            d = report.to_dict()
            self.assertEqual(
                d["verification_filter"]["candidates_before_verify"],
                report.candidates_before_verify)
            self.assertIn("verification filter", report.to_markdown())

    def test_nmad_only_filter(self):
        with tempfile.TemporaryDirectory() as root:
            self._dataset(root)
            report = scan(root, method="segment", threshold=8,
                          verify_nmad_max=0.0)
            kept = {frozenset((a, b)) for a, b, _ in report.pairs}
            self.assertIn(frozenset(("train/a.pgm", "test/a_copy.pgm")),
                          kept)
            self.assertTrue(report.rejected_pairs)

    def test_verify_requires_segment_method(self):
        with tempfile.TemporaryDirectory() as root:
            self._dataset(root)
            with self.assertRaises(ValueError):
                scan(root, method="phash", verify_embedding_max=0.1)
            with self.assertRaises(ValueError):
                scan(root, method="segment", verify_embedding_max=3.0)
            with self.assertRaises(ValueError):
                scan(root, method="segment", verify_nmad_max=-1.0)

    def test_cli_verify_flags(self):
        with tempfile.TemporaryDirectory() as root:
            self._dataset(root)
            out = os.path.join(root, "report.json")
            code = cli_main(["scan", root, "--method", "segment",
                             "--verify-embedding", "0.072",
                             "--verify-nmad", "15",
                             "--format", "json", "--output", out])
            self.assertEqual(code, 0)
            with open(out, encoding="utf-8") as fh:
                d = json.load(fh)
            self.assertIsNotNone(d["verification_filter"])
            self.assertEqual(d["verification_filter"]["embedding_max"],
                             0.072)
            with self.assertRaises(SystemExit):
                cli_main(["scan", root, "--method", "phash",
                          "--verify-embedding", "0.1"])

    def _write_ppm(self, channels, path):
        h, w = len(channels[0]), len(channels[0][0])
        with open(path, "wb") as fh:
            fh.write(f"P6\n{w} {h}\n255\n".encode("ascii"))
            fh.write(bytes(
                int(round(min(255.0, max(0.0, channels[c][y][x]))))
                for y in range(h) for x in range(w) for c in range(3)))

    def test_colour_embedding_filter(self):
        # G carries the structure (luma-dominant); R/B are quiet
        # patterns, so an R/B swap stays a segment candidate while
        # the colour embedding sees it clearly. A white-balance copy
        # (per-channel gain) must pass a strict colour threshold.
        green = make_image(81)
        quiet_r = [[128.0 + 0.25 * (v - 128.0) for v in row]
                   for row in make_image(82)]
        quiet_b = [[128.0 + 0.25 * (v - 128.0) for v in row]
                   for row in make_image(83)]
        base = (quiet_r, green, quiet_b)
        with tempfile.TemporaryDirectory() as root:
            for split in ("train", "test"):
                os.makedirs(os.path.join(root, split))
            self._write_ppm(base, os.path.join(root, "train", "c.ppm"))
            gained = tuple([[v * gain for v in row] for row in chan]
                           for chan, gain in zip(base, (0.85, 1.0, 1.15)))
            self._write_ppm(gained,
                            os.path.join(root, "test", "c_wb.ppm"))
            self._write_ppm((quiet_b, green, quiet_r),
                            os.path.join(root, "test", "c_swap.ppm"))
            report = scan(root, method="segment", threshold=8,
                          verify_color_embedding_max=0.05)
            kept = {frozenset((a, b)) for a, b, _ in report.pairs}
            rejected = {frozenset((a, b))
                        for a, b, _ in report.rejected_pairs}
            self.assertIn(frozenset(("train/c.ppm", "test/c_wb.ppm")),
                          kept)
            self.assertIn(frozenset(("train/c.ppm", "test/c_swap.ppm")),
                          rejected)
            d = report.to_dict()
            self.assertEqual(
                d["verification_filter"]["color_embedding_max"], 0.05)
            swap = [v for (a, b), v in report.verification.items()
                    if "c_swap" in a + b and "train/c" in a + b][0]
            self.assertGreater(swap["color_embedding_distance"], 0.05)
            self.assertIn("Embedding màu", report.to_markdown())
            with self.assertRaises(ValueError):
                scan(root, method="phash",
                     verify_color_embedding_max=0.1)
            with self.assertRaises(ValueError):
                scan(root, method="segment",
                     verify_color_embedding_max=3.0)
            out = os.path.join(root, "report.json")
            code = cli_main(["scan", root, "--method", "segment",
                             "--verify-color-embedding", "0.05",
                             "--format", "json", "--output", out])
            self.assertEqual(code, 0)
            # opponent embedding: same verdicts on this dataset, and
            # its distance is reported per pair
            report = scan(root, method="segment", threshold=8,
                          verify_opponent_embedding_max=0.05)
            kept = {frozenset((a, b)) for a, b, _ in report.pairs}
            rejected = {frozenset((a, b))
                        for a, b, _ in report.rejected_pairs}
            self.assertIn(frozenset(("train/c.ppm", "test/c_wb.ppm")),
                          kept)
            self.assertIn(frozenset(("train/c.ppm", "test/c_swap.ppm")),
                          rejected)
            swap = [v for (a, b), v in report.verification.items()
                    if "c_swap" in a + b and "train/c" in a + b][0]
            self.assertGreater(swap["opponent_embedding_distance"],
                               0.05)
            self.assertEqual(
                report.to_dict()["verification_filter"]
                ["opponent_embedding_max"], 0.05)
            with self.assertRaises(ValueError):
                scan(root, method="segment",
                     verify_opponent_embedding_max=-0.1)


class TestCoeffsTradeoff(unittest.TestCase):
    """v0.13: verify_coeffs, cheap 4x4 colour fields, fast opponent."""

    def _colour(self, seed):
        base = make_image(seed)
        tint = make_image(seed + 7000)
        r = [[min(255.0, 0.75 * base[y][x] + 0.45 * tint[y][x])
              for x in range(96)] for y in range(96)]
        return (r, base, make_image(seed + 9000))

    def test_fast_opponent_matches_slow_route(self):
        a, b = self._colour(41), self._colour(42)
        for coeffs in (2, 4, 8):
            fast = region_opponent_embedding_distance(
                a, 3, b, 5, coeffs=coeffs)
            slow = region_color_embedding_distance(
                opponent_channels(a), 3, opponent_channels(b), 5,
                coeffs=coeffs)
            self.assertAlmostEqual(fast, slow, places=9)

    def test_fast_opponent_rejects_bad_input(self):
        a = self._colour(43)
        with self.assertRaises(ValueError):
            region_opponent_embedding_distance(a[:2], 0, a, 0)
        with self.assertRaises(ValueError):
            region_opponent_embedding_distance(a, 0, a, 0, coeffs=1)
        with self.assertRaises(ValueError):
            region_opponent_embedding_distance(a, 99, a, 0)

    def test_pair_features_cheap_colour_fields(self):
        a, b = self._colour(44), self._colour(45)
        feats = pair_features(a[1], segment_hashes(a[1]), 0,
                              b[1], segment_hashes(b[1]), 0,
                              query_channels=a, reference_channels=b)
        self.assertAlmostEqual(
            feats.color_embedding4_distance,
            region_color_embedding_distance(a, 0, b, 0, coeffs=4),
            places=12)
        self.assertAlmostEqual(
            feats.opponent_embedding4_distance,
            region_opponent_embedding_distance(a, 0, b, 0, coeffs=4),
            places=12)
        bare = pair_features(a[1], segment_hashes(a[1]), 0,
                             b[1], segment_hashes(b[1]), 0)
        self.assertTrue(bare.color_embedding4_distance !=
                        bare.color_embedding4_distance)  # NaN

    def test_scan_verify_coeffs(self):
        with tempfile.TemporaryDirectory() as root:
            os.makedirs(os.path.join(root, "train"))
            os.makedirs(os.path.join(root, "test"))
            img = make_image(51)
            write_pgm(img, os.path.join(root, "train", "a.pgm"))
            write_pgm(crop_frac(img, .11, .11, .89, .89),
                      os.path.join(root, "test", "a_crop.pgm"))
            report = scan(root, method="segment", threshold=8,
                          verify_embedding_max=0.5, verify_coeffs=4)
            self.assertEqual(report.verify_coeffs, 4)
            self.assertEqual(
                report.to_dict()["verification_filter"]["coeffs"], 4)
            self.assertIn("4×4", report.to_markdown())
            for bad in (1, 33, 4.5, True):
                with self.assertRaises(ValueError):
                    scan(root, method="segment", verify_coeffs=bad)
            out = os.path.join(root, "r.json")
            code = cli_main(["scan", root, "--method", "segment",
                             "--verify-embedding", "0.5",
                             "--verify-coeffs", "4",
                             "--format", "json", "--output", out])
            self.assertEqual(code, 0)
            with open(out, encoding="utf-8") as fh:
                self.assertEqual(
                    json.load(fh)["verification_filter"]["coeffs"], 4)
            with self.assertRaises(SystemExit):
                cli_main(["scan", root, "--method", "segment",
                          "--verify-coeffs", "99"])


class TestEmbeddingResizeSize(unittest.TestCase):
    """v0.14: size= resize for small-coeffs verification."""

    def _colour(self, seed):
        base = make_image(seed)
        tint = make_image(seed + 7000)
        r = [[min(255.0, 0.75 * base[y][x] + 0.45 * tint[y][x])
              for x in range(96)] for y in range(96)]
        return (r, base, make_image(seed + 9000))

    def test_default_size_unchanged_and_small_size_shape(self):
        img = make_image(61)
        self.assertEqual(region_embedding(img, 0, coeffs=4),
                         region_embedding(img, 0, coeffs=4, size=32))
        small = region_embedding(img, 0, coeffs=4, size=16)
        self.assertEqual(len(small), 15)
        self.assertAlmostEqual(
            sum(v * v for v in small), 1.0, places=9)
        # Same image, same window: distance 0 at any size; a crop of
        # itself stays much closer than an unrelated image.
        crop = crop_frac(img, .11, .11, .89, .89)
        other = make_image(62)
        for size in (16, 24, 32):
            self.assertEqual(region_embedding_distance(
                img, 0, img, 0, coeffs=4, size=size), 0.0)
            self.assertLess(
                region_embedding_distance(img, 0, crop, 0,
                                          coeffs=4, size=size),
                region_embedding_distance(img, 0, other, 0,
                                          coeffs=4, size=size))

    def test_colour_and_opponent_small_size(self):
        a, b = self._colour(63), self._colour(64)
        for size in (16, 32):
            fast = region_opponent_embedding_distance(
                a, 3, b, 5, coeffs=4, size=size)
            slow = region_color_embedding_distance(
                opponent_channels(a), 3, opponent_channels(b), 5,
                coeffs=4, size=size)
            self.assertAlmostEqual(fast, slow, places=9)
            self.assertEqual(len(color_embedding(
                a, 0, coeffs=4, size=size)), 45)
            # Per-channel gain still cancels at size 16.
            gained = tuple([[v * g for v in row] for row in chan]
                           for chan, g in zip(a, (1.25, 1.0, 0.75)))
            self.assertAlmostEqual(
                region_color_embedding_distance(
                    a, 0, gained, 0, coeffs=4, size=size),
                0.0, places=9)

    def test_scan_verify_size(self):
        with tempfile.TemporaryDirectory() as root:
            os.makedirs(os.path.join(root, "train"))
            os.makedirs(os.path.join(root, "test"))
            img = make_image(67)
            write_pgm(img, os.path.join(root, "train", "a.pgm"))
            write_pgm(crop_frac(img, .11, .11, .89, .89),
                      os.path.join(root, "test", "a_crop.pgm"))
            report = scan(root, method="segment", threshold=8,
                          verify_embedding_max=0.5, verify_coeffs=4,
                          verify_size=16)
            self.assertEqual(report.verify_size, 16)
            self.assertEqual(
                report.to_dict()["verification_filter"]["size"], 16)
            self.assertIn("16×16", report.to_markdown())
            for bad in (3, 65, 16.5, True):
                with self.assertRaises(ValueError):
                    scan(root, method="segment", verify_coeffs=4,
                         verify_size=bad)
            out = os.path.join(root, "r.json")
            code = cli_main(["scan", root, "--method", "segment",
                             "--verify-embedding", "0.5",
                             "--verify-coeffs", "4",
                             "--verify-size", "16",
                             "--format", "json", "--output", out])
            self.assertEqual(code, 0)
            with open(out, encoding="utf-8") as fh:
                self.assertEqual(
                    json.load(fh)["verification_filter"]["size"], 16)
            with self.assertRaises(SystemExit):
                cli_main(["scan", root, "--method", "segment",
                          "--verify-coeffs", "8", "--verify-size", "4"])

    def test_bad_coeffs_size_rejected(self):
        img = make_image(65)
        a = self._colour(66)
        for coeffs, size in ((8, 4), (4, 3), (4, 65), (1, 16)):
            with self.assertRaises(ValueError):
                region_embedding(img, 0, coeffs=coeffs, size=size)
            with self.assertRaises(ValueError):
                region_opponent_embedding_distance(
                    a, 0, a, 0, coeffs=coeffs, size=size)
            with self.assertRaises(ValueError):
                color_embedding(a, 0, coeffs=coeffs, size=size)


class TestReviewQueue(unittest.TestCase):
    """v0.15: manual-review queue export with winning-window crops."""

    def _dataset(self, root):
        os.makedirs(os.path.join(root, "train"))
        os.makedirs(os.path.join(root, "test"))
        img = make_image(71)
        write_pgm(img, os.path.join(root, "train", "a.pgm"))
        # Planted leakage: centre crop of the train image in test.
        write_pgm(crop_frac(img, .11, .11, .89, .89),
                  os.path.join(root, "test", "a_crop.pgm"))
        # Same-split duplicate inside train.
        other = make_image(72)
        write_pgm(other, os.path.join(root, "train", "b.pgm"))
        write_pgm(brightness(other, 15),
                  os.path.join(root, "train", "b_bright.pgm"))
        write_pgm(make_image(73), os.path.join(root, "test", "c.pgm"))
        return scan(root, method="segment", threshold=8)

    def test_risk_order_leakage_first_and_export_files(self):
        with tempfile.TemporaryDirectory() as root:
            report = self._dataset(root)
            queue = build_review_queue(report)
            self.assertTrue(queue)
            self.assertTrue(queue[0]["leakage"])
            self.assertEqual(queue[0]["rank"], 1)
            # Every kept pair appears exactly once.
            self.assertEqual(len(queue), len(report.pairs))
            out = os.path.join(root, "review")
            items = export_review_queue(report, out)
            for name in ("index.html", "review.csv", "review.json"):
                self.assertTrue(os.path.exists(os.path.join(out, name)),
                                name)
            with open(os.path.join(out, "review.json"),
                      encoding="utf-8") as fh:
                data = json.load(fh)
            self.assertEqual(len(data["items"]), len(items))
            with open(os.path.join(out, "review.csv"),
                      encoding="utf-8", newline="") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(len(rows), len(items))
            self.assertIn("decision", rows[0])
            self.assertEqual(rows[0]["decision"], "")
            # Crops are real BMPs no larger than the 192 box.
            for item in items:
                for side in ("a", "b"):
                    path = os.path.join(out, item[f"crop_{side}"])
                    with open(path, "rb") as fh:
                        head = fh.read(26)
                    self.assertEqual(head[:2], b"BM")
                    w, h = struct.unpack("<ii", head[18:26])
                    self.assertLessEqual(max(w, h), 192)
                    self.assertGreater(min(w, h), 0)
            with open(os.path.join(out, "index.html"),
                      encoding="utf-8") as fh:
                page = fh.read()
            self.assertIn("LEAKAGE", page)
            self.assertIn("crops/0001_a.bmp", page)

    def test_uncertainty_order_and_rejected_opt_in(self):
        with tempfile.TemporaryDirectory() as root:
            self._dataset(root)
            # A verification cut-off tight enough to reject candidates.
            report = scan(root, method="segment", threshold=8,
                          verify_embedding_max=0.0)
            kept_only = build_review_queue(report)
            self.assertTrue(all(i["status"] == "kept"
                                for i in kept_only))
            with_rejected = build_review_queue(
                report, include_rejected=True, order="uncertainty")
            self.assertEqual(len(with_rejected),
                             len(report.pairs)
                             + len(report.rejected_pairs))
            uncertainties = [i["uncertainty"] for i in with_rejected]
            self.assertEqual(uncertainties,
                             sorted(uncertainties, reverse=True))
            limited = build_review_queue(report, include_rejected=True,
                                         limit=1)
            self.assertEqual(len(limited), 1)
            for bad in ({"order": "random"}, {"limit": 0},
                        {"limit": True}):
                with self.assertRaises(ValueError):
                    build_review_queue(report, **bad)
            with self.assertRaises(ValueError):
                export_review_queue(report, os.path.join(root, "x"),
                                    crop_box=4)

    def test_missing_crop_keeps_pair_and_cli(self):
        with tempfile.TemporaryDirectory() as root:
            report = self._dataset(root)
            # Delete a paired image after scanning: export must keep
            # the pair and record crop_error instead of hiding it.
            victim = report.pairs[0][0]
            os.remove(os.path.join(root, victim))
            out = os.path.join(root, "review")
            items = export_review_queue(report, out)
            self.assertEqual(len(items), len(report.pairs))
            self.assertTrue(any("crop_error" in i for i in items))
            with open(os.path.join(out, "index.html"),
                      encoding="utf-8") as fh:
                self.assertIn("unavailable", fh.read())
        with tempfile.TemporaryDirectory() as root:
            self._dataset(root)
            out = os.path.join(root, "review")
            code = cli_main(["scan", root, "--method", "segment",
                             "--review-dir", out,
                             "--review-order", "uncertainty",
                             "--review-limit", "2",
                             "--output", os.path.join(root, "r.md")])
            self.assertEqual(code, 0)
            with open(os.path.join(out, "review.json"),
                      encoding="utf-8") as fh:
                self.assertLessEqual(len(json.load(fh)["items"]), 2)
            with self.assertRaises(SystemExit):
                cli_main(["scan", root, "--review-limit", "0"])


class TestRrfDefaultOrder(unittest.TestCase):
    """v0.22: RRF fusion is the default review-queue order."""

    def _report(self, root, **kwargs):
        os.makedirs(os.path.join(root, "train"))
        os.makedirs(os.path.join(root, "test"))
        img = make_image(71)
        write_pgm(img, os.path.join(root, "train", "a.pgm"))
        write_pgm(crop_frac(img, .11, .11, .89, .89),
                  os.path.join(root, "test", "a_crop.pgm"))
        other = make_image(72)
        write_pgm(other, os.path.join(root, "train", "b.pgm"))
        write_pgm(brightness(other, 15),
                  os.path.join(root, "train", "b_bright.pgm"))
        write_pgm(make_image(73), os.path.join(root, "test", "c.pgm"))
        return scan(root, method="segment", threshold=8, **kwargs)

    def test_default_order_is_rrf_with_recorded_signals(self):
        with tempfile.TemporaryDirectory() as root:
            report = self._report(root)
            queue = build_review_queue(report)
            self.assertTrue(queue)
            self.assertTrue(queue[0]["leakage"])
            # No verification ran: only distance + priority signals,
            # nothing imputed for the missing measurements.
            self.assertEqual(queue[0]["fusion_signals"], ["distance"])
            # Hard groups: leakage first even though the same-split
            # brightness duplicate has the smaller distance.
            groups = [(0 if i["status"] == "kept" and i["cross_split"]
                       else 1 if i["status"] == "kept"
                       else 2 if i["cross_split"] else 3)
                      for i in queue]
            self.assertEqual(groups, sorted(groups))
            explicit = build_review_queue(report, order="rrf")
            self.assertEqual([(i["a"], i["b"]) for i in queue],
                             [(i["a"], i["b"]) for i in explicit])

    def test_verification_signals_join_fusion_when_present(self):
        with tempfile.TemporaryDirectory() as root:
            report = self._report(root, verify_embedding_max=2.0,
                                  verify_nmad_max=1e9)
            queue = build_review_queue(report, include_rejected=True)
            self.assertEqual(
                queue[0]["fusion_signals"],
                ["distance", "embedding_distance", "nmad16"])
            out = os.path.join(root, "review")
            export_review_queue(report, out, include_rejected=True)
            with open(os.path.join(out, "review.json"),
                      encoding="utf-8") as fh:
                data = json.load(fh)
            self.assertEqual(data["order"], "rrf")
            self.assertIn("fusion_score", data["items"][0])
            with open(os.path.join(out, "review.csv"),
                      encoding="utf-8", newline="") as fh:
                rows = list(csv.DictReader(fh))
            self.assertIn("fusion_score", rows[0])
            self.assertNotEqual(rows[0]["fusion_score"], "")

    def test_cli_default_review_order_is_rrf(self):
        with tempfile.TemporaryDirectory() as root:
            self._report(root)
            out = os.path.join(root, "review")
            code = cli_main(["scan", root, "--method", "segment",
                             "--review-dir", out,
                             "--output", os.path.join(root, "r.md")])
            self.assertEqual(code, 0)
            with open(os.path.join(out, "review.json"),
                      encoding="utf-8") as fh:
                self.assertEqual(json.load(fh)["order"], "rrf")


class TestVerdictCalibration(unittest.TestCase):
    """v0.16: read review verdicts back, calibrate thresholds."""

    def _items(self):
        def item(a, status, distance, emb, decision):
            return {"a": a, "b": a + "_b", "status": status,
                    "distance": distance, "embedding_distance": emb,
                    "nmad16": None, "decision": decision}
        return [
            item("p1", "kept", 0, 0.01, "duplicate"),
            item("p2", "kept", 2, 0.03, "duplicate"),
            item("p3", "kept", 4, 0.05, "duplicate"),
            item("p4", "rejected", 4, 0.09, "duplicate"),
            item("n1", "kept", 6, 0.04, "not_duplicate"),
            item("n2", "rejected", 8, 0.12, "not_duplicate"),
            item("n3", "rejected", 8, 0.20, "not_duplicate"),
            item("u1", "kept", 2, 0.02, "unsure"),
            item("u2", "kept", 2, 0.02, ""),
        ]

    def test_normalize_decision_aliases_and_typo(self):
        self.assertEqual(normalize_decision(" Duplicate "), "duplicate")
        self.assertEqual(normalize_decision("trùng"), "duplicate")
        self.assertEqual(normalize_decision("không trùng"),
                         "not_duplicate")
        self.assertEqual(normalize_decision("?"), "unsure")
        self.assertEqual(normalize_decision(""), "")
        with self.assertRaises(ValueError):
            normalize_decision("duplicat")

    def test_calibrate_confusion_auc_and_cutoffs(self):
        result = calibrate_thresholds(
            self._items(), current={"embedding_distance": 0.072})
        self.assertEqual((result["labelled"], result["duplicate"],
                          result["not_duplicate"], result["unsure"],
                          result["unlabelled"]), (7, 4, 3, 1, 1))
        conf = result["filter_confusion"]
        self.assertEqual((conf["kept_duplicate"],
                          conf["kept_not_duplicate"],
                          conf["rejected_duplicate"],
                          conf["rejected_not_duplicate"]), (3, 1, 1, 2))
        self.assertEqual(conf["precision"], 0.75)
        self.assertEqual(conf["recall"], 0.75)
        emb = result["signals"]["embedding_distance"]
        # pos .01/.03/.05/.09 vs neg .04/.12/.20 -> 10/12 wins.
        self.assertAlmostEqual(emb["auc"], 10 / 12, places=3)
        self.assertEqual(emb["current"]["recall"], 0.75)
        self.assertEqual(emb["at_recall"]["1.00"]["threshold"], 0.09)
        self.assertEqual(emb["at_recall"]["1.00"]["precision"], 0.8)
        self.assertIn("distance", result["signals"])
        self.assertNotIn("nmad16", result["signals"])
        self.assertTrue(any("minority class" in w
                            for w in result["warnings"]))

    def test_biased_label_warnings(self):
        kept_only = [i for i in self._items()
                     if i["status"] == "kept"
                     and i["decision"] == "duplicate"]
        result = calibrate_thresholds(kept_only)
        self.assertEqual(result["signals"], {})
        self.assertTrue(any("single-class" in w
                            for w in result["warnings"]))
        self.assertTrue(any("kept pairs only" in w
                            for w in result["warnings"]))

    def test_load_csv_roundtrip_and_errors(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "review.csv")
            with open(path, "w", encoding="utf-8", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=[
                    "rank", "status", "a", "b", "distance",
                    "embedding_distance", "color_embedding_distance",
                    "decision", "notes"])
                writer.writeheader()
                writer.writerow({"rank": 1, "status": "kept",
                                 "a": "train/a.pgm", "b": "test/a.pgm",
                                 "distance": 2,
                                 "embedding_distance": 0.03,
                                 "color_embedding_distance": 0.02,
                                 "decision": "duplicate", "notes": ""})
                writer.writerow({"rank": 2, "status": "rejected",
                                 "a": "train/b.pgm", "b": "test/c.pgm",
                                 "distance": 8,
                                 "embedding_distance": 0.4,
                                 "color_embedding_distance": "",
                                 "decision": "no", "notes": "khác"})
            items = load_review_verdicts(path)
            self.assertEqual(items[0]["color_embedding_distance"], 0.02)
            self.assertIsNone(items[1]["color_embedding_distance"])
            self.assertEqual(items[1]["decision"], "not_duplicate")
            # Duplicate pair rows and typos are errors, not labels.
            with open(path, "a", encoding="utf-8", newline="") as fh:
                fh.write("3,kept,train/a.pgm,test/a.pgm,2,0.03,,"
                         "duplicate,\n")
            with self.assertRaises(ValueError):
                load_review_verdicts(path)
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "review.json")
            with open(path, "w", encoding="utf-8") as fh:
                json.dump({"items": [
                    {"a": "x", "b": "y", "status": "kept",
                     "distance": 0, "decision": "unsure",
                     "verification": {"embedding_distance": 0.01,
                                      "nmad16": 3.5}}]}, fh)
            items = load_review_verdicts(path)
            self.assertEqual(items[0]["nmad16"], 3.5)
            self.assertEqual(items[0]["decision"], "unsure")

    def test_cli_review_calibrate(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "review.csv")
            rows = self._items()
            with open(path, "w", encoding="utf-8", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=[
                    "status", "a", "b", "distance",
                    "embedding_distance", "decision"])
                writer.writeheader()
                for r in rows:
                    writer.writerow({k: r[k] for k in writer.fieldnames})
            out = os.path.join(root, "cal.md")
            code = cli_main(["review-calibrate", path,
                             "--current-embedding", "0.072",
                             "--output", out])
            self.assertEqual(code, 0)
            with open(out, encoding="utf-8") as fh:
                text = fh.read()
            self.assertIn("--verify-embedding", text)
            self.assertIn("precision 0.75", text)
            # No labels at all -> exit 1, still prints the report.
            for r in rows:
                r["decision"] = ""
            with open(path, "w", encoding="utf-8", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=[
                    "status", "a", "b", "distance",
                    "embedding_distance", "decision"])
                writer.writeheader()
                for r in rows:
                    writer.writerow({k: r[k] for k in writer.fieldnames})
            self.assertEqual(
                cli_main(["review-calibrate", path,
                          "--format", "json",
                          "--output", os.path.join(root, "c.json")]), 1)


class CleanupPlanTest(unittest.TestCase):
    def _item(self, a, b, decision="", status="kept"):
        return {"a": a, "b": b, "decision": decision, "status": status,
                "cross_split": a.split("/")[0] != b.split("/")[0]}

    def test_cross_split_keeps_train_removes_test(self):
        plan = build_cleanup_plan([
            self._item("test/a.pgm", "train/a.pgm", "duplicate")])
        acts = {r["path"]: r["action"] for r in plan["actions"]}
        self.assertEqual(acts, {"train/a.pgm": "keep",
                                "test/a.pgm": "remove"})
        self.assertEqual(plan["summary"]["cross_split_components"], 1)

    def test_transitive_chain_one_representative(self):
        plan = build_cleanup_plan([
            self._item("train/a.pgm", "train/b.pgm", "duplicate"),
            self._item("train/b.pgm", "test/c.pgm", "duplicate")])
        self.assertEqual(plan["summary"]["components"], 1)
        self.assertEqual(plan["summary"]["keep"], 1)
        self.assertEqual(plan["summary"]["remove"], 2)
        # b has degree 2 and is in train: representative.
        rep = plan["components"][0]["representative"]
        self.assertEqual(rep, "train/b.pgm")

    def test_conflict_demotes_component_to_review(self):
        plan = build_cleanup_plan([
            self._item("train/a.pgm", "train/b.pgm", "duplicate"),
            self._item("train/b.pgm", "train/c.pgm", "duplicate"),
            self._item("train/a.pgm", "train/c.pgm", "not_duplicate")])
        self.assertEqual(plan["summary"]["conflict_components"], 1)
        self.assertEqual(plan["summary"]["remove"], 0)
        self.assertEqual(plan["summary"]["review_files"], 3)

    def test_unlabelled_kept_only_with_include_kept(self):
        items = [self._item("train/a.pgm", "test/a.pgm"),
                 self._item("train/b.pgm", "test/b.pgm", "unsure")]
        plan = build_cleanup_plan(items)
        self.assertEqual(plan["summary"]["remove"], 0)
        self.assertEqual(plan["summary"]["review_pairs"], 2)
        plan2 = build_cleanup_plan(items, include_kept=True)
        self.assertEqual(plan2["summary"]["remove"], 1)
        self.assertEqual(plan2["summary"]["remove_unconfirmed"], 1)
        self.assertEqual(plan2["summary"]["remove_confirmed"], 0)

    def test_export_remove_txt_confirmed_only_by_default(self):
        items = [self._item("train/a.pgm", "test/a.pgm", "duplicate"),
                 self._item("train/b.pgm", "test/b.pgm")]
        plan = build_cleanup_plan(items, include_kept=True)
        with tempfile.TemporaryDirectory() as root:
            paths = export_cleanup_plan(plan, root)
            with open(paths["remove.txt"], encoding="utf-8") as fh:
                self.assertEqual(fh.read(), "test/a.pgm\n")
            paths = export_cleanup_plan(plan, root,
                                        include_unconfirmed=True)
            with open(paths["remove.txt"], encoding="utf-8") as fh:
                self.assertEqual(sorted(fh.read().splitlines()),
                                 ["test/a.pgm", "test/b.pgm"])
            with open(paths["cleanup.json"], encoding="utf-8") as fh:
                self.assertEqual(json.load(fh)["summary"]["remove"], 2)

    def test_cli_cleanup_plan(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "review.csv")
            with open(path, "w", encoding="utf-8", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=[
                    "status", "a", "split_a", "b", "split_b",
                    "cross_split", "decision"])
                writer.writeheader()
                writer.writerow({"status": "kept", "a": "train/a.pgm",
                                 "split_a": "train", "b": "test/a.pgm",
                                 "split_b": "test", "cross_split": "True",
                                 "decision": "duplicate"})
            out = os.path.join(root, "plan")
            self.assertEqual(
                cli_main(["cleanup-plan", path, "--out-dir", out]), 0)
            with open(os.path.join(out, "remove.txt"),
                      encoding="utf-8") as fh:
                self.assertEqual(fh.read(), "test/a.pgm\n")

    def test_summary_largest_component(self):
        plan = build_cleanup_plan([
            self._item("train/a.pgm", "train/b.pgm", "duplicate"),
            self._item("train/b.pgm", "test/c.pgm", "duplicate"),
            self._item("train/x.pgm", "test/y.pgm", "duplicate")])
        self.assertEqual(plan["summary"]["largest_component"], 3)
        self.assertEqual(plan["summary"]["files_in_components"], 5)
        # Representative is train/b (degree 2), so train/a and
        # test/c are removed, plus test/y from the second pair.
        self.assertEqual(actions_by_split(plan, "remove"),
                         {"train": 1, "test": 2})
        empty = build_cleanup_plan([])
        self.assertEqual(empty["summary"]["largest_component"], 0)

    def test_sweep_radius_filters_by_distance(self):
        items = [dict(self._item("train/a.pgm", "test/a.pgm",
                                 "duplicate"), distance=2),
                 dict(self._item("train/b.pgm", "test/b.pgm",
                                 "duplicate"), distance=8),
                 # No distance: a human verdict, always included.
                 self._item("train/c.pgm", "test/c.pgm", "duplicate")]
        rows = sweep_cleanup_plans(items, [0, 2, 8])
        self.assertEqual([r["pairs_used"] for r in rows], [1, 2, 3])
        self.assertEqual([r["remove"] for r in rows], [1, 2, 3])
        self.assertEqual(rows[2]["remove_by_split"], {"test": 3})
        self.assertEqual(rows[0]["radius"], 0)

    def test_sweep_shows_percolation_and_conflict_cliff(self):
        # Two clusters joined by one weak edge: below its distance
        # two representatives survive, at/above it the merged
        # component keeps one -- and a not_duplicate verdict inside
        # the merged component then demotes everything to review.
        items = [dict(self._item("train/a.pgm", "test/a.pgm",
                                 "duplicate"), distance=2),
                 dict(self._item("train/b.pgm", "test/b.pgm",
                                 "duplicate"), distance=2),
                 dict(self._item("test/a.pgm", "train/b.pgm",
                                 "duplicate"), distance=10),
                 dict(self._item("train/a.pgm", "test/b.pgm",
                                 "not_duplicate"), distance=10)]
        rows = sweep_cleanup_plans(items, [2, 10])
        self.assertEqual(rows[0]["components"], 2)
        self.assertEqual(rows[0]["largest_component"], 2)
        self.assertEqual(rows[0]["remove"], 2)
        self.assertEqual(rows[1]["components"], 1)
        self.assertEqual(rows[1]["largest_component"], 4)
        self.assertEqual(rows[1]["remove"], 0)
        self.assertEqual(rows[1]["review_files"], 4)
        self.assertEqual(rows[1]["review_by_split"],
                         {"train": 2, "test": 2})

    def test_sweep_many_components_stays_fast(self):
        # Regression guard for the O(components x edges) grouping:
        # 5,000 disjoint pairs must build without quadratic blowup
        # (this returns in well under a second when edges are
        # grouped by root once).
        items = [dict(self._item(f"train/{i}.pgm", f"test/{i}.pgm",
                                 "duplicate"), distance=4)
                 for i in range(5000)]
        rows = sweep_cleanup_plans(items, [4])
        self.assertEqual(rows[0]["components"], 5000)
        self.assertEqual(rows[0]["remove"], 5000)
        self.assertEqual(rows[0]["largest_component"], 2)

    def test_sweep_by_embedding_threshold(self):
        # Continuous score, finely swept: the weak bridge edge at
        # 0.04 is what merges the two clusters, and a human verdict
        # with no score rides along at every threshold.
        items = [
            dict(self._item("train/a.pgm", "test/a.pgm", "duplicate"),
                 opponent_embedding_distance=0.01),
            dict(self._item("train/b.pgm", "test/b.pgm", "duplicate"),
                 opponent_embedding_distance=0.02),
            dict(self._item("test/a.pgm", "train/b.pgm", "duplicate"),
                 opponent_embedding_distance=0.04),
            self._item("train/c.pgm", "test/c.pgm", "duplicate")]
        rows = sweep_cleanup_plans_by_threshold(
            items, [0.005, 0.02, 0.04],
            score_key="opponent_embedding_distance")
        self.assertEqual([r["pairs_used"] for r in rows], [1, 3, 4])
        self.assertEqual([r["largest_component"] for r in rows],
                         [2, 2, 4])
        self.assertEqual(rows[1]["score_key"],
                         "opponent_embedding_distance")
        cliff = percolation_cliff(rows)
        self.assertEqual(cliff["from_threshold"], 0.02)
        self.assertEqual(cliff["to_threshold"], 0.04)
        self.assertEqual((cliff["before"], cliff["after"]), (2, 4))
        self.assertAlmostEqual(cliff["ratio"], 2.0)

    def test_sweep_by_threshold_rejects_string_score(self):
        items = [dict(self._item("train/a.pgm", "test/a.pgm",
                                 "duplicate"), distance="8")]
        with self.assertRaises(ValueError):
            sweep_cleanup_plans_by_threshold(items, [8])

    def test_percolation_cliff_ratio_not_delta(self):
        # 0 -> 2 must not beat 74 -> 1003, and the late +1997 step
        # of the already-giant component must not beat the x13.5
        # percolation step: percolation is ratio, not delta.
        rows = [{"radius": r, "largest_component": v}
                for r, v in [(0, 0), (2, 2), (4, 5), (6, 12),
                             (8, 74), (10, 1003), (12, 3000)]]
        cliff = percolation_cliff(rows)
        self.assertEqual((cliff["from_threshold"],
                          cliff["to_threshold"]), (8, 10))
        self.assertIsNone(percolation_cliff(rows[:1]))
        self.assertIsNone(percolation_cliff([]))

    def test_cli_cleanup_plan_sweep(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "review.csv")
            with open(path, "w", encoding="utf-8", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=[
                    "status", "a", "split_a", "b", "split_b",
                    "cross_split", "decision",
                    "opponent_embedding_distance"])
                writer.writeheader()
                for a, b, score in [("train/a.pgm", "test/a.pgm", 0.01),
                                    ("train/b.pgm", "test/b.pgm", 0.09)]:
                    writer.writerow({
                        "status": "kept", "a": a, "split_a": "train",
                        "b": b, "split_b": "test", "cross_split": "True",
                        "decision": "duplicate",
                        "opponent_embedding_distance": score})
            self.assertEqual(cli_main([
                "cleanup-plan", path,
                "--sweep-score", "opponent_embedding_distance",
                "--sweep-thresholds", "0.02,0.1",
                "--format", "json"]), 0)


class TestRanking(unittest.TestCase):
    def test_precision_recall_at_k_and_budget(self):
        labels = [True, False, True, True, False, True]
        rows = precision_recall_at_k(labels, ks=[2, 4, 100])
        self.assertEqual([(r["k"], r["reviewed"], r["tp"]) for r in rows],
                         [(2, 2, 1), (4, 4, 3), (100, 6, 4)])
        self.assertEqual(rows[0]["precision"], 0.5)
        self.assertEqual(rows[1]["recall"], 0.75)
        # Budget past the queue reviews the whole queue, precision
        # is over what was reviewed, not the requested k.
        self.assertAlmostEqual(rows[2]["precision"], 4 / 6, places=4)
        self.assertEqual(budget_for_recall(labels),
                         {"0.50": 3, "0.90": 6, "1.00": 6})
        # No positive: recall/AP undefined (None), never a fake 0.
        self.assertIsNone(precision_recall_at_k([False], [1])[0]["recall"])
        self.assertIsNone(average_precision([False, False]))
        self.assertEqual(budget_for_recall([False])["0.50"], None)

    def test_average_precision_exact(self):
        # Positives at ranks 1, 3, 4: (1/1 + 2/3 + 3/4) / 3.
        self.assertAlmostEqual(
            average_precision([True, False, True, True]),
            (1 + 2 / 3 + 3 / 4) / 3, places=4)
        self.assertEqual(average_precision([True, True, False]), 1.0)
        with self.assertRaises(ValueError):
            precision_recall_at_k([True], ks=[0])
        with self.assertRaises(ValueError):
            precision_recall_at_k(["yes"], ks=[1])

    def test_calibration_bins_edges_and_quantiles(self):
        scores = [0.0, 0.1, 0.2, 0.3, 0.4, 0.9]
        labels = [True, True, False, True, False, False]
        rows = calibration_bins(scores, labels,
                                edges=[0.0, 0.25, 0.5, 1.0])
        self.assertEqual([(r["count"], r["positives"]) for r in rows],
                         [(3, 2), (2, 1), (1, 0)])
        self.assertAlmostEqual(rows[0]["rate"], 2 / 3, places=4)
        # Last bin includes its right edge; outside is an error,
        # not a silent drop.
        self.assertEqual(calibration_bins([1.0], [True],
                                          edges=[0.0, 1.0])[0]["count"], 1)
        with self.assertRaises(ValueError):
            calibration_bins([2.0], [True], edges=[0.0, 1.0])
        with self.assertRaises(ValueError):
            calibration_bins(["0.1"], [True])
        q = calibration_bins(scores, labels, n_bins=3)
        self.assertEqual([r["count"] for r in q], [2, 2, 2])
        self.assertEqual((q[0]["lo"], q[0]["hi"]), (0.0, 0.1))

    def test_evaluate_rankings_missing_reverse_and_ties(self):
        items = [
            {"label": True, "dist": 2, "support": 1},
            {"label": False, "dist": 8, "support": 9},
            {"label": True, "dist": 2, "support": 5},
            {"label": None, "dist": 0, "support": 99},
            {"label": False, "dist": None, "support": 3},
        ]
        result = evaluate_rankings(
            items, label_key="label", score_keys=["dist", "support"],
            ks=[2], n_bins=2, reverse_keys=["support"])
        self.assertEqual((result["labelled"], result["unlabelled"],
                          result["positives"]), (4, 1, 2))
        self.assertEqual(result["prevalence"], 0.5)
        dist = result["signals"]["dist"]
        self.assertEqual((dist["n"], dist["missing"],
                          dist["distinct_scores"]), (3, 1, 2))
        self.assertEqual(dist["at_k"][0]["precision"], 1.0)
        # Reverse signal: larger support first puts a negative on
        # top here -- the flag must really flip the order.
        support = result["signals"]["support"]
        self.assertEqual(support["at_k"][0]["tp"], 1)
        self.assertIn("P@2/R@2", ranking_to_markdown(result))
        with self.assertRaises(ValueError):
            evaluate_rankings([{"label": True, "dist": "2"}],
                              label_key="label", score_keys=["dist"])

    def test_rank_percentiles_ties_and_reverse(self):
        self.assertEqual(rank_percentiles([10, 20, 20, 40]),
                         [0.0, 0.5, 0.5, 1.0])
        self.assertEqual(rank_percentiles([1, 9, 5], reverse=True),
                         [1.0, 0.0, 0.5])
        self.assertEqual(rank_percentiles([7]), [0.0])
        with self.assertRaises(ValueError):
            rank_percentiles(["1", 2])

    def test_fuse_scores_weighted_rrf_and_missing(self):
        items = [{"a": 0.0, "b": 10.0}, {"a": 1.0, "b": 0.0},
                 {"a": None, "b": 5.0}]
        weighted = fuse_scores(items, score_keys=["a", "b"],
                               weights={"a": 3.0, "b": 1.0})
        # a percentiles 0/1, b percentiles 1/0 -> (0*3+1)/4, (3+0)/4.
        self.assertEqual(weighted, [0.25, 0.75, None])
        rrf = fuse_scores(items[:2], score_keys=["a", "b"],
                          method="rrf")
        self.assertAlmostEqual(rrf[0], rrf[1])  # symmetric ranks
        with self.assertRaises(ValueError):
            fuse_scores(items, score_keys=["a", "b"],
                        weights={"a": -1.0, "b": 2.0})
        with self.assertRaises(ValueError):
            fuse_scores(items, score_keys=["a"], method="magic")

    def test_fit_fusion_weights_learns_and_scores_out_of_fold(self):
        rng = random.Random(20261218)
        items = []
        for _ in range(300):
            label = rng.random() < 0.4
            items.append({
                "label": label,
                "good": rng.gauss(0.0 if label else 1.2, 1.0),
                "noise": rng.gauss(0.0, 1.0),
                "support": rng.gauss(4.0 if label else 2.0, 1.0),
            })
        items.append({"label": None, "good": 0.0, "noise": 0.0,
                      "support": 9.0})
        items.append({"label": True, "good": None, "noise": 0.0,
                      "support": 9.0})
        result = fit_fusion_weights(
            items, label_key="label",
            score_keys=["good", "noise", "support"],
            reverse_keys=["support"], ks=[40])
        self.assertEqual((result["n"], result["unlabelled"],
                          result["excluded_missing"]), (300, 1, 1))
        weights = result["weights"]
        self.assertAlmostEqual(sum(weights.values()), 1.0, places=3)
        # Informative signals earn weight; pure noise is shrunk
        # toward (not past) the uniform prior.
        self.assertGreater(weights["support"], weights["noise"])
        self.assertGreater(weights["good"], weights["noise"])
        self.assertLess(weights["noise"], 1 / 3)
        oof = result["out_of_fold"]["average_precision"]
        self.assertGreater(
            oof, result["baselines"]["equal_weight"]
            ["average_precision"])
        self.assertGreater(oof, result["baselines"]["rrf"]
                           ["average_precision"])
        self.assertEqual(len(result["fold_weights"]), 5)
        self.assertIn("out-of-fold", fusion_to_markdown(result))
        # One-class queue cannot learn weights (v0.16's lesson).
        with self.assertRaises(ValueError):
            fit_fusion_weights(
                [{"label": True, "a": i, "b": i} for i in range(20)],
                label_key="label", score_keys=["a", "b"])

    def test_cli_review_rank_fuse(self):
        rng = random.Random(7)
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "review.csv")
            with open(path, "w", encoding="utf-8", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=[
                    "rank", "a", "b", "decision", "distance",
                    "opponent_embedding_distance"])
                writer.writeheader()
                for rank in range(1, 61):
                    dup = rank % 2 == 0
                    writer.writerow({
                        "rank": rank, "a": f"train/{rank}.pgm",
                        "b": f"test/{rank}.pgm",
                        "decision": ("duplicate" if dup
                                     else "not_duplicate"),
                        "distance": (2 if dup else 8)
                        + rng.choice([0, 2]),
                        "opponent_embedding_distance":
                            round(rng.gauss(0.05 if dup else 0.35,
                                            0.05), 4)})
            self.assertEqual(cli_main([
                "review-rank", path, "--ks", "10,40", "--fuse",
                "--format", "json"]), 0)
            self.assertEqual(cli_main([
                "review-rank", path, "--fuse"]), 0)

    def test_cli_review_rank(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "review.csv")
            with open(path, "w", encoding="utf-8", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=[
                    "rank", "a", "b", "decision", "distance",
                    "opponent_embedding_distance"])
                writer.writeheader()
                for rank, decision, dist, emb in [
                        (1, "duplicate", 2, 0.01),
                        (2, "not_duplicate", 8, 0.30),
                        (3, "duplicate", 4, 0.02),
                        (4, "unsure", 6, 0.10)]:
                    writer.writerow({
                        "rank": rank, "a": f"train/{rank}.pgm",
                        "b": f"test/{rank}.pgm", "decision": decision,
                        "distance": dist,
                        "opponent_embedding_distance": emb})
            self.assertEqual(cli_main([
                "review-rank", path, "--ks", "1,2",
                "--format", "json"]), 0)
            self.assertEqual(cli_main(["review-rank", path]), 0)


class TestThresholdCalibration(unittest.TestCase):
    """v0.25: threshold calibration + transfer (thresholds.py)."""

    def test_auc_ties_and_direction(self):
        self.assertEqual(auc_lower_is_positive([0.1, 0.2], [0.3, 0.4]),
                         1.0)
        self.assertEqual(auc_lower_is_positive([0.3, 0.4], [0.1, 0.2]),
                         0.0)
        # One tie, one win: (0.5 + 1) / 2.
        self.assertAlmostEqual(
            auc_lower_is_positive([0.2], [0.2, 0.3]), 0.75)
        with self.assertRaises(ValueError):
            auc_lower_is_positive([], [0.1])
        with self.assertRaises(ValueError):
            auc_lower_is_positive([float("nan")], [0.1])

    def test_threshold_at_recall_is_order_statistic(self):
        pos = [0.01 * i for i in range(1, 101)]  # 0.01..1.00
        thr = threshold_at_recall(pos, 0.95)
        self.assertAlmostEqual(thr, 0.95)
        self.assertAlmostEqual(recall_at(pos, thr), 0.95)
        # Granularity: n=3, recall 0.5 needs 2 of 3.
        thr = threshold_at_recall([0.3, 0.1, 0.2], 0.5)
        self.assertEqual(thr, 0.2)
        self.assertAlmostEqual(recall_at([0.3, 0.1, 0.2], thr), 2 / 3)
        with self.assertRaises(ValueError):
            threshold_at_recall(pos, 0.0)
        with self.assertRaises(ValueError):
            threshold_at_recall(pos, 1.5)

    def test_threshold_at_fpr_respects_budget_and_ties(self):
        neg = [0.01 * i for i in range(1, 101)]
        thr = threshold_at_fpr(neg, 0.05)
        self.assertAlmostEqual(thr, 0.05)
        self.assertAlmostEqual(fpr_at(neg, thr), 0.05)
        # Budget smaller than one false positive: -inf, not a lie.
        self.assertEqual(threshold_at_fpr(neg, 0.001), float("-inf"))
        self.assertEqual(threshold_at_fpr(neg, 0.0), float("-inf"))
        # Ties at the boundary would overspend, so step below them.
        tied = [0.1] * 10 + [0.9] * 90
        self.assertEqual(threshold_at_fpr(tied, 0.05), float("-inf"))
        self.assertAlmostEqual(threshold_at_fpr(tied, 0.10), 0.1)
        with self.assertRaises(ValueError):
            threshold_at_fpr(neg, 1.0)

    def test_calibrate_from_distances(self):
        rng = random.Random(11)
        pos = [abs(rng.gauss(0.05, 0.02)) for _ in range(500)]
        neg = [abs(rng.gauss(0.55, 0.15)) for _ in range(2000)]
        cal = calibrate_from_distances(pos, neg)
        self.assertGreater(cal.auc, 0.99)
        thr, rec, fpr = cal.by_recall[0.95]
        self.assertGreaterEqual(rec, 0.95)
        self.assertLess(fpr, 0.01)
        self.assertLess(cal.youden_fpr, 0.02)
        self.assertGreater(cal.youden_recall, 0.90)
        self.assertLess(cal.positive_quantiles[0.5],
                        cal.negative_quantiles[0.1])
        md = threshold_calibration_to_markdown(cal, title="demo")
        self.assertIn("AUC", md)
        self.assertIn("recall 0.95", md)

    def test_bootstrap_ci_contains_estimate_and_shrinks(self):
        rng = random.Random(3)
        small = [abs(rng.gauss(0.05, 0.02)) for _ in range(60)]
        lo, hi = bootstrap_threshold_ci(small, 0.95, reps=400, seed=1)
        self.assertLessEqual(lo, threshold_at_recall(small, 0.95))
        self.assertLessEqual(threshold_at_recall(small, 0.95), hi)
        big = [abs(rng.gauss(0.05, 0.02)) for _ in range(4000)]
        lo_big, hi_big = bootstrap_threshold_ci(
            big, 0.95, reps=400, seed=1)
        self.assertLess(hi_big - lo_big, hi - lo)
        with self.assertRaises(ValueError):
            bootstrap_threshold_ci(small, 0.95, reps=5)

    def test_transfer_report_deltas(self):
        src_pos, src_neg = [0.01, 0.02, 0.03], [0.5, 0.6]
        tgt_pos, tgt_neg = [0.01, 0.20, 0.30], [0.02, 0.6]
        rep = transfer_report(0.05, src_pos, src_neg,
                              tgt_pos, tgt_neg)
        self.assertEqual(rep.source_recall, 1.0)
        self.assertAlmostEqual(rep.target_recall, 1 / 3)
        self.assertAlmostEqual(rep.recall_delta, -2 / 3)
        self.assertEqual(rep.source_fpr, 0.0)
        self.assertEqual(rep.target_fpr, 0.5)
        self.assertAlmostEqual(rep.fpr_delta, 0.5)

    def test_implied_duplicate_fraction_known_values(self):
        # CIFAR-100 v0.23 shape: rate 0.901, floor 0.01 -> ~0.900.
        est = implied_duplicate_fraction(901, 1000, 0.01)
        self.assertAlmostEqual(est.rate, 0.901)
        self.assertAlmostEqual(est.implied, 0.900, places=3)
        self.assertLess(est.ci_low, est.implied)
        self.assertLess(est.implied, est.ci_high)
        self.assertFalse(est.consistent_with_zero)
        # Tiny v0.24 dirty queue: 7/271 at floor 0.005.  The point
        # estimate is small and the interval must show the noise.
        tiny = implied_duplicate_fraction(7, 271, 0.005)
        self.assertAlmostEqual(tiny.implied, 0.021, places=3)
        self.assertGreater(tiny.ci_high - tiny.ci_low, 0.039)
        # Below the floor: raw estimate goes negative, not clamped.
        below = implied_duplicate_fraction(1, 1000, 0.01)
        self.assertLess(below.implied, 0.0)
        # 1/1000 is significantly *below* the 0.01 floor: the whole
        # interval is negative, which clamping would have hidden.
        self.assertLess(below.ci_high, 0.0)
        near = implied_duplicate_fraction(8, 1000, 0.01)
        self.assertTrue(near.consistent_with_zero)
        # Same rate, 100x the pairs: interval shrinks ~10x.
        big = implied_duplicate_fraction(700, 27100, 0.005)
        self.assertLess(big.ci_high - big.ci_low,
                        (tiny.ci_high - tiny.ci_low) / 5)
        # Zero same-label still yields a finite upper bound.
        zero = implied_duplicate_fraction(0, 271, 0.005)
        self.assertLess(zero.implied, 0.0)
        self.assertGreater(zero.ci_high, 0.0)

    def test_implied_duplicate_fraction_rejects_bad_input(self):
        for args in ((5, 4, 0.01), (-1, 10, 0.01), (1, 0, 0.01),
                     (1, 10, 1.0), (1, 10, -0.1)):
            with self.assertRaises(ValueError):
                implied_duplicate_fraction(*args)
        with self.assertRaises(ValueError):
            implied_duplicate_fraction(1, 10, 0.01, z=0.0)

    def test_quantile_nearest_rank(self):
        self.assertEqual(quantile([3, 1, 2], 0.5), 2)
        self.assertEqual(quantile([3, 1, 2], 1.0), 3)
        with self.assertRaises(ValueError):
            quantile([1], 0.0)

    def test_opponent_embedding_public_matches_distance(self):
        rng = random.Random(5)
        def plane():
            return [[rng.uniform(0, 255) for _ in range(24)]
                    for _ in range(24)]
        rgb_a = (plane(), plane(), plane())
        rgb_b = (plane(), plane(), plane())
        direct = region_opponent_embedding_distance(
            rgb_a, 0, rgb_b, 0, coeffs=4, size=16)
        via_emb = embedding_distance(
            opponent_embedding(rgb_a, 0, coeffs=4, size=16),
            opponent_embedding(rgb_b, 0, coeffs=4, size=16))
        self.assertAlmostEqual(direct, via_emb, places=12)
        self.assertEqual(
            len(opponent_embedding(rgb_a, 0, coeffs=4, size=16)),
            3 * (4 * 4 - 1))


class TestShiftedWindows(unittest.TestCase):
    """v0.26: off-centre (edge-mid / grid) windows for the ladder."""

    def test_edge_mid_geometry(self):
        wins = edge_mid_windows(0.76)
        self.assertEqual(len(wins), 4)
        for x0, y0, x1, y1 in wins:
            self.assertAlmostEqual(x1 - x0, 0.76)
            self.assertAlmostEqual(y1 - y0, 0.76)
        # Each window is flush to exactly one edge, centred on the
        # other axis, and none duplicates a standard-ladder window.
        self.assertEqual(wins[0][0], 0.0)
        self.assertEqual(wins[1][2], 1.0)
        self.assertEqual(wins[2][1], 0.0)
        self.assertEqual(wins[3][3], 1.0)
        for win in wins:
            self.assertNotIn(win, SEGMENT_WINDOWS)
        with self.assertRaises(ValueError):
            edge_mid_windows(0.0)
        with self.assertRaises(ValueError):
            edge_mid_windows(1.5)

    def test_grid_windows(self):
        grid = grid_windows(0.76, 3)
        self.assertEqual(len(grid), 9)
        # 3x3 at a ladder scale = centre + corners + edge-mids.
        self.assertIn((0.12, 0.12, 0.88, 0.88),
                      [tuple(round(v, 9) for v in w) for w in grid])
        for win in edge_mid_windows(0.76):
            self.assertTrue(any(
                all(abs(a - b) < 1e-9 for a, b in zip(win, g))
                for g in grid))
        self.assertEqual(len(grid_windows(0.7, 1)), 1)
        self.assertEqual(len(grid_windows(0.7, 4)), 16)
        with self.assertRaises(ValueError):
            grid_windows(0.7, 0)

    def test_extended_ladder_is_superset_prefix(self):
        # Extended ladder keeps the standard 35 windows first, in
        # order, so existing window indices keep their meaning; the
        # appended windows are all new.
        self.assertEqual(EXTENDED_SEGMENT_WINDOWS[:35],
                         SEGMENT_WINDOWS)
        extra = EXTENDED_SEGMENT_WINDOWS[35:]
        self.assertTrue(extra)
        self.assertEqual(len(set(EXTENDED_SEGMENT_WINDOWS)),
                         len(EXTENDED_SEGMENT_WINDOWS))
        img = make_image(7)
        base = segment_hashes(img)
        ext = segment_hashes(img, windows=EXTENDED_SEGMENT_WINDOWS)
        self.assertEqual(ext[:35], base)
        self.assertEqual(len(ext), len(EXTENDED_SEGMENT_WINDOWS))

    def test_custom_windows_validation(self):
        img = make_image(7)
        with self.assertRaises(ValueError):
            segment_hashes(img, windows=[])
        with self.assertRaises(ValueError):
            segment_hashes(img, windows=[(0.5, 0.0, 0.4, 1.0)])
        with self.assertRaises(ValueError):
            segment_hashes(img, windows=[(-0.1, 0.0, 0.5, 1.0)])
        one = segment_hashes(img, windows=[(0.0, 0.0, 1.0, 1.0)])
        self.assertEqual(one, (phash(img),))

    def test_extended_never_worse_distance(self):
        # Min over a superset of window pairs can only shrink.
        for seed in (21, 22):
            img = make_image(seed)
            cropped = crop_frac(img, 0.18, 0.04, 0.93, 0.79)
            d_base = segment_distance(segment_hashes(img),
                                      segment_hashes(cropped))
            d_ext = segment_distance(
                segment_hashes(img, windows=EXTENDED_SEGMENT_WINDOWS),
                segment_hashes(cropped,
                               windows=EXTENDED_SEGMENT_WINDOWS))
            self.assertLessEqual(d_ext, d_base)


class TestExtendedVerification(unittest.TestCase):
    """v0.27: verification must accept extended-ladder window indices."""

    def test_extended_window_region_and_embedding(self):
        img = make_image(31)
        other = brightness(img, 12)
        win = len(EXTENDED_SEGMENT_WINDOWS) - 1  # >= 35, grid window
        self.assertGreaterEqual(win, len(SEGMENT_WINDOWS))
        # Without windows= the extended index is out of range...
        with self.assertRaises(ValueError):
            region_mad(img, win, other, win, normalize=True)
        with self.assertRaises(ValueError):
            region_embedding(img, win)
        # ...with it, same-image windows verify as (near-)identical.
        # Brightness +12 with clamping: nMAD ~0 but not exactly 0.
        self.assertLess(region_mad(img, win, other, win,
                                   normalize=True,
                                   windows=EXTENDED_SEGMENT_WINDOWS),
                        0.1)
        self.assertLess(
            region_embedding_distance(img, win, other, win,
                                      windows=EXTENDED_SEGMENT_WINDOWS),
            1e-6)  # DC dropped; only brightness clamping remains
        rgb = [img, brightness(img, 5), brightness(img, -5)]
        self.assertLess(
            region_opponent_embedding_distance(
                rgb, win, rgb, win, coeffs=4, size=16,
                windows=EXTENDED_SEGMENT_WINDOWS), 1e-9)
        self.assertLess(region_gradient_mad(
            img, win, img, win, windows=EXTENDED_SEGMENT_WINDOWS), 1e-9)
        self.assertLess(region_color_mad(
            rgb, win, rgb, win, windows=EXTENDED_SEGMENT_WINDOWS), 1e-9)

    def test_prefix_indices_unchanged(self):
        # Extended ladder keeps the standard 35 first, so verification
        # at a prefix index must equal the default-ladder value exactly.
        img, other = make_image(32), make_image(33)
        for win in (0, 5, 20, 34):
            self.assertEqual(
                region_mad(img, win, other, win, normalize=True),
                region_mad(img, win, other, win, normalize=True,
                           windows=EXTENDED_SEGMENT_WINDOWS))
            self.assertEqual(
                region_embedding(img, win, coeffs=4, size=16),
                region_embedding(img, win, coeffs=4, size=16,
                                 windows=EXTENDED_SEGMENT_WINDOWS))

    def test_pair_features_and_verify_matches_extended(self):
        img = make_image(34)
        cropped = crop_frac(img, 0.15, 0.05, 0.85, 0.75)
        q = segment_hashes(cropped, windows=EXTENDED_SEGMENT_WINDOWS)
        r = segment_hashes(img, windows=EXTENDED_SEGMENT_WINDOWS)
        result = segment_match_search({"q": q}, {"r": r},
                                      segment_threshold=8)
        self.assertEqual(len(result.matches), 1)
        m = result.matches[0]
        rgb_q = [cropped, cropped, cropped]
        rgb_r = [img, img, img]
        feats = pair_features(cropped, q, m.query_window,
                              img, r, m.reference_window,
                              rgb_q, rgb_r,
                              windows=EXTENDED_SEGMENT_WINDOWS)
        self.assertEqual(feats.segment_distance, m.segment_distance)
        self.assertLess(feats.nmad16, 20.0)
        kept = verify_segment_matches(
            result.matches, lambda _i: cropped, lambda _i: img,
            mad_threshold=25.0, normalize=True,
            windows=EXTENDED_SEGMENT_WINDOWS)
        self.assertEqual(len(kept), 1)
        # A too-tight ladder for the winning indices must fail loudly,
        # not silently verify the wrong region.
        if max(m.query_window, m.reference_window) >= 35:
            with self.assertRaises(ValueError):
                verify_segment_matches(
                    result.matches, lambda _i: cropped,
                    lambda _i: img, mad_threshold=25.0,
                    normalize=True)

    def test_custom_ladder_verification(self):
        img = make_image(35)
        ladder = [(0.0, 0.0, 1.0, 1.0), (0.1, 0.2, 0.8, 0.9)]
        self.assertLess(region_mad(img, 1, img, 1, windows=ladder),
                        1e-9)
        with self.assertRaises(ValueError):
            region_mad(img, 2, img, 2, windows=ladder)


class TestExtendedScanLadder(unittest.TestCase):
    """v0.28: extended ladder through scan/CLI/cache/evidence."""

    def _dataset(self, root):
        os.makedirs(os.path.join(root, "train"))
        os.makedirs(os.path.join(root, "test"))
        img = make_image(4242, size=100)
        write_pgm(img, os.path.join(root, "train", "a.pgm"))
        crop = noise(brightness(crop_frac(img, 0.1, 0.2, 0.8, 0.9),
                                12), 4, seed=7)
        write_pgm(crop, os.path.join(root, "test", "crop.pgm"))
        write_pgm(make_image(9999, size=100),
                  os.path.join(root, "test", "other.pgm"))
        return img, crop

    def test_ladder_registry_and_window_names(self):
        self.assertIs(segment_ladder("standard"), SEGMENT_WINDOWS)
        self.assertIs(segment_ladder("extended"),
                      EXTENDED_SEGMENT_WINDOWS)
        self.assertEqual(set(SEGMENT_LADDERS),
                         {"standard", "extended"})
        with self.assertRaises(ValueError):
            segment_ladder("huge")
        # Standard names unchanged; grid windows named by position,
        # not mislabelled centre/corner.
        self.assertEqual(window_name(0), "full")
        self.assertEqual(window_name(1), "center88")
        idx = EXTENDED_SEGMENT_WINDOWS.index(
            min(EXTENDED_SEGMENT_WINDOWS[35:],
                key=lambda w: abs(w[0] - 0.1) + abs(w[1] - 0.2)
                + abs(w[2] - 0.8) + abs(w[3] - 0.9)))
        self.assertEqual(window_name(idx, EXTENDED_SEGMENT_WINDOWS),
                         "grid70@0.10,0.20")

    def test_explain_pair_extended_ladder(self):
        img = make_image(4242, size=100)
        crop = crop_frac(img, 0.1, 0.2, 0.8, 0.9)
        ev = explain_images(img, crop,
                            windows=EXTENDED_SEGMENT_WINDOWS)
        self.assertTrue(ev.is_match)
        self.assertEqual(ev.relation, "b_is_crop_of_a")
        rect = ev.estimated_crop_rect
        for got, want in zip(rect, (0.1, 0.2, 0.8, 0.9)):
            self.assertAlmostEqual(got, want, delta=0.03)
        self.assertIn("grid70@0.10,0.20", ev.summary())
        # 76 hashes against the standard ladder fail loudly.
        with self.assertRaises(ValueError):
            explain_pair(segment_hashes(img,
                                        windows=EXTENDED_SEGMENT_WINDOWS),
                         segment_hashes(crop,
                                        windows=EXTENDED_SEGMENT_WINDOWS))

    def test_scan_extended_finds_offcentre_leakage(self):
        with tempfile.TemporaryDirectory() as root:
            self._dataset(root)
            report = scan(root, method="segment", threshold=8,
                          segment_ladder_name="extended",
                          verify_opponent_embedding_max=0.075,
                          verify_coeffs=4, verify_size=16)
            self.assertTrue(all(len(r.segment_hashes) == 76
                                for r in report.records))
            leakage = {frozenset((a, b)) for a, b, _ in report.leakage}
            self.assertIn(frozenset(("train/a.pgm", "test/crop.pgm")),
                          leakage)
            d = report.to_dict()
            self.assertEqual(d["segment_ladder"], "extended")
            self.assertEqual(d["segment_windows"], 76)
            self.assertIn("extended", report.to_markdown())
            entry = report.verification[
                next(k for k in report.verification
                     if set(k) == {"train/a.pgm", "test/crop.pgm"})]
            self.assertIn("grid70@0.10,0.20",
                          (entry["window_a"], entry["window_b"]))

    def test_cache_records_ladder_and_v2_still_serves_standard(self):
        with tempfile.TemporaryDirectory() as root:
            self._dataset(root)
            cache = os.path.join(root, "cache.json")
            cold = scan(root, method="segment", threshold=8,
                        segment_ladder_name="extended",
                        cache_path=cache)
            self.assertEqual((cold.cache_hits, cold.cache_misses),
                             (0, 3))
            warm = scan(root, method="segment", threshold=8,
                        segment_ladder_name="extended",
                        cache_path=cache)
            self.assertEqual((warm.cache_hits, warm.cache_misses),
                             (3, 0))
            # Same file, other ladder: recompute, never reuse.
            switched = scan(root, method="segment", threshold=8,
                            cache_path=cache)
            self.assertEqual((switched.cache_hits,
                              switched.cache_misses), (0, 3))
            with open(cache, encoding="utf-8") as fh:
                meta = json.load(fh)
            self.assertEqual((meta["version"], meta["ladder"]),
                             (3, "standard"))
            # A pre-v0.28 v2 cache (no ladder field) still serves
            # the standard ladder it was written for.
            meta["version"] = 2
            del meta["ladder"]
            with open(cache, "w", encoding="utf-8") as fh:
                json.dump(meta, fh)
            legacy = scan(root, method="segment", threshold=8,
                          cache_path=cache)
            self.assertEqual((legacy.cache_hits, legacy.cache_misses),
                             (3, 0))
            legacy_ext = scan(root, method="segment", threshold=8,
                              segment_ladder_name="extended",
                              cache_path=cache)
            self.assertEqual(legacy_ext.cache_hits, 0)

    def test_scan_ladder_validation(self):
        with tempfile.TemporaryDirectory() as root:
            self._dataset(root)
            with self.assertRaises(ValueError):
                scan(root, method="phash",
                     segment_ladder_name="extended")
            with self.assertRaises(ValueError):
                scan(root, method="segment",
                     segment_ladder_name="huge")

    def test_cli_segment_ladder(self):
        with tempfile.TemporaryDirectory() as root:
            self._dataset(root)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = cli_main(["scan", root, "--method", "segment",
                               "--segment-ladder", "extended",
                               "--verify-opponent-embedding", "0.075",
                               "--verify-coeffs", "4",
                               "--verify-size", "16",
                               "--format", "json"])
            self.assertEqual(rc, 0)
            d = json.loads(out.getvalue())
            self.assertEqual(d["segment_ladder"], "extended")
            self.assertTrue(d["leakage_pairs"])
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = cli_main(["hash", "--method", "segment",
                               "--segment-ladder", "extended",
                               os.path.join(root, "train", "a.pgm"),
                               os.path.join(root, "test", "crop.pgm")])
            self.assertEqual(rc, 0)
            self.assertEqual(len(out.getvalue().splitlines()[0]
                                 .split()) - 1, 76)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = cli_main(["explain",
                               "--segment-ladder", "extended",
                               os.path.join(root, "train", "a.pgm"),
                               os.path.join(root, "test", "crop.pgm")])
            self.assertEqual(rc, 0)
            self.assertIn("grid70@0.10,0.20", out.getvalue())
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    cli_main(["scan", root, "--method", "phash",
                              "--segment-ladder", "extended"])


class TestReviewSampling(unittest.TestCase):
    """v0.30: stratified review sampling + IPW estimates."""

    def queue(self, n=1000):
        # Head of the queue is duplicate-rich, tail is not: the
        # shape that makes top-k calibration lie.
        return [{"a": f"a{i}", "b": f"b{i}", "distance": i / n,
                 "label": i < 100} for i in range(n)]

    def test_weights_reconstruct_queue_size_exactly(self):
        sample = stratified_review_sample(
            self.queue(), budget=80, score_key="distance", seed=3)
        self.assertEqual(len(sample), 80)
        # Per stratum k drawn x weight size/k = stratum size, so the
        # Horvitz-Thompson queue size is exact, not approximate.
        self.assertAlmostEqual(
            sum(it["sampling_weight"] for it in sample), 1000.0)
        for it in sample:
            self.assertAlmostEqual(
                it["inclusion_probability"] * it["sampling_weight"], 1.0)
            self.assertGreater(it["inclusion_probability"], 0.0)

    def test_deterministic_and_allocation_oversamples_head(self):
        q = self.queue()
        a = stratified_review_sample(q, budget=100,
                                     score_key="distance",
                                     allocation="equal", seed=5)
        b = stratified_review_sample(q, budget=100,
                                     score_key="distance",
                                     allocation="equal", seed=5)
        self.assertEqual([it["a"] for it in a], [it["a"] for it in b])
        prop = stratified_review_sample(q, budget=100,
                                        score_key="distance",
                                        allocation="proportional",
                                        seed=5)
        head = lambda s: sum(1 for it in s if it["stratum"] == 0)
        self.assertGreater(head(a), head(prop))
        # Oversampling the head costs effective sample size.
        ess = lambda s: weighted_estimates(
            s, score_key="distance")["effective_sample_size"]
        self.assertLess(ess(a), ess(prop))
        self.assertAlmostEqual(ess(prop), 100.0, delta=2.0)

    def test_ipw_recovers_prevalence_topk_cannot(self):
        q = self.queue()  # true prevalence 0.10
        sample = stratified_review_sample(
            q, budget=100, score_key="distance",
            allocation="equal", seed=1)
        est = weighted_estimates(sample, score_key="distance",
                                 threshold=0.05)
        self.assertAlmostEqual(est["estimated_queue_size"], 1000.0)
        self.assertLess(abs(est["prevalence"] - 0.10), 0.05)
        # The naive labelled-subset rate is far above the truth
        # because equal allocation oversamples the duplicate head.
        self.assertGreater(est["naive_prevalence"],
                           est["prevalence"] + 0.10)
        self.assertIn("IPW", weighted_to_markdown(est))

    def test_full_queue_weights_one_matches_naive(self):
        q = [{**it, "sampling_weight": 1.0} for it in self.queue(200)]
        est = weighted_estimates(q, score_key="distance",
                                 threshold=0.5)
        self.assertAlmostEqual(est["prevalence"],
                               est["naive_prevalence"])
        self.assertAlmostEqual(est["auc"], est["naive_auc"])
        self.assertAlmostEqual(est["effective_sample_size"], 200.0)
        self.assertAlmostEqual(est["at_threshold"]["recall"], 1.0)

    def test_invalid_designs_refused(self):
        q = self.queue(100)
        with self.assertRaises(ValueError):  # budget < strata
            stratified_review_sample(q, budget=5, score_key="distance")
        with self.assertRaises(ValueError):  # missing score
            stratified_review_sample([{"a": "x"}], budget=1,
                                     score_key="distance", strata=1)
        with self.assertRaises(ValueError):  # bad allocation
            stratified_review_sample(q, budget=20,
                                     score_key="distance",
                                     allocation="whatever")
        with self.assertRaises(ValueError):  # no weights to weight by
            weighted_estimates(
                [{"distance": 1, "decision": "duplicate"}],
                score_key="distance")

    def test_cli_sample_then_calibrate_roundtrip(self):
        with tempfile.TemporaryDirectory() as root:
            queue_path = os.path.join(root, "review.csv")
            with open(queue_path, "w", newline="",
                      encoding="utf-8") as fh:
                writer = csv.writer(fh)
                writer.writerow(["rank", "a", "b", "status",
                                 "distance", "decision", "notes"])
                for i in range(200):
                    writer.writerow([i + 1, f"a{i}", f"b{i}", "kept",
                                     i, "", ""])
            sample_path = os.path.join(root, "sampled.csv")
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = cli_main(["review-sample", queue_path,
                               "--budget", "40", "--score", "distance",
                               "--seed", "2", "--out", sample_path])
            self.assertEqual(rc, 0)
            items = load_review_verdicts(sample_path)
            self.assertEqual(len(items), 40)
            self.assertTrue(all(it["sampling_weight"] > 0
                                for it in items))
            # Reviewer fills decisions: duplicate iff distance < 20.
            with open(sample_path, newline="",
                      encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
                fields = list(rows[0])
            for row in rows:
                row["decision"] = ("duplicate"
                                   if float(row["distance"]) < 20
                                   else "not_duplicate")
            with open(sample_path, "w", newline="",
                      encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = cli_main(["review-calibrate", sample_path,
                               "--current-threshold", "20"])
            self.assertEqual(rc, 0)
            self.assertIn("IPW", out.getvalue())


class NeuralEmbeddingTest(unittest.TestCase):
    """v0.31: optional CLIP/DINO embeddings next to the hashes."""

    def test_cosine_geometry_and_validation(self):
        self.assertAlmostEqual(cosine_similarity([1, 0], [1, 0]), 1.0)
        self.assertAlmostEqual(cosine_distance([1, 0], [0, 1]), 1.0)
        self.assertAlmostEqual(cosine_distance([1, 0], [-2, 0]), 2.0)
        # scale invariance: magnitude is not identity
        self.assertAlmostEqual(cosine_distance([3, 4], [6, 8]), 0.0)
        unit = normalize_vector([3, 4])
        self.assertAlmostEqual(sum(v * v for v in unit), 1.0)
        with self.assertRaises(ValueError):
            normalize_vector([0, 0])
        with self.assertRaises(ValueError):
            cosine_distance([1, 0], [1, 0, 0])
        with self.assertRaises(ValueError):
            cosine_distance([float("nan"), 0], [1, 0])
        with self.assertRaises(ValueError):
            cosine_distance([], [])

    def test_nearest_neighbours_excludes_self_and_breaks_ties(self):
        refs = {"a": [1, 0], "b": [0.9, 0.1], "c": [0, 1],
                "d": [0.9, -0.1]}
        out = nearest_neighbours({"a": [1, 0]}, refs, k=2)
        self.assertEqual([rid for rid, _ in out["a"]], ["b", "d"])
        # b and d are equidistant from a; id order decides
        self.assertAlmostEqual(out["a"][0][1], out["a"][1][1])
        out = nearest_neighbours({"q": [1, 0]}, refs, k=1,
                                 exclude_self=False)
        self.assertEqual(out["q"][0][0], "a")
        with self.assertRaises(ValueError):
            nearest_neighbours({"q": [1, 0]}, {"x": [1, 0, 0]})
        with self.assertRaises(ValueError):
            nearest_neighbours({"q": [1, 0]}, refs, k=0)

    def test_pairs_below_threshold_sorted_and_exact(self):
        emb = {"a": [1, 0], "b": [1, 0.01], "c": [0, 1], "d": [-1, 0]}
        pairs = pairs_below_threshold(emb, 0.1)
        self.assertEqual([(a, b) for a, b, _ in pairs], [("a", "b")])
        pairs = pairs_below_threshold(emb, 2.0)
        self.assertEqual(len(pairs), 6)
        self.assertEqual(pairs[-1][:2], ("a", "d"))
        self.assertAlmostEqual(pairs[-1][2], 2.0)
        with self.assertRaises(ValueError):
            pairs_below_threshold(emb, -0.1)

    def test_save_load_roundtrip_and_bare_format(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "emb.json")
            save_embeddings(path, {"a": [1, 0], "b": [0, 1]},
                            model="dinov2-small")
            model, emb = load_embeddings(path)
            self.assertEqual(model, "dinov2-small")
            self.assertEqual(emb, {"a": [1.0, 0.0], "b": [0.0, 1.0]})
            bare = os.path.join(tmp, "bare.json")
            with open(bare, "w", encoding="utf-8") as fh:
                json.dump({"x": [0.5, 0.5]}, fh)
            model, emb = load_embeddings(bare)
            self.assertIsNone(model)
            self.assertEqual(emb, {"x": [0.5, 0.5]})
            bad = os.path.join(tmp, "bad.json")
            with open(bad, "w", encoding="utf-8") as fh:
                json.dump({"x": [1, 0], "y": [1, 0, 0]}, fh)
            with self.assertRaises(ValueError):
                load_embeddings(bad)

    def test_presets_and_embedder_validation(self):
        self.assertEqual(set(PRESETS), {"clip-vit-b32", "dinov2-small"})
        for preset in PRESETS.values():
            self.assertEqual(len(preset["mean"]), 3)
            self.assertEqual(len(preset["std"]), 3)
            self.assertIn(preset["output"], ("image_embeds", "cls"))
        # unknown preset is refused before any optional import, so
        # this holds with or without the neural extra installed
        with self.assertRaises(ValueError):
            OnnxEmbedder("whatever.onnx", "not-a-model")

    def test_cli_embed_pairs(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "emb.json")
            save_embeddings(path, {"a": [1, 0], "b": [1, 0.01],
                                   "c": [0, 1]}, model="clip-vit-b32")
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = cli_main(["embed-pairs", path,
                               "--max-distance", "0.1",
                               "--format", "json"])
            self.assertEqual(rc, 0)
            payload = json.loads(out.getvalue())
            self.assertEqual(payload["model"], "clip-vit-b32")
            self.assertEqual(len(payload["pairs"]), 1)
            self.assertEqual(payload["pairs"][0]["a"], "a")


class DistanceLabelSweepTest(unittest.TestCase):
    """v0.33: threshold sweep with implied duplicates + touched queries."""

    def test_counts_rate_implied_and_touched(self):
        dist = [0.05, 0.10, 0.10, 0.30, 0.80]
        same = [True, True, False, False, True]
        queries = ["a", "a", "b", "b", "c"]
        rows = distance_label_sweep(dist, same, [0.10, 0.01, 1.0],
                                    base_rate=0.005,
                                    query_ids=queries)
        # rows keep the caller's threshold order, ties at 0.10 both kept
        self.assertEqual([r.threshold for r in rows], [0.10, 0.01, 1.0])
        self.assertEqual((rows[0].pairs, rows[0].same_label), (3, 2))
        self.assertAlmostEqual(rows[0].rate, 2 / 3)
        self.assertAlmostEqual(rows[0].implied,
                               (2 / 3 - 0.005) / 0.995)
        self.assertLess(rows[0].ci_low, rows[0].implied)
        self.assertGreater(rows[0].ci_high, rows[0].implied)
        self.assertEqual(rows[0].queries_touched, 2)
        self.assertEqual((rows[2].pairs, rows[2].same_label), (5, 3))
        self.assertEqual(rows[2].queries_touched, 3)

    def test_empty_kept_set_is_none_not_zero(self):
        rows = distance_label_sweep([0.5], [True], [0.1],
                                    base_rate=0.1)
        self.assertEqual(rows[0].pairs, 0)
        self.assertIsNone(rows[0].rate)
        self.assertIsNone(rows[0].implied)
        self.assertIsNone(rows[0].queries_touched)

    def test_validation(self):
        with self.assertRaises(ValueError):
            distance_label_sweep([0.1], [True, False], [0.2], 0.1)
        with self.assertRaises(ValueError):
            distance_label_sweep([float("nan")], [True], [0.2], 0.1)
        with self.assertRaises(ValueError):
            distance_label_sweep([0.1], [True], [float("inf")], 0.1)
        with self.assertRaises(ValueError):
            distance_label_sweep([0.1], [True], [0.2], 1.0)
        with self.assertRaises(ValueError):
            distance_label_sweep([0.1], [True], [0.2], 0.1,
                                 query_ids=["a", "b"])


class NeuralVerifierWiringTest(unittest.TestCase):
    """v0.32: neural verifier wired into scan + review queue."""

    def _dataset(self, root):
        os.makedirs(os.path.join(root, "train"))
        os.makedirs(os.path.join(root, "test"))
        img = make_image(81)
        write_pgm(img, os.path.join(root, "train", "a.pgm"))
        write_pgm(brightness(img, 10),
                  os.path.join(root, "test", "a_bright.pgm"))
        other = make_image(82)
        write_pgm(other, os.path.join(root, "train", "b.pgm"))
        write_pgm(brightness(other, 10),
                  os.path.join(root, "test", "b_bright.pgm"))
        # a-pair neural-close, b-pair neural-far
        return {
            "train/a.pgm": [1.0, 0.0], "test/a_bright.pgm": [1.0, 0.01],
            "train/b.pgm": [0.0, 1.0], "test/b_bright.pgm": [0.0, -1.0],
        }

    def test_scan_measures_and_filters_by_neural(self):
        with tempfile.TemporaryDirectory() as root:
            emb = self._dataset(root)
            report = scan(root, method="phash", threshold=10,
                          neural_embeddings=emb,
                          neural_model="dinov2-small")
            self.assertEqual(report.neural_pairs_missing, 0)
            self.assertGreaterEqual(report.neural_pairs_measured, 2)
            dists = sorted(
                v["neural_distance"]
                for v in report.verification.values()
                if v["neural_distance"] is not None)
            self.assertLess(dists[0], 0.01)
            filtered = scan(root, method="phash", threshold=10,
                            neural_embeddings=emb,
                            neural_model="dinov2-small",
                            verify_neural_max=0.5)
            kept = {(a, b) for a, b, _ in filtered.pairs}
            self.assertTrue(any("a.pgm" in a or "a.pgm" in b
                                for a, b in kept))
            self.assertFalse(any("b.pgm" in a and "b_bright" in b
                                 or "b_bright" in a and "b.pgm" in b
                                 for a, b in kept))
            self.assertTrue(filtered.rejected_pairs)
            payload = filtered.to_dict()["verification_filter"]
            self.assertEqual(payload["neural_model"], "dinov2-small")
            self.assertEqual(payload["neural_max"], 0.5)

    def test_missing_embedding_keeps_pair_and_counts(self):
        with tempfile.TemporaryDirectory() as root:
            emb = self._dataset(root)
            del emb["test/b_bright.pgm"]
            report = scan(root, method="phash", threshold=10,
                          neural_embeddings=emb, verify_neural_max=0.5)
            self.assertGreaterEqual(report.neural_pairs_missing, 1)
            kept = {(a, b) for a, b, _ in report.pairs}
            self.assertTrue(any("b_bright" in a or "b_bright" in b
                                for a, b in kept))
            with self.assertRaises(ValueError):
                scan(root, verify_neural_max=0.5)
            with self.assertRaises(ValueError):
                scan(root, neural_embeddings={})
            with self.assertRaises(ValueError):
                scan(root, neural_embeddings=emb, verify_neural_max=3.0)

    def test_review_neural_order_and_weighted_rrf(self):
        with tempfile.TemporaryDirectory() as root:
            emb = self._dataset(root)
            report = scan(root, method="segment", threshold=8,
                          neural_embeddings=emb,
                          neural_model="dinov2-small")
            queue = build_review_queue(report, order="neural")
            measured = [i["neural_distance"] for i in queue
                        if i["neural_distance"] is not None]
            self.assertEqual(measured, sorted(measured))
            self.assertLess(queue[0]["neural_distance"], 0.01)
            rrf = build_review_queue(report, order="rrf")
            self.assertIn("neural_distance", rrf[0]["fusion_signals"])
            no_neural = build_review_queue(report, order="rrf",
                                           neural_weight=0)
            self.assertNotIn("neural_distance",
                             no_neural[0]["fusion_signals"])
            # embeddings supplied at queue time also work
            plain = scan(root, method="segment", threshold=8)
            queue2 = build_review_queue(plain, order="neural",
                                        neural_embeddings=emb)
            self.assertLess(queue2[0]["neural_distance"], 0.01)
            out = os.path.join(root, "review")
            export_review_queue(report, out, order="neural")
            with open(os.path.join(out, "review.csv"),
                      encoding="utf-8", newline="") as fh:
                rows = list(csv.DictReader(fh))
            self.assertIn("neural_distance", rows[0])
            self.assertNotEqual(rows[0]["neural_distance"], "")
            with open(os.path.join(out, "review.json"),
                      encoding="utf-8") as fh:
                data = json.load(fh)
            self.assertEqual(data["verify"]["neural_model"],
                             "dinov2-small")
            self.assertEqual(data["order"], "neural")

    def test_cli_scan_neural_and_calibrate_signal(self):
        with tempfile.TemporaryDirectory() as root:
            emb = self._dataset(root)
            emb_path = os.path.join(root, "emb.json")
            save_embeddings(emb_path, emb, model="dinov2-small")
            out = os.path.join(root, "review")
            rc = cli_main(["scan", root, "--method", "segment",
                           "--neural-embeddings", emb_path,
                           "--verify-neural", "0.5",
                           "--review-dir", out,
                           "--review-order", "neural",
                           "--review-include-rejected",
                           "--output", os.path.join(root, "r.md")])
            self.assertEqual(rc, 0)
            with open(os.path.join(out, "review.csv"),
                      encoding="utf-8", newline="") as fh:
                rows = list(csv.DictReader(fh))
            for row in rows:
                row["decision"] = (
                    "duplicate" if float(row["neural_distance"]) < 0.5
                    else "not_duplicate")
            filled = os.path.join(root, "filled.csv")
            with open(filled, "w", encoding="utf-8", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            cal = os.path.join(root, "cal.md")
            rc = cli_main(["review-calibrate", filled,
                           "--current-neural", "0.5",
                           "--output", cal])
            self.assertEqual(rc, 0)
            with open(cal, encoding="utf-8") as fh:
                text = fh.read()
            self.assertIn("neural_distance", text)
            self.assertIn("--verify-neural", text)
            with self.assertRaises(SystemExit):
                cli_main(["scan", root, "--verify-neural", "0.5"])


if __name__ == "__main__":
    unittest.main()
