"""Benchmarks: hash robustness + BK-tree vs brute-force search.

Run:  PYTHONPATH=src python3 benchmarks/bench.py
Writes docs/benchmark-results.md and prints the same tables.
"""
from __future__ import annotations

import os
import random
import statistics
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

from synth import TRANSFORMS, make_image          # noqa: E402
from vision_dedup.index import BKTree, MultiIndex            # noqa: E402
from vision_dedup.hashes import HASHERS, hamming  # noqa: E402

N_IMAGES = 60
THRESHOLDS = [4, 6, 8, 10, 12]


def robustness() -> list[str]:
    bases = [make_image(seed=1000 + i) for i in range(N_IMAGES)]
    lines = ["## 1. Độ bền của hash trước biến đổi thường gặp", "",
             f"{N_IMAGES} ảnh gốc tổng hợp, mỗi ảnh tạo "
             f"{len(TRANSFORMS)} bản biến đổi (tổng "
             f"{N_IMAGES * len(TRANSFORMS)} cặp trùng thật). "
             "Cặp âm tính: mọi cặp ảnh gốc khác nhau.", ""]
    for method, hasher in HASHERS.items():
        base_hashes = [hasher(im) for im in bases]
        pos, neg = [], []
        per_transform: dict[str, list[int]] = {k: [] for k in TRANSFORMS}
        for i, im in enumerate(bases):
            for name, fn in TRANSFORMS.items():
                d = hamming(base_hashes[i], hasher(fn(im, 5000 + i)))
                pos.append(d)
                per_transform[name].append(d)
        for i in range(N_IMAGES):
            for j in range(i + 1, N_IMAGES):
                neg.append(hamming(base_hashes[i], base_hashes[j]))
        lines += [f"### `{method}`", "",
                  f"- Khoảng cách cặp trùng thật: trung bình "
                  f"{statistics.mean(pos):.2f}, lớn nhất {max(pos)}",
                  f"- Khoảng cách cặp khác nhau: trung bình "
                  f"{statistics.mean(neg):.2f}, nhỏ nhất {min(neg)}",
                  "",
                  "| Biến đổi | Khoảng cách trung bình | Lớn nhất |",
                  "|---|---|---|"]
        for name, ds in per_transform.items():
            lines.append(f"| {name} | {statistics.mean(ds):.2f} | {max(ds)} |")
        pos_no_crop = [d for name, ds in per_transform.items()
                       if name != "crop_shift" for d in ds]
        lines += ["", "| Ngưỡng | Recall (mọi biến đổi) | "
                  "Recall (trừ crop/shift) | False positive rate |",
                  "|---|---|---|---|"]
        for t in THRESHOLDS:
            recall = sum(1 for d in pos if d <= t) / len(pos)
            recall_nc = (sum(1 for d in pos_no_crop if d <= t)
                         / len(pos_no_crop))
            fpr = sum(1 for d in neg if d <= t) / len(neg)
            lines.append(f"| ≤ {t} | {recall:.3f} | {recall_nc:.3f} | "
                         f"{fpr:.4f} |")
        lines.append("")
    return lines


def search_speed() -> list[str]:
    lines = ["## 2. Tìm kiếm gần trùng: brute force vs BK-tree vs "
             "multi-index hashing", "",
              "Hash ngẫu nhiên 64-bit, truy vấn bán kính 10, "
              "đếm số lần tính khoảng cách Hamming để kiểm chứng.", "",
              "| n | Brute force | BK-tree | Multi-index | MI giảm "
              "so với brute | Thời gian MI | Thời gian brute |",
              "|---|---|---|---|---|---|---|"]
    rng = random.Random(42)
    for n in (1_000, 5_000, 20_000):
        hashes = [rng.getrandbits(64) for _ in range(n)]
        # Plant near-duplicates so queries actually have hits.
        for i in range(0, n, 10):
            h = hashes[i]
            for bit in rng.sample(range(64), 6):
                h ^= 1 << bit
            hashes.append(h)
        queries = hashes[:: max(1, len(hashes) // 200)][:200]

        tree = BKTree()
        for i, h in enumerate(hashes):
            tree.add(h, str(i))
        tree.distance_evals = 0
        t0 = time.perf_counter()
        bk_hits = [sorted(tree.search(q, 10)) for q in queries]
        bk_time = time.perf_counter() - t0
        bk_evals = tree.distance_evals / len(queries)

        t0 = time.perf_counter()
        bf_hits = [sorted((str(i), hamming(q, h))
                           for i, h in enumerate(hashes)
                           if hamming(q, h) <= 10) for q in queries]
        bf_time = time.perf_counter() - t0

        index = MultiIndex()
        for i, h in enumerate(hashes):
            index.add(h, str(i))
        t0 = time.perf_counter()
        mi_hits = [sorted(index.search(q, 10)) for q in queries]
        mi_time = time.perf_counter() - t0
        mi_evals = index.distance_evals / len(queries)

        assert bk_hits == bf_hits, "BK-tree và brute force cho kết quả khác nhau!"
        assert mi_hits == bf_hits, "Multi-index và brute force khác nhau!"
        lines.append(
            f"| {len(hashes):,} | {len(hashes):,} | {bk_evals:.1f} | "
            f"{mi_evals:.1f} | {len(hashes) / mi_evals:.0f}× | "
            f"{mi_time * 1000:.1f} ms | {bf_time * 1000:.1f} ms |")
    lines += ["",
              "Cả BK-tree và multi-index đều được đối chiếu khớp 100% "
              "với brute force trong chính benchmark này (assert): "
              "đây là tìm kiếm chính xác, không xấp xỉ.",
              "",
              "Nhận xét: khoảng cách Hamming giữa các hash 64-bit ngẫu "
              "nhiên tập trung quanh 32±4, nên cửa sổ cắt tỉa "
              "[d−r, d+r] của BK-tree ở r=10 chứa gần như mọi cạnh — "
              "BK-tree chỉ giảm ~1,3× số lần tính khoảng cách. "
              "Multi-index hashing khai thác nguyên lý ngăn kéo "
              "(pigeonhole) trên các khối 16-bit nên giảm hàng chục "
              "đến hàng trăm lần.", ""]
    return lines


def main() -> None:
    lines = ["# Kết quả benchmark — vision-dedup-lab", "",
             "Sinh tự động bằng `benchmarks/bench.py` (seed cố định, "
             "chạy lại được). Ảnh tổng hợp xác định theo seed; số liệu "
             "mang tính so sánh tương đối giữa các phương pháp.", ""]
    lines += robustness()
    lines += search_speed()
    text = "\n".join(lines)
    out = os.path.join(os.path.dirname(__file__), "..", "docs",
                       "benchmark-results.md")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(text)
    print(text)


if __name__ == "__main__":
    main()
