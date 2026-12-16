"""Benchmark quét tăng dần: nguội vs ấm (cache) vs chỉ vài file đổi.

Chạy: PYTHONPATH=src python3 benchmarks/bench_incremental.py
Sinh 60 ảnh PGM tổng hợp trong thư mục tạm, quét segment hash 3 lần.
"""
from __future__ import annotations

import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

from synth import make_image, write_pgm  # noqa: E402
from vision_dedup.scan import scan  # noqa: E402

N = 60
CHANGED = 5


def timed(label, root, cache):
    t0 = time.perf_counter()
    report = scan(root, method="segment", threshold=8, cache_path=cache)
    dt = time.perf_counter() - t0
    print(f"{label:28s} {dt * 1000:8.1f} ms   "
          f"hits={report.cache_hits} misses={report.cache_misses} "
          f"pairs={len(report.pairs)}")
    return dt


def main() -> None:
    with tempfile.TemporaryDirectory() as root:
        os.makedirs(os.path.join(root, "train"))
        for i in range(N):
            write_pgm(make_image(1000 + i),
                      os.path.join(root, "train", f"img{i:03d}.pgm"))
        cache = os.path.join(root, "cache.json")
        cold = timed("quét nguội (chưa cache)", root, cache)
        warm = timed("quét lại (cache ấm)", root, cache)
        for i in range(CHANGED):
            path = os.path.join(root, "train", f"img{i:03d}.pgm")
            write_pgm(make_image(5000 + i), path)
            st = os.stat(path)
            os.utime(path, ns=(st.st_atime_ns,
                               st.st_mtime_ns + 1_000_000_000))
        incr = timed(f"quét lại ({CHANGED} file đổi)", root, cache)
        print(f"\nNhanh hơn: ấm {cold / warm:.1f}x, "
              f"tăng dần {cold / incr:.1f}x so với quét nguội "
              f"({N} ảnh, segment hash 17 cửa sổ/ảnh).")


if __name__ == "__main__":
    main()
