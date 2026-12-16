"""Tạo dataset demo có rò rỉ cố ý rồi quét thử.

Chạy:  PYTHONPATH=src python3 examples_demo.py
"""
from __future__ import annotations

import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "benchmarks"))

from synth import TRANSFORMS, crop_frac, make_image, write_pgm  # noqa: E402
from vision_dedup.scan import scan                  # noqa: E402


def main() -> None:
    root = tempfile.mkdtemp(prefix="vision-dedup-demo-")
    for split in ("train", "val", "test"):
        os.makedirs(os.path.join(root, split))
    for i in range(6):
        write_pgm(make_image(200 + i),
                  os.path.join(root, "train", f"img_{i}.pgm"))
    for i in range(3):
        write_pgm(make_image(300 + i),
                  os.path.join(root, "val", f"img_{i}.pgm"))
    for i in range(3):
        write_pgm(make_image(400 + i),
                  os.path.join(root, "test", f"img_{i}.pgm"))
    # Hai ảnh train bị "lọt" sang test dưới dạng biến đổi nhẹ.
    write_pgm(TRANSFORMS["noise_sigma8"](make_image(201), 7),
              os.path.join(root, "test", "leaked_1.pgm"))
    write_pgm(TRANSFORMS["contrast1.25"](make_image(204), 7),
              os.path.join(root, "test", "leaked_2.pgm"))
    # Một ảnh train bị crop tâm 78% rồi lọt sang test: pHash toàn cục
    # không thấy, segment hash (v0.2) bắt được.
    write_pgm(crop_frac(make_image(202), .11, .11, .89, .89),
              os.path.join(root, "test", "leaked_3_crop.pgm"))

    print(f"Dataset demo tại: {root}\n")
    print("=== pHash toàn cục (ngưỡng 10) ===")
    print(scan(root, method="phash", threshold=10).to_markdown())
    print("=== Segment hash chống crop (ngưỡng 8) ===")
    print(scan(root, method="segment", threshold=8).to_markdown())


if __name__ == "__main__":
    main()
