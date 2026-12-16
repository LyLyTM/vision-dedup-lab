"""Scan a dataset folder for exact/near duplicates and split leakage.

Layout convention: if the first path component under the root is one of
train / val / valid / validation / test, it is treated as the split.
A near-duplicate pair spanning two different splits is reported as
*leakage* — the classic way benchmark scores get silently inflated.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .index import MultiIndex, UnionFind
from .hashes import format_hash, hash_image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp",
              ".pgm", ".ppm", ".tif", ".tiff"}
SPLIT_NAMES = {"train", "val", "valid", "validation", "test"}


@dataclass
class ImageRecord:
    path: str          # path relative to the scanned root
    split: Optional[str]
    hash_value: int


@dataclass
class ScanReport:
    root: str
    method: str
    threshold: int
    records: List[ImageRecord] = field(default_factory=list)
    pairs: List[Tuple[str, str, int]] = field(default_factory=list)
    clusters: List[List[str]] = field(default_factory=list)
    leakage: List[Tuple[str, str, int]] = field(default_factory=list)
    errors: List[Tuple[str, str]] = field(default_factory=list)

    def to_dict(self) -> dict:
        split_of = {r.path: r.split for r in self.records}
        return {
            "root": self.root,
            "method": self.method,
            "threshold": self.threshold,
            "image_count": len(self.records),
            "splits": {s: sum(1 for r in self.records if r.split == s)
                       for s in sorted({r.split for r in self.records if r.split})},
            "hashes": {r.path: format_hash(r.hash_value) for r in self.records},
            "near_duplicate_pairs": [
                {"a": a, "b": b, "distance": d,
                 "split_a": split_of.get(a), "split_b": split_of.get(b)}
                for a, b, d in self.pairs
            ],
            "clusters": self.clusters,
            "leakage_pairs": [
                {"a": a, "b": b, "distance": d,
                 "split_a": split_of.get(a), "split_b": split_of.get(b)}
                for a, b, d in self.leakage
            ],
            "errors": [{"path": p, "error": e} for p, e in self.errors],
        }

    def to_markdown(self) -> str:
        d = self.to_dict()
        lines = [
            "# Báo cáo quét trùng lặp ảnh / Image dedup report",
            "",
            f"- Thư mục / root: `{self.root}`",
            f"- Phương pháp / method: `{self.method}`, ngưỡng Hamming ≤ {self.threshold}",
            f"- Số ảnh / images: {d['image_count']}",
            f"- Split: {d['splits'] or 'không nhận diện được'}",
            f"- Cặp gần trùng / near-duplicate pairs: {len(self.pairs)}",
            f"- Cụm trùng / clusters: {len(self.clusters)}",
            f"- **Rò rỉ giữa các split / leakage pairs: {len(self.leakage)}**",
            "",
        ]
        if self.leakage:
            lines += ["## ⚠️ Rò rỉ train/val/test", "",
                      "| Ảnh A | Split | Ảnh B | Split | Khoảng cách |",
                      "|---|---|---|---|---|"]
            split_of = {r.path: r.split for r in self.records}
            for a, b, dist in self.leakage:
                lines.append(f"| `{a}` | {split_of.get(a)} | `{b}` | "
                             f"{split_of.get(b)} | {dist} |")
            lines.append("")
        if self.clusters:
            lines += ["## Cụm ảnh gần trùng", ""]
            for i, cluster in enumerate(self.clusters, 1):
                lines.append(f"{i}. " + ", ".join(f"`{p}`" for p in cluster))
            lines.append("")
        if self.errors:
            lines += ["## File không đọc được", ""]
            lines += [f"- `{p}`: {e}" for p, e in self.errors]
        return "\n".join(lines) + "\n"


def _split_of(rel_path: str) -> Optional[str]:
    first = rel_path.replace(os.sep, "/").split("/")[0].lower()
    return first if first in SPLIT_NAMES else None


def collect_images(root: str) -> List[str]:
    found = []
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in sorted(filenames):
            if os.path.splitext(name)[1].lower() in IMAGE_EXTS:
                found.append(os.path.relpath(os.path.join(dirpath, name), root))
    return sorted(found)


def scan(root: str, method: str = "phash", threshold: int = 10) -> ScanReport:
    report = ScanReport(root=root, method=method, threshold=threshold)
    tree = MultiIndex()
    uf = UnionFind()
    by_path: Dict[str, ImageRecord] = {}

    for rel in collect_images(root):
        try:
            value = hash_image(os.path.join(root, rel), method)
        except Exception as exc:  # keep scanning; report the bad file
            report.errors.append((rel, str(exc)))
            continue
        record = ImageRecord(path=rel, split=_split_of(rel), hash_value=value)
        report.records.append(record)
        by_path[rel] = record
        # Query before inserting so each unordered pair is emitted once.
        for other, dist in tree.search(value, threshold):
            pair = (other, rel, dist)
            report.pairs.append(pair)
            uf.union(other, rel)
            other_split = by_path[other].split
            if record.split and other_split and record.split != other_split:
                report.leakage.append(pair)
        tree.add(value, rel)

    report.pairs.sort(key=lambda p: (p[2], p[0], p[1]))
    report.leakage.sort(key=lambda p: (p[2], p[0], p[1]))
    report.clusters = sorted(uf.groups(), key=lambda g: (-len(g), g))
    return report
