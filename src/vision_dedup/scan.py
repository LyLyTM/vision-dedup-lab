"""Scan a dataset folder for exact/near duplicates and split leakage.

Layout convention: if the first path component under the root is one of
train / val / valid / validation / test, it is treated as the split.
A near-duplicate pair spanning two different splits is reported as
*leakage* — the classic way benchmark scores get silently inflated.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .evidence import explain_pair
from .index import MultiIndex, UnionFind
from .hashes import (SEGMENT_WINDOWS, format_hash, hash_image,
                     hash_image_segments)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp",
              ".pgm", ".ppm", ".tif", ".tiff"}
SPLIT_NAMES = {"train", "val", "valid", "validation", "test"}


@dataclass
class ImageRecord:
    path: str          # path relative to the scanned root
    split: Optional[str]
    hash_value: int                       # global hash (first segment)
    segment_hashes: Tuple[int, ...] = ()  # full ladder, segment mode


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
    cache_path: Optional[str] = None
    cache_hits: int = 0    # hashes reused from the incremental cache
    cache_misses: int = 0  # hashes actually computed this scan

    def _evidence_of(self, a: str, b: str) -> Optional[dict]:
        """Evidence trail for a pair (segment mode only, else None)."""
        rec = {r.path: r for r in self.records}
        ra, rb = rec.get(a), rec.get(b)
        if ra is None or rb is None or not ra.segment_hashes \
                or not rb.segment_hashes:
            return None
        return explain_pair(ra.segment_hashes, rb.segment_hashes,
                            threshold=self.threshold).to_dict()

    def to_dict(self) -> dict:
        split_of = {r.path: r.split for r in self.records}
        return {
            "root": self.root,
            "method": self.method,
            "threshold": self.threshold,
            "image_count": len(self.records),
            "splits": {s: sum(1 for r in self.records if r.split == s)
                       for s in sorted({r.split for r in self.records if r.split})},
            "hashes": {
                r.path: ([format_hash(h) for h in r.segment_hashes]
                         if r.segment_hashes
                         else format_hash(r.hash_value))
                for r in self.records
            },
            "near_duplicate_pairs": [
                {"a": a, "b": b, "distance": d,
                 "split_a": split_of.get(a), "split_b": split_of.get(b),
                 "evidence": self._evidence_of(a, b)}
                for a, b, d in self.pairs
            ],
            "clusters": self.clusters,
            "leakage_pairs": [
                {"a": a, "b": b, "distance": d,
                 "split_a": split_of.get(a), "split_b": split_of.get(b),
                 "evidence": self._evidence_of(a, b)}
                for a, b, d in self.leakage
            ],
            "errors": [{"path": p, "error": e} for p, e in self.errors],
            "cache": ({"path": self.cache_path, "hits": self.cache_hits,
                       "misses": self.cache_misses}
                      if self.cache_path else None),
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
        ]
        if self.cache_path:
            lines.append(f"- Cache tăng dần / incremental cache: "
                         f"{self.cache_hits} dùng lại, "
                         f"{self.cache_misses} tính mới (`{self.cache_path}`)")
        lines += ["",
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
        evidence_lines = []
        for a, b, _dist in self.pairs:
            ev = self._evidence_of(a, b)
            if ev is not None:
                evidence_lines.append(f"- `{a}` ↔ `{b}`: {ev['summary']}")
        if evidence_lines:
            lines += ["## Bằng chứng biến đổi (evidence trail)", ""]
            lines += evidence_lines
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


# v2: segment ladder grew 17 -> 35 windows (edge strips, v0.4);
# older caches are ignored and recomputed, never silently reused.
CACHE_VERSION = 2


def _load_cache(cache_path: Optional[str], method: str) -> dict:
    """Read the incremental hash cache; anything unusable -> empty.

    A cache is an optimization, never a source of truth: a missing,
    corrupt, or method-mismatched file simply means "recompute".
    """
    if not cache_path:
        return {}
    try:
        with open(cache_path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return {}
    if (not isinstance(data, dict) or data.get("version") != CACHE_VERSION
            or data.get("method") != method
            or not isinstance(data.get("entries"), dict)):
        return {}
    return data["entries"]


def _save_cache(cache_path: str, method: str, entries: dict) -> None:
    """Write the cache atomically (tmp file + rename in same folder)."""
    parent = os.path.dirname(os.path.abspath(cache_path))
    os.makedirs(parent, exist_ok=True)
    tmp = cache_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump({"version": CACHE_VERSION, "method": method,
                   "entries": entries}, fh, ensure_ascii=False,
                   indent=1, sort_keys=True)
        fh.write("\n")
    os.replace(tmp, cache_path)


def scan(root: str, method: str = "phash", threshold: int = 10,
         cache_path: Optional[str] = None) -> ScanReport:
    """Scan `root` for near-duplicates.

    method: "ahash" | "dhash" | "phash" for a single global hash, or
    "segment" for crop-resistant segment hashing (35 window pHashes per
    image, distance = minimum over window pairs; threshold <= 8
    recommended — see hashes.SEGMENT_WINDOWS for the measured trade-off).
    Segment mode reuses the same exact multi-index: every window hash is
    indexed under a sub-id, so candidate generation stays exact and a
    pair is reported once, with its minimum window distance.

    With `cache_path`, hashes are cached in a JSON file keyed by relative
    path + file size + mtime (ns): re-scanning an unchanged dataset only
    stats files instead of decoding/hashing them, and only new or changed
    files are recomputed. Entries for deleted/unreadable files are
    pruned. The cache is per-method; switching method recomputes.
    Note the usual mtime caveat: a file rewritten with identical size
    *and* restored mtime would be treated as unchanged.
    """
    if method not in ("ahash", "dhash", "phash", "segment"):
        raise ValueError(f"unknown method {method!r}")
    report = ScanReport(root=root, method=method, threshold=threshold,
                        cache_path=cache_path)
    old_entries = _load_cache(cache_path, method)
    new_entries: dict = {}
    tree = MultiIndex()
    uf = UnionFind()
    by_path: Dict[str, ImageRecord] = {}

    for rel in collect_images(root):
        full = os.path.join(root, rel)
        try:
            st = os.stat(full)
            cached = old_entries.get(rel)
            hashes = None
            if (isinstance(cached, dict)
                    and cached.get("size") == st.st_size
                    and cached.get("mtime_ns") == st.st_mtime_ns
                    and isinstance(cached.get("hashes"), list)
                    and cached["hashes"]):
                try:
                    hashes = tuple(int(h, 16) for h in cached["hashes"])
                except (TypeError, ValueError):
                    hashes = None
            expected = len(SEGMENT_WINDOWS) if method == "segment" else 1
            if hashes is not None and len(hashes) == expected:
                report.cache_hits += 1
            else:
                hashes = (hash_image_segments(full) if method == "segment"
                          else (hash_image(full, method),))
                report.cache_misses += 1
            if cache_path:
                new_entries[rel] = {
                    "size": st.st_size, "mtime_ns": st.st_mtime_ns,
                    "hashes": [format_hash(h) for h in hashes]}
            segments = hashes if method == "segment" else ()
            value = hashes[0]
        except Exception as exc:  # keep scanning; report the bad file
            report.errors.append((rel, str(exc)))
            continue
        record = ImageRecord(path=rel, split=_split_of(rel),
                             hash_value=value, segment_hashes=segments)
        report.records.append(record)
        by_path[rel] = record
        # Query before inserting so each unordered pair is emitted once.
        # In segment mode several window pairs may hit the same image;
        # keep only the minimum distance per other image.
        best: Dict[str, int] = {}
        query_hashes = segments if segments else (value,)
        for q in query_hashes:
            for sub_id, dist in tree.search(q, threshold):
                other = sub_id.rsplit("#", 1)[0]
                if other not in best or dist < best[other]:
                    best[other] = dist
        for other, dist in best.items():
            pair = (other, rel, dist)
            report.pairs.append(pair)
            uf.union(other, rel)
            other_split = by_path[other].split
            if record.split and other_split and record.split != other_split:
                report.leakage.append(pair)
        for i, q in enumerate(query_hashes):
            tree.add(q, f"{rel}#{i}")

    report.pairs.sort(key=lambda p: (p[2], p[0], p[1]))
    report.leakage.sort(key=lambda p: (p[2], p[0], p[1]))
    report.clusters = sorted(uf.groups(), key=lambda g: (-len(g), g))
    if cache_path:
        _save_cache(cache_path, method, new_entries)
    return report
