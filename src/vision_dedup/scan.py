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

from .evidence import explain_pair, window_name
from .index import MultiIndex, UnionFind
from .hashes import (format_hash, hamming, hash_image,
                     hash_image_segments, load_grayscale, load_rgb,
                     segment_ladder)
from .neural import cosine_distance
from .twostage import region_mad
from .verify import (region_opponent_embedding_distance,
                     region_color_embedding_distance,
                     region_embedding_distance)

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
    # v0.11 verification filter (segment mode only, opt-in): candidate
    # pairs are checked against the winning window pair's light DCT
    # embedding distance and/or normalized region MAD before they are
    # reported as pairs / leakage / clusters. Rejected candidates stay
    # in the report for audit instead of silently disappearing.
    verify_embedding_max: Optional[float] = None
    verify_nmad_max: Optional[float] = None
    verify_color_embedding_max: Optional[float] = None  # v0.12
    verify_opponent_embedding_max: Optional[float] = None  # v0.12
    verify_coeffs: int = 8  # v0.13 DCT block size for embedding checks
    verify_size: int = 32  # v0.14 window resize size for embedding checks
    segment_ladder_name: str = "standard"  # v0.28 standard|extended
    # v0.32 neural verifier: full-frame CLIP/DINO embeddings supplied
    # by the caller (path -> vector, keys are scan-relative paths).
    # Unlike the window checks above it needs no segment mode.
    # Embeddings without a cut-off still measure neural_distance on
    # every candidate pair (the review queue orders by it, v0.32);
    # a pair missing either embedding is kept and recorded, never
    # silently filtered by a measurement nobody took.
    neural_embeddings: Optional[dict] = None
    neural_model: Optional[str] = None
    verify_neural_max: Optional[float] = None
    neural_pairs_measured: int = 0
    neural_pairs_missing: int = 0
    candidates_before_verify: int = 0
    rejected_pairs: List[Tuple[str, str, int]] = field(default_factory=list)
    verification: Dict[Tuple[str, str], dict] = field(default_factory=dict)

    @property
    def windows(self):
        """Window ladder this scan hashed with (segment mode)."""
        return segment_ladder(self.segment_ladder_name)

    @property
    def classical_verification_enabled(self) -> bool:
        """Window-pair checks (segment mode only)."""
        return (self.verify_embedding_max is not None
                or self.verify_nmad_max is not None
                or self.verify_color_embedding_max is not None
                or self.verify_opponent_embedding_max is not None)

    @property
    def verification_enabled(self) -> bool:
        return (self.classical_verification_enabled
                or self.neural_embeddings is not None)

    def _evidence_of(self, a: str, b: str) -> Optional[dict]:
        """Evidence trail for a pair (segment mode only, else None)."""
        rec = {r.path: r for r in self.records}
        ra, rb = rec.get(a), rec.get(b)
        if ra is None or rb is None or not ra.segment_hashes \
                or not rb.segment_hashes:
            return None
        return explain_pair(ra.segment_hashes, rb.segment_hashes,
                            threshold=self.threshold,
                            windows=self.windows).to_dict()

    def to_dict(self) -> dict:
        split_of = {r.path: r.split for r in self.records}
        return {
            "root": self.root,
            "method": self.method,
            "threshold": self.threshold,
            "segment_ladder": (self.segment_ladder_name
                               if self.method == "segment" else None),
            "segment_windows": (len(self.windows)
                                if self.method == "segment" else None),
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
                 "evidence": self._evidence_of(a, b),
                 "verification": self.verification.get((a, b))}
                for a, b, d in self.pairs
            ],
            "clusters": self.clusters,
            "leakage_pairs": [
                {"a": a, "b": b, "distance": d,
                 "split_a": split_of.get(a), "split_b": split_of.get(b),
                 "evidence": self._evidence_of(a, b),
                 "verification": self.verification.get((a, b))}
                for a, b, d in self.leakage
            ],
            "verification_filter": ({
                "embedding_max": self.verify_embedding_max,
                "nmad16_max": self.verify_nmad_max,
                "color_embedding_max": self.verify_color_embedding_max,
                "opponent_embedding_max":
                    self.verify_opponent_embedding_max,
                "coeffs": self.verify_coeffs,
                "size": self.verify_size,
                "neural_model": self.neural_model,
                "neural_max": self.verify_neural_max,
                "neural_pairs_measured": self.neural_pairs_measured,
                "neural_pairs_missing": self.neural_pairs_missing,
                "candidates_before_verify": self.candidates_before_verify,
                "kept_pairs": len(self.pairs),
                "rejected_pairs": [
                    {"a": a, "b": b, "distance": d,
                     "split_a": split_of.get(a),
                     "split_b": split_of.get(b),
                     "verification": self.verification.get((a, b))}
                    for a, b, d in self.rejected_pairs],
            } if self.verification_enabled else None),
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
            f"- Phương pháp / method: `{self.method}`, ngưỡng Hamming ≤ {self.threshold}"
            + (f", thang cửa sổ / segment ladder: "
               f"`{self.segment_ladder_name}` ({len(self.windows)} cửa sổ)"
               if self.method == "segment" else ""),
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
        if self.verification_enabled:
            lines.append(
                f"- Kiểm chứng ứng viên / verification filter: "
                f"embedding ≤ {self.verify_embedding_max}, "
                f"nMAD16 ≤ {self.verify_nmad_max}, "
                f"embedding màu ≤ {self.verify_color_embedding_max}, "
                f"embedding opponent ≤ "
                f"{self.verify_opponent_embedding_max} "
                f"(hệ số DCT {self.verify_coeffs}×{self.verify_coeffs}, "
                f"resize {self.verify_size}×{self.verify_size}) — "
                f"{self.candidates_before_verify} ứng viên → "
                f"{len(self.pairs)} cặp giữ lại, "
                f"{len(self.rejected_pairs)} cặp bị loại")
            if self.neural_embeddings is not None:
                lines.append(
                    f"- Embedding thần kinh / neural verifier: "
                    f"model `{self.neural_model}`, ngưỡng ≤ "
                    f"{self.verify_neural_max}, đo được "
                    f"{self.neural_pairs_measured} cặp, thiếu embedding "
                    f"{self.neural_pairs_missing} cặp (thiếu thì giữ "
                    f"cặp, không lọc đoán)")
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
        if self.rejected_pairs:
            lines += ["## Cặp ứng viên bị loại bởi kiểm chứng "
                      "(rejected by verification)", "",
                      "| Ảnh A | Ảnh B | Segment | Embedding | nMAD16 | "
                      "Embedding màu |",
                      "|---|---|---|---|---|---|"]
            for a, b, dist in self.rejected_pairs:
                v = self.verification.get((a, b)) or {}
                lines.append(
                    f"| `{a}` | `{b}` | {dist} | "
                    f"{v.get('embedding_distance')} | "
                    f"{v.get('nmad16')} | "
                    f"{v.get('color_embedding_distance')} |")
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
# v3 (v0.28): the cache records the segment ladder; a v2 cache is
# still readable for the standard ladder (its only ladder), an
# extended scan never reuses standard hashes or vice versa.
CACHE_VERSION = 3


def _load_cache(cache_path: Optional[str], method: str,
                ladder: str = "standard") -> dict:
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
    if (not isinstance(data, dict)
            or data.get("version") not in (2, CACHE_VERSION)
            or data.get("method") != method
            or data.get("ladder", "standard") != ladder
            or not isinstance(data.get("entries"), dict)):
        return {}
    return data["entries"]


def _save_cache(cache_path: str, method: str, entries: dict,
                ladder: str = "standard") -> None:
    """Write the cache atomically (tmp file + rename in same folder)."""
    parent = os.path.dirname(os.path.abspath(cache_path))
    os.makedirs(parent, exist_ok=True)
    tmp = cache_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump({"version": CACHE_VERSION, "method": method,
                   "ladder": ladder, "entries": entries}, fh,
                  ensure_ascii=False,
                   indent=1, sort_keys=True)
        fh.write("\n")
    os.replace(tmp, cache_path)


def _verify_candidates(report: ScanReport,
                       candidates: List[Tuple[str, str, int]],
                       by_path: Dict[str, ImageRecord],
                       ) -> List[Tuple[str, str, int]]:
    """Apply the v0.11 embedding/nMAD filter to segment candidates.

    Pixels are loaded lazily, once per image that appears in a
    candidate pair -- the same lazy principle as the two-stage search.
    A pair whose pixels cannot be re-read is kept (verification is a
    filter, not a reason to hide a candidate) and the failure is
    recorded in its verification entry.
    """
    pixels: Dict[str, object] = {}
    rgb_pixels: Dict[str, object] = {}

    def load(rel: str):
        if rel not in pixels:
            try:
                pixels[rel] = load_grayscale(os.path.join(report.root, rel))
            except Exception as exc:  # kept pair, recorded below
                pixels[rel] = exc
        return pixels[rel]

    def load_colour(rel: str):
        if rel not in rgb_pixels:
            try:
                rgb_pixels[rel] = load_rgb(os.path.join(report.root, rel))
            except Exception as exc:
                rgb_pixels[rel] = exc
        return rgb_pixels[rel]

    kept: List[Tuple[str, str, int]] = []
    for a, b, dist in candidates:
        ra, rb = by_path[a], by_path[b]
        win_a = win_b = 0
        best = None
        for i, ha in enumerate(ra.segment_hashes):
            for j, hb in enumerate(rb.segment_hashes):
                d = hamming(ha, hb)
                if best is None or d < best:
                    best, win_a, win_b = d, i, j
        entry = {"window_a": window_name(win_a, report.windows),
                 "window_b": window_name(win_b, report.windows),
                 "embedding_distance": None, "nmad16": None,
                 "color_embedding_distance": None,
                 "opponent_embedding_distance": None,
                 "neural_distance": None,
                 "kept": True}
        ok = True
        # v0.32 neural verifier: full-frame cosine distance from
        # caller-supplied embeddings.  Missing on either side means
        # unmeasured -- the pair is kept and counted, because a
        # partial embedding file must not become a silent filter.
        if report.neural_embeddings is not None:
            vec_a = report.neural_embeddings.get(a)
            vec_b = report.neural_embeddings.get(b)
            if vec_a is None or vec_b is None:
                report.neural_pairs_missing += 1
            else:
                neural = cosine_distance(vec_a, vec_b)
                entry["neural_distance"] = round(neural, 6)
                report.neural_pairs_measured += 1
                if (report.verify_neural_max is not None
                        and neural > report.verify_neural_max):
                    ok = False
        if not report.classical_verification_enabled:
            entry["kept"] = ok
            report.verification[(a, b)] = entry
            if ok:
                kept.append((a, b, dist))
            else:
                report.rejected_pairs.append((a, b, dist))
            continue
        img_a, img_b = load(a), load(b)
        if isinstance(img_a, Exception) or isinstance(img_b, Exception):
            bad = img_a if isinstance(img_a, Exception) else img_b
            entry["error"] = f"không đọc lại được pixel: {bad}"
            # Pixel failure keeps the pair unless the neural check
            # already rejected it on a real measurement.
            entry["kept"] = ok
            report.verification[(a, b)] = entry
            if ok:
                kept.append((a, b, dist))
            else:
                report.rejected_pairs.append((a, b, dist))
            continue
        emb = region_embedding_distance(img_a, win_a, img_b, win_b,
                                        coeffs=report.verify_coeffs,
                                        size=report.verify_size,
                                        windows=report.windows)
        nmad = region_mad(img_a, win_a, img_b, win_b, size=16,
                          normalize=True, windows=report.windows)
        entry["embedding_distance"] = round(emb, 6)
        entry["nmad16"] = round(nmad, 4)
        if (report.verify_embedding_max is not None
                and emb > report.verify_embedding_max):
            ok = False
        if (report.verify_nmad_max is not None
                and nmad > report.verify_nmad_max):
            ok = False
        if (report.verify_color_embedding_max is not None
                or report.verify_opponent_embedding_max is not None):
            rgb_a, rgb_b = load_colour(a), load_colour(b)
            if isinstance(rgb_a, Exception) \
                    or isinstance(rgb_b, Exception):
                bad = rgb_a if isinstance(rgb_a, Exception) else rgb_b
                entry["error"] = f"không đọc lại được pixel màu: {bad}"
            else:
                if report.verify_color_embedding_max is not None:
                    colour = region_color_embedding_distance(
                        rgb_a, win_a, rgb_b, win_b,
                        coeffs=report.verify_coeffs,
                        size=report.verify_size,
                        windows=report.windows)
                    entry["color_embedding_distance"] = round(colour, 6)
                    if colour > report.verify_color_embedding_max:
                        ok = False
                if report.verify_opponent_embedding_max is not None:
                    opponent = region_opponent_embedding_distance(
                        rgb_a, win_a, rgb_b, win_b,
                        coeffs=report.verify_coeffs,
                        size=report.verify_size,
                        windows=report.windows)
                    entry["opponent_embedding_distance"] = \
                        round(opponent, 6)
                    if opponent > report.verify_opponent_embedding_max:
                        ok = False
        entry["kept"] = ok
        report.verification[(a, b)] = entry
        if ok:
            kept.append((a, b, dist))
        else:
            report.rejected_pairs.append((a, b, dist))
    return kept


def scan(root: str, method: str = "phash", threshold: int = 10,
         cache_path: Optional[str] = None,
         verify_embedding_max: Optional[float] = None,
         verify_nmad_max: Optional[float] = None,
         verify_color_embedding_max: Optional[float] = None,
         verify_opponent_embedding_max: Optional[float] = None,
         verify_coeffs: int = 8,
         verify_size: int = 32,
         segment_ladder_name: str = "standard",
         neural_embeddings: Optional[dict] = None,
         neural_model: Optional[str] = None,
         verify_neural_max: Optional[float] = None,
         ) -> ScanReport:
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

    v0.11 verification filter (segment mode only, opt-in): with
    ``verify_embedding_max`` and/or ``verify_nmad_max`` set, every
    candidate pair must also pass the winning window pair's light DCT
    embedding distance (cosine, 0..2) and/or normalized region MAD at
    16x16 before it counts as a pair / leakage / cluster member.
    Measured on CIFAR-10 (v0.10): segment <= 8 + nMAD16 <= 15 +
    embedding <= 0.072 kept 95% of the v0.9 rule's planted crops and
    cut 79 pairs to 19, all same-label -- but those thresholds are
    calibrated on 32x32 photos; recalibrate per dataset. Rejected
    candidates remain in the report (``rejected_pairs``) for audit.
    v0.12 adds ``verify_color_embedding_max`` (per-channel RGB DCT
    embedding; white-balance invariant) and
    ``verify_opponent_embedding_max`` (Y/R-G/B-Y planes; the strictest
    verifier on CIFAR-10 but rejects colour-edited duplicates --
    see benchmarks/bench_color_embedding_cifar10.py). RGB planes are
    loaded lazily, only for candidate images; grayscale sources
    degrade to luma planes. v0.13 adds ``verify_coeffs``: the DCT
    block size (2..32, default 8) shared by every embedding check --
    smaller blocks (e.g. 4) verify cheaper at some separation cost;
    thresholds must be recalibrated when it changes (see
    benchmarks/bench_coeffs_tradeoff.py). v0.14 adds ``verify_size``:
    the window resize size (coeffs..64, default 32) shared by every
    embedding check. Calibrated on CIFAR-10 (see
    benchmarks/bench_coeffs_cifar10.py): coeffs=4 at size=16 matches
    coeffs=8 at size=32 separation at ~1/3 the embedding cost, with
    its own thresholds; defaults stay 8/32 so existing thresholds
    keep their meaning. v0.28 adds ``segment_ladder_name``:
    "standard" (35 windows, default) or "extended" (76 windows,
    position grids that catch off-centre crops -- v0.26 recall@8
    0.255 -> 0.988 on CIFAR-10). Measured warning (v0.27): the
    extended ladder triples the unverified candidate queue
    (701 -> 2,116 pairs on the CIFAR-10 subset, same-label
    0.455 -> 0.362), so use it behind a verification filter
    (opponent <= 0.075 kept 29 pairs at same-label 0.966), never
    as a bare review queue. The cache records the ladder and
    recomputes on a switch; evidence/window names follow the
    ladder (grid windows named ``grid70@0.10,0.20``). v0.32 adds the
    neural verifier: ``neural_embeddings`` maps scan-relative paths
    to CLIP/DINO vectors (see ``vision_dedup.neural``; keys must
    match the relative paths in the report) and every candidate pair
    gets a full-frame ``neural_distance`` in its verification entry,
    in any method. ``verify_neural_max`` turns it into a filter;
    without it the distance is measured for review-queue ordering
    only. A pair missing either embedding is kept and counted in
    ``neural_pairs_missing`` -- a partial embedding file must never
    silently filter. Measured on CIFAR-10 (v0.31/v0.32): DINO
    distance orders the dirty queue at AP 0.935 vs 0.716 for the
    best classical fusion, but neural-close means same concept, not
    same image, so the cut-off needs per-dataset verdicts.
    """
    if not isinstance(verify_coeffs, int) \
            or isinstance(verify_coeffs, bool) \
            or not 2 <= verify_coeffs <= 32:
        raise ValueError("verify_coeffs must be an int in [2, 32]")
    if not isinstance(verify_size, int) \
            or isinstance(verify_size, bool) \
            or not verify_coeffs <= verify_size <= 64:
        raise ValueError(
            "verify_size must be an int in [verify_coeffs, 64]")
    if method not in ("ahash", "dhash", "phash", "segment"):
        raise ValueError(f"unknown method {method!r}")
    windows = segment_ladder(segment_ladder_name)  # validates name
    if segment_ladder_name != "standard" and method != "segment":
        raise ValueError(
            "segment_ladder_name='extended' needs method='segment'")
    if (verify_embedding_max is not None or verify_nmad_max is not None
            or verify_color_embedding_max is not None
            or verify_opponent_embedding_max is not None):
        if method != "segment":
            raise ValueError(
                "verification filter needs method='segment' "
                "(it compares the winning window pair)")
        if (verify_embedding_max is not None
                and not 0.0 <= verify_embedding_max <= 2.0):
            raise ValueError("verify_embedding_max must be in [0, 2]")
        if verify_nmad_max is not None and verify_nmad_max < 0.0:
            raise ValueError("verify_nmad_max must be >= 0")
        if (verify_color_embedding_max is not None
                and not 0.0 <= verify_color_embedding_max <= 2.0):
            raise ValueError(
                "verify_color_embedding_max must be in [0, 2]")
        if (verify_opponent_embedding_max is not None
                and not 0.0 <= verify_opponent_embedding_max <= 2.0):
            raise ValueError(
                "verify_opponent_embedding_max must be in [0, 2]")
    if verify_neural_max is not None:
        if neural_embeddings is None:
            raise ValueError(
                "verify_neural_max needs neural_embeddings "
                "(a cut-off without vectors filters nothing)")
        if not 0.0 <= verify_neural_max <= 2.0:
            raise ValueError("verify_neural_max must be in [0, 2]")
    if neural_embeddings is not None and not neural_embeddings:
        raise ValueError(
            "neural_embeddings rỗng / empty embedding mapping")
    report = ScanReport(root=root, method=method, threshold=threshold,
                        cache_path=cache_path,
                        verify_embedding_max=verify_embedding_max,
                        verify_nmad_max=verify_nmad_max,
                        verify_color_embedding_max=
                        verify_color_embedding_max,
                        verify_opponent_embedding_max=
                        verify_opponent_embedding_max,
                        verify_coeffs=verify_coeffs,
                        verify_size=verify_size,
                        segment_ladder_name=segment_ladder_name,
                        neural_embeddings=neural_embeddings,
                        neural_model=neural_model,
                        verify_neural_max=verify_neural_max)
    old_entries = _load_cache(cache_path, method, segment_ladder_name)
    new_entries: dict = {}
    tree = MultiIndex()
    uf = UnionFind()
    by_path: Dict[str, ImageRecord] = {}
    candidates: List[Tuple[str, str, int]] = []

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
            expected = len(windows) if method == "segment" else 1
            if hashes is not None and len(hashes) == expected:
                report.cache_hits += 1
            else:
                hashes = (hash_image_segments(full, windows=windows)
                          if method == "segment"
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
            candidates.append((other, rel, dist))
        for i, q in enumerate(query_hashes):
            tree.add(q, f"{rel}#{i}")

    candidates.sort(key=lambda p: (p[2], p[0], p[1]))
    report.candidates_before_verify = len(candidates)
    if report.verification_enabled:
        report.pairs = _verify_candidates(report, candidates, by_path)
        report.rejected_pairs.sort(key=lambda p: (p[2], p[0], p[1]))
    else:
        report.pairs = candidates
    for a, b, dist in report.pairs:
        uf.union(a, b)
        split_a, split_b = by_path[a].split, by_path[b].split
        if split_a and split_b and split_a != split_b:
            report.leakage.append((a, b, dist))
    report.leakage.sort(key=lambda p: (p[2], p[0], p[1]))
    report.clusters = sorted(uf.groups(), key=lambda g: (-len(g), g))
    if cache_path:
        _save_cache(cache_path, method, new_entries,
                    segment_ladder_name)
    return report
