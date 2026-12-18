"""Manual-review queue export (v0.15).

A scan report is a list of scores; a human verdict needs the two
images side by side, the exact windows that matched, and a stable
order to work through.  ``export_review_queue`` turns a
:class:`~vision_dedup.scan.ScanReport` into a self-contained folder:

* ``index.html`` — side-by-side crops of the *explanation* window
  pair (the pair the evidence trail inferred the relation from, so a
  crop duplicate shows the shared region, not two different frames),
  with distance / splits / relation / verification numbers;
* ``review.csv`` — one row per pair with empty ``decision`` and
  ``notes`` columns for the reviewer to fill in;
* ``review.json`` — the same queue machine-readably, crop paths
  included;
* ``crops/NNNN_a.bmp`` / ``NNNN_b.bmp`` — 24-bit BMP crops written
  with the standard library only (no Pillow needed to *write*, and
  every browser renders BMP), resized to fit a box while keeping
  aspect ratio.

Three orderings, because they answer different questions:

* ``order="rrf"`` (default, v0.22) — the risk groups (kept
  cross-split, kept same-split, rejected cross-split, rejected
  same-split) with reciprocal-rank fusion of every
  duplicate-likelihood signal the queue actually carries (Hamming
  distance plus whichever verification distances are present on
  *every* pair) ordering *inside* each group.  The groups stay
  hard: a same-split exact duplicate must never outrank cross-split
  leakage just because its distance is 0 (a pure-fusion draft did
  exactly that and a test caught it).  Inside the leakage group --
  where v0.21 measured RRF beating both the best single signal
  and learned weights on the dirty CIFAR-10 queue -- fusion is the
  honest default.  A signal missing on some pairs is dropped from
  the fusion rather than imputed, and the signals used are
  recorded per item (``fusion_signals``).
* ``order="risk"`` — most likely leakage first: kept
  cross-split pairs, then kept same-split, then rejected cross-split,
  then rejected same-split; inside a group, smaller Hamming distance
  (then smaller embedding distance) first.  Work top-down to confirm
  the worst contamination first.
* ``order="neural"`` (v0.32) — hard groups, then full-frame
  CLIP/DINO cosine distance (measured by the scan or from
  ``neural_embeddings`` here), pairs without an embedding last in
  their group.  On the CIFAR-10 dirty queue DINO distance alone
  orders at AP 0.935 (v0.31) -- but neural-close means same
  concept, not same image, so this order surfaces semantic
  near-duplicates for a human to judge, it does not verdict them.
  In ``order="rrf"`` the neural distance joins the fusion at
  ``neural_weight`` (default 3) when present on every pair: equal
  weight measurably dilutes the strongest signal.
* ``order="uncertainty"`` — borderline pairs first: distance close
  to the Hamming threshold and verification values close to their
  cut-offs are where the automatic verdict is least trustworthy, so
  a human hour spent there changes the most decisions.  Cross-split
  still breaks ties toward leakage.

Rejected candidates (v0.11 verification filter) are excluded unless
``include_rejected=True`` — reviewing them audits the filter's false
negatives.  A crop that cannot be re-read is recorded as
``crop_error`` and the pair stays in the queue: a missing thumbnail
must never hide a candidate.
"""
from __future__ import annotations

import csv
import html
import json
import os
import struct
from typing import List, Optional, Tuple

from .hashes import crop_fraction, load_rgb, resize_bilinear
from .neural import cosine_distance
from .ranking import fuse_scores

Rect = Tuple[float, float, float, float]
FULL: Rect = (0.0, 0.0, 1.0, 1.0)

_ORDERS = ("rrf", "risk", "uncertainty", "neural")

# v0.32: weight of neural_distance inside the RRF fusion.  Equal
# weight dilutes the strongest signal (DINO alone AP 0.935 on the
# CIFAR-10 dirty queue, RRF classical+DINO w=1: 0.806, w=3: 0.887,
# w=5: 0.911, w=10: 0.927 -- benchmarks/bench_neural_queue.py).
# No weight beats ordering by neural distance alone; w=5 recovers
# most of the gap while the classical signals still break ties.
NEURAL_RRF_WEIGHT = 5.0

# Verification distances that can join the RRF fusion (smaller =
# more duplicate-like), in reporting order.
_FUSION_VERIFICATION_KEYS = ("embedding_distance", "nmad16",
                             "color_embedding_distance",
                             "opponent_embedding_distance")


def _uncertainty(report, distance: int, verification: Optional[dict]) -> float:
    """0 (certain) .. 1 (exactly on a decision boundary).

    Averages closeness to every boundary that decided this pair: the
    Hamming threshold and each enabled verification cut-off with a
    measured value.
    """
    parts = []
    scale = max(1, report.threshold)
    parts.append(max(0.0, 1.0 - abs(distance - report.threshold) / scale))
    if verification:
        for key, limit in (
                ("embedding_distance", report.verify_embedding_max),
                ("nmad16", report.verify_nmad_max),
                ("color_embedding_distance",
                 report.verify_color_embedding_max),
                ("opponent_embedding_distance",
                 report.verify_opponent_embedding_max)):
            value = verification.get(key)
            if value is not None and limit:
                parts.append(max(0.0, 1.0 - abs(value - limit) / limit))
    return sum(parts) / len(parts)


def build_review_queue(report, *, include_rejected: bool = False,
                       order: str = "rrf",
                       limit: Optional[int] = None,
                       neural_embeddings=None,
                       neural_weight: float = NEURAL_RRF_WEIGHT,
                       ) -> List[dict]:
    """Ordered review items for a scan report (no files written).

    ``neural_embeddings`` (path -> CLIP/DINO vector, v0.32) measures
    ``neural_distance`` on every pair; when the scan already measured
    it (``scan(neural_embeddings=...)``) that value is used and this
    parameter may stay None.  ``order="neural"`` sorts inside the
    hard kept/cross-split groups by neural distance, pairs without
    an embedding last within their group (never interleaved by
    guess).  In ``order="rrf"`` a neural distance present on every
    pair joins the fusion at ``neural_weight`` -- equal weight
    dilutes it (v0.31), so the default is weighted; set
    ``neural_weight=0`` to keep it out of the fusion entirely.
    """
    if order not in _ORDERS:
        raise ValueError(f"order must be one of {_ORDERS}, got {order!r}")
    if limit is not None and (not isinstance(limit, int)
                              or isinstance(limit, bool) or limit < 1):
        raise ValueError("limit must be a positive int or None")
    if neural_weight < 0:
        raise ValueError("neural_weight must be >= 0")
    split_of = {r.path: r.split for r in report.records}
    leakage = {(a, b) for a, b, _ in report.leakage}
    items = []
    groups = [("kept", report.pairs)]
    if include_rejected:
        groups.append(("rejected", report.rejected_pairs))
    for status, pairs in groups:
        for a, b, distance in pairs:
            cross = (split_of.get(a) is not None
                     and split_of.get(b) is not None
                     and split_of.get(a) != split_of.get(b))
            verification = report.verification.get((a, b))
            evidence = report._evidence_of(a, b)
            neural_distance = (verification or {}).get(
                "neural_distance")
            if neural_distance is None and neural_embeddings:
                vec_a = neural_embeddings.get(a)
                vec_b = neural_embeddings.get(b)
                if vec_a is not None and vec_b is not None:
                    neural_distance = round(
                        cosine_distance(vec_a, vec_b), 6)
            items.append({
                "a": a, "b": b,
                "split_a": split_of.get(a), "split_b": split_of.get(b),
                "distance": distance,
                "neural_distance": neural_distance,
                "status": status,
                "leakage": (a, b) in leakage,
                "cross_split": cross,
                "uncertainty": round(
                    _uncertainty(report, distance, verification), 4),
                "evidence": evidence,
                "verification": verification,
                "decision": "", "notes": "",
            })

    def embedding_of(item) -> float:
        v = item["verification"] or {}
        value = v.get("embedding_distance")
        return value if value is not None else float("inf")

    if order == "rrf":
        # Fuse only signals present on every pair: fuse_scores
        # scores a pair missing a signal as None, and silently
        # sinking those pairs would punish pairs for a measurement
        # nobody took.  Kept/cross-split are hard groups (below),
        # not fusion signals.
        rows = []
        for item in items:
            v = item["verification"] or {}
            row = {"distance": item["distance"],
                   "neural_distance": item["neural_distance"]}
            for keyname in _FUSION_VERIFICATION_KEYS:
                row[keyname] = v.get(keyname)
            rows.append(row)
        keys = ["distance"] + [
            k for k in _FUSION_VERIFICATION_KEYS
            if items and all(r[k] is not None for r in rows)]
        weights = {k: 1.0 for k in keys}
        if (neural_weight > 0 and items
                and all(r["neural_distance"] is not None
                        for r in rows)):
            keys.append("neural_distance")
            weights["neural_distance"] = neural_weight
        scores = fuse_scores(rows, score_keys=keys, weights=weights,
                             method="rrf") if items else []
        for item, score in zip(items, scores):
            item["fusion_score"] = round(score, 6)
            item["fusion_signals"] = list(keys)

        def key(item):
            group = (0 if item["status"] == "kept" and item["cross_split"]
                     else 1 if item["status"] == "kept"
                     else 2 if item["cross_split"] else 3)
            return (group, item["fusion_score"], item["distance"],
                    embedding_of(item), item["a"], item["b"])
    elif order == "risk":
        def key(item):
            group = (0 if item["status"] == "kept" and item["cross_split"]
                     else 1 if item["status"] == "kept"
                     else 2 if item["cross_split"] else 3)
            return (group, item["distance"], embedding_of(item),
                    item["a"], item["b"])
    elif order == "neural":
        # Pairs without an embedding go last in their group, ordered
        # among themselves by classical RRF -- measured best under
        # missing embeddings (50% missing: AP 0.715 vs 0.707 for
        # distance tie-break, 0.696 for dropping neural entirely;
        # benchmarks/bench_neural_queue.py).
        rows = []
        for item in items:
            v = item["verification"] or {}
            row = {"distance": item["distance"]}
            for keyname in _FUSION_VERIFICATION_KEYS:
                row[keyname] = v.get(keyname)
            rows.append(row)
        keys = ["distance"] + [
            k for k in _FUSION_VERIFICATION_KEYS
            if items and all(r[k] is not None for r in rows)]
        fallback = fuse_scores(rows, score_keys=keys,
                               method="rrf") if items else []
        for item, score in zip(items, fallback):
            item["_classical_rrf"] = score

        def key(item):
            group = (0 if item["status"] == "kept" and item["cross_split"]
                     else 1 if item["status"] == "kept"
                     else 2 if item["cross_split"] else 3)
            neural = item["neural_distance"]
            if neural is not None:
                return (group, 0, neural, item["distance"],
                        item["a"], item["b"])
            return (group, 1, item["_classical_rrf"],
                    item["distance"], item["a"], item["b"])
    else:
        def key(item):
            return (-item["uncertainty"],
                    0 if item["cross_split"] else 1,
                    0 if item["status"] == "kept" else 1,
                    item["a"], item["b"])
    items.sort(key=key)
    for item in items:
        item.pop("_classical_rrf", None)
    if limit is not None:
        items = items[:limit]
    for rank, item in enumerate(items, 1):
        item["rank"] = rank
    return items


def _fit_box(w: int, h: int, box: int) -> Tuple[int, int]:
    scale = min(1.0, box / max(w, h))
    return max(1, round(w * scale)), max(1, round(h * scale))


def _write_bmp(path: str, planes) -> None:
    """Write (R, G, B) float planes as a 24-bit BMP (bottom-up)."""
    r, g, b = planes
    h, w = len(r), len(r[0])
    row_bytes = (w * 3 + 3) & ~3
    data_size = row_bytes * h
    header = struct.pack("<2sIHHI", b"BM", 54 + data_size, 0, 0, 54)
    dib = struct.pack("<IiiHHIIiiII", 40, w, h, 1, 24, 0, data_size,
                      2835, 2835, 0, 0)
    pad = b"\x00" * (row_bytes - w * 3)
    with open(path, "wb") as fh:
        fh.write(header + dib)
        for y in range(h - 1, -1, -1):
            row = bytearray()
            for x in range(w):
                row += bytes((
                    max(0, min(255, round(b[y][x]))),
                    max(0, min(255, round(g[y][x]))),
                    max(0, min(255, round(r[y][x])))))
            fh.write(row + pad)


def _crop_planes(root: str, rel: str, rect: Rect, box: int):
    planes = load_rgb(os.path.join(root, rel))
    cropped = tuple(crop_fraction(p, *rect) for p in planes)
    h, w = len(cropped[0]), len(cropped[0][0])
    out_w, out_h = _fit_box(w, h, box)
    if (out_w, out_h) != (w, h):
        cropped = tuple(resize_bilinear(p, out_w, out_h)
                        for p in cropped)
    return cropped


def _rects_of(item: dict) -> Tuple[Rect, Rect, str, str]:
    evidence = item.get("evidence")
    if evidence:
        match = evidence["explanation_match"]
        return (tuple(match["rect_a"]), tuple(match["rect_b"]),
                match["window_a"], match["window_b"])
    return FULL, FULL, "full", "full"


def export_review_queue(report, out_dir: str, *,
                        include_rejected: bool = False,
                        order: str = "rrf",
                        limit: Optional[int] = None,
                        crop_box: int = 192,
                        neural_embeddings=None,
                        neural_model: Optional[str] = None,
                        neural_weight: float = NEURAL_RRF_WEIGHT,
                        ) -> List[dict]:
    """Write index.html + review.csv + review.json + crops/ to out_dir.

    Returns the queue items (with ``crop_a``/``crop_b`` relative paths
    or ``crop_error`` filled in).  ``crop_box`` is the longest crop
    side in pixels; smaller windows are never upscaled.
    """
    if not isinstance(crop_box, int) or isinstance(crop_box, bool) \
            or crop_box < 8:
        raise ValueError("crop_box must be an int >= 8")
    items = build_review_queue(report, include_rejected=include_rejected,
                               order=order, limit=limit,
                               neural_embeddings=neural_embeddings,
                               neural_weight=neural_weight)
    crops_dir = os.path.join(out_dir, "crops")
    os.makedirs(crops_dir, exist_ok=True)
    for item in items:
        rect_a, rect_b, win_a, win_b = _rects_of(item)
        item["window_a"], item["window_b"] = win_a, win_b
        for side, rel, rect in (("a", item["a"], rect_a),
                                ("b", item["b"], rect_b)):
            name = f"{item['rank']:04d}_{side}.bmp"
            try:
                planes = _crop_planes(report.root, rel, rect, crop_box)
                _write_bmp(os.path.join(crops_dir, name), planes)
                item[f"crop_{side}"] = f"crops/{name}"
            except Exception as exc:  # keep the pair, record the failure
                item[f"crop_{side}"] = None
                item.setdefault("crop_error", {})[side] = str(exc)

    with open(os.path.join(out_dir, "review.json"), "w",
              encoding="utf-8") as fh:
        json.dump({"root": report.root, "method": report.method,
                   "threshold": report.threshold,
                   "segment_ladder": getattr(
                       report, "segment_ladder_name", "standard"),
                   "verify": {
                       "embedding_max": report.verify_embedding_max,
                       "nmad16_max": report.verify_nmad_max,
                       "color_embedding_max":
                           report.verify_color_embedding_max,
                       "opponent_embedding_max":
                           report.verify_opponent_embedding_max,
                       "coeffs": report.verify_coeffs,
                       "size": report.verify_size,
                       "neural_model": neural_model or getattr(
                           report, "neural_model", None),
                       "neural_max": getattr(
                           report, "verify_neural_max", None),
                       "neural_weight": neural_weight},
                   "order": order,
                   "include_rejected": include_rejected,
                   "items": items}, fh, ensure_ascii=False, indent=2)
        fh.write("\n")

    fields = ["rank", "status", "leakage", "cross_split", "a", "split_a",
              "b", "split_b", "distance", "uncertainty", "fusion_score", "relation",
              "window_a", "window_b", "embedding_distance", "nmad16",
              "color_embedding_distance",
              "opponent_embedding_distance", "neural_distance",
              "crop_a", "crop_b", "decision", "notes"]
    with open(os.path.join(out_dir, "review.csv"), "w", encoding="utf-8",
              newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for item in items:
            v = item["verification"] or {}
            ev = item["evidence"] or {}
            writer.writerow({
                **{k: item.get(k) for k in fields},
                "relation": ev.get("relation"),
                "fusion_score": item.get("fusion_score"),
                "embedding_distance": v.get("embedding_distance"),
                "nmad16": v.get("nmad16"),
                "color_embedding_distance":
                    v.get("color_embedding_distance"),
                "opponent_embedding_distance":
                    v.get("opponent_embedding_distance"),
                "neural_distance": item.get("neural_distance"),
            })

    rows = []
    for item in items:
        ev = item["evidence"] or {}
        v = item["verification"] or {}
        meta = [f"#{item['rank']}", item["status"],
                "LEAKAGE" if item["leakage"] else
                ("cross-split" if item["cross_split"] else "same split"),
                f"distance {item['distance']}",
                f"uncertainty {item['uncertainty']:.2f}"]
        if item.get("fusion_score") is not None:
            meta.append(f"rrf {item['fusion_score']:.4f}")
        if ev.get("relation"):
            meta.append(ev["relation"])
        if v.get("embedding_distance") is not None:
            meta.append(f"embedding {v['embedding_distance']:.4f}")
        if v.get("nmad16") is not None:
            meta.append(f"nMAD16 {v['nmad16']:.1f}")
        if item.get("neural_distance") is not None:
            meta.append(f"neural {item['neural_distance']:.4f}")
        figures = []
        for side in ("a", "b"):
            crop = item.get(f"crop_{side}")
            img = (f'<img src="{html.escape(crop)}" alt="">' if crop
                   else '<div class="missing">crop lỗi / unavailable</div>')
            figures.append(
                f"<figure>{img}<figcaption>"
                f"{html.escape(str(item[side]))} "
                f"[{html.escape(str(item['split_' + side]))}] · "
                f"window {html.escape(item['window_' + side])}"
                f"</figcaption></figure>")
        summary = (f"<p>{html.escape(ev['summary'])}</p>"
                   if ev.get("summary") else "")
        rows.append(
            f"<section><h2>{html.escape(' · '.join(meta))}</h2>"
            f"<div class=\"pair\">{''.join(figures)}</div>{summary}"
            f"</section>")
    page = (
        "<!DOCTYPE html>\n<html lang=\"vi\"><head><meta charset=\"utf-8\">"
        "<title>Hàng đợi duyệt tay / manual review queue</title>"
        "<style>body{font-family:system-ui,sans-serif;margin:2rem}"
        ".pair{display:flex;gap:1rem;flex-wrap:wrap}"
        "figure{margin:0}img{max-width:192px;image-rendering:auto;"
        "border:1px solid #888}figcaption{font-size:.85em;max-width:220px;"
        "word-break:break-all}.missing{width:192px;height:120px;"
        "border:1px dashed #c00;display:flex;align-items:center;"
        "justify-content:center}section{border-top:1px solid #ccc;"
        "padding:1rem 0}</style></head><body>"
        "<h1>Hàng đợi duyệt tay / manual review queue</h1>"
        f"<p>{len(items)} cặp · method {html.escape(report.method)} · "
        f"ngưỡng ≤ {report.threshold} · thứ tự {html.escape(order)}. "
        "Điền verdict vào cột <code>decision</code> "
        "(<code>duplicate</code> / <code>not_duplicate</code> / "
        "<code>unsure</code>) và <code>notes</code> trong "
        "<code>review.csv</code>, rồi chạy <code>vision-dedup "
        "review-calibrate review.csv</code> để hiệu chuẩn ngưỡng.</p>"
        + "".join(rows) + "</body></html>\n")
    with open(os.path.join(out_dir, "index.html"), "w",
              encoding="utf-8") as fh:
        fh.write(page)
    return items
