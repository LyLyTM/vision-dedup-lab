"""Review-queue ranking quality and score calibration (v0.20).

v0.15 ordered the manual-review queue (``risk`` vs ``uncertainty``)
and v0.16 calibrated thresholds from the verdicts that came back,
but both were measured where the queue was already clean: on the
synthetic set the kept pairs contain no false positive, so every
sane ordering looks perfect.  The dirty region is where ordering
actually earns its keep -- e.g. unverified segment <= 8 candidates
on CIFAR-10, 701 pairs at same-label 0.455 (v0.9/v0.15) -- and
there the question is not "which threshold" but "given a reviewer
budget of k pairs, how many real duplicates does this ordering put
in front of them, and what does a given score value actually mean?"

This module answers both from labelled items (human verdicts, or a
proxy label such as same-class, clearly labelled as such by the
caller):

* ``precision_recall_at_k`` / ``average_precision`` /
  ``budget_for_recall`` -- ranking quality at reviewer budgets;
* ``calibration_bins`` -- empirical positive rate per score bin
  (explicit edges, or equal-count quantile bins), i.e. what a score
  *means* in this queue, which is what a threshold choice needs;
* ``evaluate_rankings`` -- every candidate ordering signal side by
  side (smaller score = more likely duplicate, unless the signal is
  listed in ``reverse_keys``), with missing scores counted, never
  silently dropped or treated as zero.

Ties keep input order (stable sort).  With a discrete signal such
as Hamming distance that means precision@k inside a tie block is
partly luck of the input order -- ``distinct_scores`` in the report
makes that visible instead of hiding it.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

DEFAULT_KS = (10, 20, 40, 80, 160)


def _check_labels(labels: Sequence) -> List[bool]:
    out = []
    for value in labels:
        if isinstance(value, bool):
            out.append(value)
        elif isinstance(value, int) and value in (0, 1):
            out.append(bool(value))
        else:
            raise ValueError(
                f"label phải là bool/0/1, nhận {value!r}")
    return out


def _check_ks(ks: Sequence[int]) -> List[int]:
    out = []
    for k in ks:
        if not isinstance(k, int) or isinstance(k, bool) or k < 1:
            raise ValueError(f"k phải là số nguyên dương, nhận {k!r}")
        if k not in out:
            out.append(k)
    if not out:
        raise ValueError("ks rỗng")
    return sorted(out)


def _number(value, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"{where}: điểm phải là số, nhận {value!r} "
            "(chuỗi số không tự ép kiểu -- kiểm tra cột dữ liệu)")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{where}: điểm không hữu hạn {value!r}")
    return value


def precision_recall_at_k(labels: Sequence,
                          ks: Sequence[int] = DEFAULT_KS) -> List[dict]:
    """Precision/recall of the first k ranked items, per budget k.

    ``labels`` is already in ranked order (True = duplicate).
    A budget larger than the queue reviews the whole queue:
    ``reviewed`` says how many items that actually was, and
    precision is over ``reviewed``, not over the requested k.
    Recall is ``None`` when there is no positive to find.
    """
    labels = _check_labels(labels)
    total_pos = sum(labels)
    rows = []
    for k in _check_ks(ks):
        reviewed = min(k, len(labels))
        tp = sum(labels[:reviewed])
        rows.append({
            "k": k,
            "reviewed": reviewed,
            "tp": tp,
            "precision": round(tp / reviewed, 4) if reviewed else None,
            "recall": (round(tp / total_pos, 4)
                       if total_pos else None),
        })
    return rows


def average_precision(labels: Sequence) -> Optional[float]:
    """Mean of precision@i over the positions of the positives.

    ``None`` when there is no positive (AP is undefined, not 0 --
    a queue with nothing to find must not read as a bad ranking).
    """
    labels = _check_labels(labels)
    total_pos = sum(labels)
    if not total_pos:
        return None
    tp = 0
    total = 0.0
    for i, label in enumerate(labels, 1):
        if label:
            tp += 1
            total += tp / i
    return round(total / total_pos, 4)


def budget_for_recall(labels: Sequence,
                      targets: Sequence[float] = (0.5, 0.9, 1.0)
                      ) -> Dict[str, Optional[int]]:
    """Smallest review budget reaching each recall target.

    ``None`` for a target the queue never reaches (including the
    no-positive case).  This is the number a reviewer actually
    feels: "to confirm 90% of the duplicates in this queue, read
    this many pairs".
    """
    labels = _check_labels(labels)
    total_pos = sum(labels)
    out: Dict[str, Optional[int]] = {}
    for target in targets:
        if not 0.0 < float(target) <= 1.0:
            raise ValueError(f"target recall phải trong (0, 1], "
                             f"nhận {target!r}")
        hit = None
        if total_pos:
            tp = 0
            for i, label in enumerate(labels, 1):
                tp += 1 if label else 0
                if tp / total_pos >= target:
                    hit = i
                    break
        out[f"{float(target):.2f}"] = hit
    return out


def calibration_bins(scores: Sequence, labels: Sequence, *,
                     edges: Optional[Sequence[float]] = None,
                     n_bins: int = 10) -> List[dict]:
    """Empirical positive rate per score bin.

    With ``edges``: bins are ``[lo, hi)`` except the last, which
    also includes its right edge; scores outside the edge range are
    an error (pass ``-inf``/``inf`` ends to catch everything --
    silently dropping out-of-range pairs would bias every rate).
    Without ``edges``: equal-count quantile bins over the sorted
    scores; tied scores may split across neighbouring bins, which
    the reported ``lo``/``hi`` make visible.
    """
    labels = _check_labels(labels)
    values = [_number(s, f"scores[{i}]") for i, s in enumerate(scores)]
    if len(values) != len(labels):
        raise ValueError("scores và labels lệch độ dài")
    if not values:
        return []
    groups: List[List[int]] = []
    bounds: List = []
    if edges is not None:
        edge_list = [float(e) for e in edges]
        if len(edge_list) < 2 or any(
                b <= a for a, b in zip(edge_list, edge_list[1:])):
            raise ValueError("edges phải tăng nghiêm ngặt, ít nhất 2 mốc")
        groups = [[] for _ in range(len(edge_list) - 1)]
        for i, value in enumerate(values):
            for b in range(len(edge_list) - 1):
                lo, hi = edge_list[b], edge_list[b + 1]
                if lo <= value < hi or (
                        b == len(edge_list) - 2 and value == hi):
                    groups[b].append(i)
                    break
            else:
                raise ValueError(
                    f"điểm {value} ngoài khoảng edges "
                    f"[{edge_list[0]}, {edge_list[-1]}]")
        bounds = [(edge_list[b], edge_list[b + 1])
                  for b in range(len(edge_list) - 1)]
    else:
        if not isinstance(n_bins, int) or isinstance(n_bins, bool) \
                or n_bins < 1:
            raise ValueError("n_bins phải là số nguyên dương")
        order = sorted(range(len(values)), key=lambda i: values[i])
        n_bins = min(n_bins, len(values))
        base, extra = divmod(len(values), n_bins)
        start = 0
        for b in range(n_bins):
            size = base + (1 if b < extra else 0)
            chunk = order[start:start + size]
            start += size
            groups.append(chunk)
            bounds.append((values[chunk[0]], values[chunk[-1]]))
    rows = []
    for (lo, hi), group in zip(bounds, groups):
        positives = sum(labels[i] for i in group)
        rows.append({
            "lo": lo, "hi": hi,
            "count": len(group),
            "positives": positives,
            "rate": (round(positives / len(group), 4)
                     if group else None),
            "mean_score": (round(sum(values[i] for i in group)
                                 / len(group), 6) if group else None),
        })
    return rows


def evaluate_rankings(items: Sequence[dict], *, label_key: str,
                      score_keys: Sequence[str],
                      ks: Sequence[int] = DEFAULT_KS,
                      n_bins: int = 10,
                      reverse_keys: Sequence[str] = ()) -> dict:
    """Compare ordering signals on labelled items.

    Items whose ``label_key`` is ``None`` are unlabelled: counted in
    ``unlabelled`` and excluded from every rate.  Per signal, items
    with a missing (``None``/absent) score are counted in
    ``missing`` and excluded from that signal only; a present but
    non-numeric score is an error, as in the cleanup sweep.
    Smaller score ranks first unless the key is in ``reverse_keys``.
    """
    ks = _check_ks(ks)
    labelled = []
    unlabelled = 0
    for item in items:
        label = item.get(label_key)
        if label is None:
            unlabelled += 1
        else:
            labelled.append(item)
    labels_all = _check_labels([it[label_key] for it in labelled])
    positives = sum(labels_all)
    signals = {}
    for key in score_keys:
        scored = []
        missing = 0
        for item, label in zip(labelled, labels_all):
            value = item.get(key)
            if value is None:
                missing += 1
            else:
                scored.append((_number(value, f"{key} của một cặp"),
                               label))
        reverse = key in reverse_keys
        scored.sort(key=lambda pair: pair[0], reverse=reverse)
        ordered = [label for _, label in scored]
        signals[key] = {
            "n": len(scored),
            "missing": missing,
            "reverse": reverse,
            "distinct_scores": len({s for s, _ in scored}),
            "positives": sum(ordered),
            "average_precision": average_precision(ordered),
            "at_k": precision_recall_at_k(ordered, ks),
            "budget_for_recall": budget_for_recall(ordered),
            "calibration": calibration_bins(
                [s for s, _ in scored], ordered, n_bins=n_bins),
        }
    return {
        "total": len(items),
        "labelled": len(labelled),
        "unlabelled": unlabelled,
        "positives": positives,
        "prevalence": (round(positives / len(labelled), 4)
                       if labelled else None),
        "ks": ks,
        "signals": signals,
    }


def ranking_to_markdown(result: dict) -> str:
    """Human-readable ranking report (Vietnamese, like the CLI)."""
    ks = result["ks"]
    lines = [
        "# Chất lượng thứ tự hàng đợi duyệt tay",
        "",
        f"{result['labelled']}/{result['total']} cặp có nhãn, "
        f"{result['positives']} trùng "
        f"(tỉ lệ nền {result['prevalence']}). "
        "P@k/R@k: độ chính xác / độ bao phủ trong k cặp đầu hàng đợi; "
        "AP: average precision; ngân sách R90: số cặp phải duyệt để "
        "chạm 90% cặp trùng. Thứ tự ngẫu nhiên kỳ vọng P@k = tỉ lệ "
        "nền và R@k = k/tổng.",
        "",
        "| tín hiệu xếp hạng | n | AP | "
        + " | ".join(f"P@{k}/R@{k}" for k in ks)
        + " | ngân sách R50/R90 |",
        "|---|---:|---:|" + "---:|" * len(ks) + "---:|",
    ]
    for key, sig in result["signals"].items():
        cells = []
        for row in sig["at_k"]:
            p = ("—" if row["precision"] is None
                 else f"{row['precision']:.3f}")
            r = ("—" if row["recall"] is None
                 else f"{row['recall']:.3f}")
            cells.append(f"{p}/{r}")
        budget = sig["budget_for_recall"]
        ap = ("—" if sig["average_precision"] is None
              else f"{sig['average_precision']:.3f}")
        lines.append(
            f"| `{key}`{' (đảo)' if sig['reverse'] else ''} "
            f"| {sig['n']} | {ap} | " + " | ".join(cells)
            + f" | {budget['0.50']}/{budget['0.90']} |")
    for key, sig in result["signals"].items():
        if sig["missing"]:
            lines.append(
                f"\n`{key}`: {sig['missing']} cặp thiếu điểm, "
                "không tính vào tín hiệu này.")
        if sig["distinct_scores"] < sig["n"]:
            lines.append(
                f"\n`{key}`: chỉ {sig['distinct_scores']} giá trị "
                f"điểm phân biệt trên {sig['n']} cặp -- P@k trong "
                "khối hoà điểm phụ thuộc thứ tự đầu vào.")
        lines += ["", f"## Hiệu chuẩn `{key}` (bin đều số lượng)",
                  "", "| khoảng điểm | cặp | trùng | tỉ lệ trùng |",
                  "|---|---:|---:|---:|"]
        for row in sig["calibration"]:
            rate = "—" if row["rate"] is None else f"{row['rate']:.3f}"
            lines.append(
                f"| {row['lo']:g} – {row['hi']:g} | {row['count']} "
                f"| {row['positives']} | {rate} |")
    return "\n".join(lines) + "\n"
