"""Read manual-review verdicts back and calibrate thresholds (v0.16).

v0.15 exports a review queue with empty ``decision``/``notes``
columns; this module closes the loop.  A reviewer fills ``decision``
with ``duplicate`` / ``not_duplicate`` / ``unsure`` (a few obvious
aliases are accepted, anything else is an error -- a typo must not
silently become a negative label), and ``calibrate_thresholds``
answers, from those labels alone:

* how good was the automatic verdict?  Confusion of kept/rejected
  status against the human label (precision / recall of the filter
  on the labelled subset);
* how separable is each signal (Hamming distance, embedding, nMAD,
  colour/opponent embedding)?  AUC with "smaller = duplicate",
  the Youden-optimal and F1-optimal cut-off, and the smallest
  cut-off reaching 90% / 95% / 100% recall of labelled duplicates;
* what should the next scan use?  Those cut-offs, ready to paste
  back as ``--threshold`` / ``--verify-*`` values.

Two honesty guards, because review labels are *not* a random sample:
unsure/unlabelled rows are counted but excluded from every rate, and
the result carries warnings when a class is missing or tiny, or when
labels cover only kept pairs (a risk-ordered top-k review cannot
estimate the filter's false-negative rate, and its precision is an
upper bound, not an estimate).  Calibration on a biased queue is
still useful -- it is just labelled as biased.
"""
from __future__ import annotations

import csv
import json
import os
from typing import Dict, List, Optional

SIGNALS = ("distance", "embedding_distance", "nmad16",
           "color_embedding_distance", "opponent_embedding_distance",
           "neural_distance")

_ALIASES = {
    "duplicate": "duplicate", "dup": "duplicate", "yes": "duplicate",
    "y": "duplicate", "true": "duplicate", "1": "duplicate",
    "leak": "duplicate", "leakage": "duplicate",
    "trùng": "duplicate", "trung": "duplicate",
    "not_duplicate": "not_duplicate", "not-duplicate": "not_duplicate",
    "no": "not_duplicate", "n": "not_duplicate",
    "false": "not_duplicate", "0": "not_duplicate",
    "fp": "not_duplicate", "false_positive": "not_duplicate",
    "không trùng": "not_duplicate", "khong trung": "not_duplicate",
    "unsure": "unsure", "unknown": "unsure", "?": "unsure",
    "maybe": "unsure", "không chắc": "unsure",
    "khong chac": "unsure",
}


def normalize_decision(value) -> str:
    """Canonical decision: duplicate / not_duplicate / unsure / ''."""
    if value is None:
        return ""
    text = str(value).strip().lower()
    if not text:
        return ""
    if text in _ALIASES:
        return _ALIASES[text]
    raise ValueError(
        f"decision không nhận diện được / unrecognised decision "
        f"{value!r}; dùng duplicate / not_duplicate / unsure")


def _number(value):
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _bool(value):
    if isinstance(value, bool):
        return value
    if value is None or value == "":
        return None
    return str(value).strip().lower() in ("true", "1", "yes")


def _normalise_row(row: dict, where: str) -> dict:
    verification = row.get("verification") or {}
    item = {
        "rank": row.get("rank"),
        "a": row.get("a"), "b": row.get("b"),
        "status": (str(row["status"]).strip().lower()
                   if row.get("status") else None),
        "cross_split": _bool(row.get("cross_split")),
        "split_a": row.get("split_a"), "split_b": row.get("split_b"),
        "leakage": _bool(row.get("leakage")),
        "notes": row.get("notes") or "",
    }
    for field in ("stratum", "stratum_size", "inclusion_probability",
                  "sampling_weight"):
        item[field] = _number(row.get(field))
    for signal in SIGNALS:
        value = row.get(signal)
        if value is None:
            value = verification.get(signal)
        item[signal] = _number(value)
    try:
        item["decision"] = normalize_decision(row.get("decision"))
    except ValueError as exc:
        raise ValueError(f"{where}: {exc}") from exc
    return item


def load_review_verdicts(path: str) -> List[dict]:
    """Load a filled-in ``review.csv`` or ``review.json``.

    Returns normalised items (see module docstring).  Duplicate
    ``(a, b)`` rows are an error: double-counting one pair would
    quietly weight the calibration toward it.
    """
    if path.endswith(".json"):
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        rows = data["items"] if isinstance(data, dict) else data
        items = [_normalise_row(r, f"item {i + 1}")
                 for i, r in enumerate(rows)]
    else:
        with open(path, encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        if rows and "decision" not in rows[0]:
            raise ValueError(
                "CSV không có cột decision / no decision column; "
                "đây có phải review.csv của --review-dir không?")
        items = [_normalise_row(r, f"dòng {i + 2}")
                 for i, r in enumerate(rows)]
    seen = set()
    for item in items:
        key = (item["a"], item["b"])
        if key in seen and item["a"] is not None:
            raise ValueError(f"cặp trùng lặp trong file verdict: {key}")
        seen.add(key)
    return items


def _auc(pos: List[float], neg: List[float]) -> float:
    """P(pos < neg) + 0.5*P(equal); smaller signal = duplicate."""
    wins = 0.0
    for p in pos:
        for n in neg:
            wins += 1.0 if p < n else 0.5 if p == n else 0.0
    return wins / (len(pos) * len(neg))


def _operating_point(pos, neg, threshold) -> dict:
    tp = sum(1 for v in pos if v <= threshold)
    fp = sum(1 for v in neg if v <= threshold)
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / len(pos) if pos else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if precision + recall else 0.0)
    return {"threshold": threshold, "kept": tp + fp, "tp": tp,
            "fp": fp, "precision": round(precision, 4),
            "recall": round(recall, 4), "f1": round(f1, 4)}


def _signal_report(pos: List[float], neg: List[float]) -> dict:
    candidates = sorted(set(pos + neg))
    points = [_operating_point(pos, neg, t) for t in candidates]
    youden = max(points, key=lambda p: (
        p["recall"] - (p["fp"] / len(neg) if neg else 0.0),
        p["precision"], -p["threshold"]))
    best_f1 = max(points, key=lambda p: (p["f1"], p["precision"],
                                         -p["threshold"]))
    at_recall = {}
    for target in (0.90, 0.95, 1.00):
        hit = next((p for p in points if p["recall"] >= target), None)
        at_recall[f"{target:.2f}"] = hit
    return {"n_duplicate": len(pos), "n_not_duplicate": len(neg),
            "auc": round(_auc(pos, neg), 4),
            "duplicate_max": max(pos), "not_duplicate_min": min(neg),
            "youden": youden, "best_f1": best_f1,
            "at_recall": at_recall}


def calibrate_thresholds(items: List[dict], *,
                         current: Optional[Dict[str, float]] = None
                         ) -> dict:
    """Calibrate cut-offs from labelled review items.

    ``current`` optionally maps signal -> cut-off in use, evaluated
    on the same labels so "keep or move?" is a number, not a guess.
    """
    labelled = [i for i in items
                if i.get("decision") in ("duplicate", "not_duplicate")]
    pos_all = [i for i in labelled if i["decision"] == "duplicate"]
    neg_all = [i for i in labelled
               if i["decision"] == "not_duplicate"]
    warnings = []
    if not pos_all or not neg_all:
        warnings.append(
            "chỉ có một lớp nhãn / single-class labels: AUC và "
            "cut-off tối ưu không xác định được, cần duyệt thêm cả "
            "cặp chắc chắn trùng và cặp chắc chắn không trùng")
    if 0 < min(len(pos_all), len(neg_all)) < 5:
        warnings.append(
            "lớp thiểu số < 5 cặp / minority class under 5 pairs: "
            "cut-off gợi ý rất nhạy với từng verdict, coi là hướng "
            "chỉnh chứ không phải ngưỡng chốt")
    statuses = {i.get("status") for i in labelled}
    if labelled and statuses <= {"kept"}:
        warnings.append(
            "nhãn chỉ phủ cặp đã giữ / labels cover kept pairs only "
            "(hàng đợi risk top-k điển hình): precision đo được là "
            "cận trên, không ước lượng được âm tính giả của bộ lọc "
            "-- duyệt thêm mẫu cặp bị loại (--review-include-rejected) "
            "để hiệu chuẩn recall")
    if labelled and statuses <= {"rejected"}:
        warnings.append(
            "nhãn chỉ phủ cặp bị loại / labels cover rejected pairs "
            "only: không ước lượng được precision của cặp đã giữ")

    confusion = None
    with_status = [i for i in labelled
                   if i.get("status") in ("kept", "rejected")]
    if with_status:
        tp = sum(1 for i in with_status if i["status"] == "kept"
                 and i["decision"] == "duplicate")
        fp = sum(1 for i in with_status if i["status"] == "kept"
                 and i["decision"] == "not_duplicate")
        fn = sum(1 for i in with_status if i["status"] == "rejected"
                 and i["decision"] == "duplicate")
        tn = sum(1 for i in with_status if i["status"] == "rejected"
                 and i["decision"] == "not_duplicate")
        confusion = {
            "kept_duplicate": tp, "kept_not_duplicate": fp,
            "rejected_duplicate": fn, "rejected_not_duplicate": tn,
            "precision": round(tp / (tp + fp), 4) if tp + fp else None,
            "recall": round(tp / (tp + fn), 4) if tp + fn else None,
        }

    signals = {}
    for signal in SIGNALS:
        pos = [i[signal] for i in pos_all if i.get(signal) is not None]
        neg = [i[signal] for i in neg_all if i.get(signal) is not None]
        if not pos or not neg:
            continue
        report = _signal_report(pos, neg)
        if current and current.get(signal) is not None:
            report["current"] = _operating_point(
                pos, neg, current[signal])
        signals[signal] = report

    return {
        "total": len(items), "labelled": len(labelled),
        "duplicate": len(pos_all), "not_duplicate": len(neg_all),
        "unsure": sum(1 for i in items
                      if i.get("decision") == "unsure"),
        "unlabelled": sum(1 for i in items
                          if not i.get("decision")),
        "filter_confusion": confusion,
        "signals": signals,
        "warnings": warnings,
    }


_CLI_FLAG = {"distance": "--threshold",
             "embedding_distance": "--verify-embedding",
             "nmad16": "--verify-nmad",
             "color_embedding_distance": "--verify-color-embedding",
             "opponent_embedding_distance":
             "--verify-opponent-embedding",
             "neural_distance": "--verify-neural"}


def calibration_to_markdown(result: dict) -> str:
    lines = [
        "# Hiệu chuẩn ngưỡng từ verdict duyệt tay / "
        "threshold calibration from review verdicts",
        "",
        f"- Tổng cặp: {result['total']} · đã nhãn: "
        f"{result['labelled']} (trùng {result['duplicate']}, "
        f"không trùng {result['not_duplicate']}) · unsure: "
        f"{result['unsure']} · chưa nhãn: {result['unlabelled']}",
    ]
    conf = result["filter_confusion"]
    if conf:
        lines.append(
            f"- Bộ lọc tự động trên tập đã nhãn: giữ-trùng "
            f"{conf['kept_duplicate']}, giữ-không-trùng "
            f"{conf['kept_not_duplicate']}, loại-trùng "
            f"{conf['rejected_duplicate']}, loại-không-trùng "
            f"{conf['rejected_not_duplicate']} → precision "
            f"{conf['precision']}, recall {conf['recall']}")
    for warning in result["warnings"]:
        lines.append(f"- ⚠️ {warning}")
    if result["signals"]:
        lines += ["",
                  "| Tín hiệu | AUC | Youden cut-off (P/R) | "
                  "F1 cut-off (P/R) | Cut-off @recall 0,95 (P) | "
                  "Hiện tại (P/R) |",
                  "|---|---|---|---|---|---|"]
        for signal, rep in result["signals"].items():
            y, f = rep["youden"], rep["best_f1"]
            r95 = rep["at_recall"]["0.95"]
            cur = rep.get("current")
            lines.append(
                f"| {signal} | {rep['auc']:.3f} | "
                f"≤{y['threshold']:g} ({y['precision']:.3f}/"
                f"{y['recall']:.3f}) | ≤{f['threshold']:g} "
                f"({f['precision']:.3f}/{f['recall']:.3f}) | "
                + (f"≤{r95['threshold']:g} ({r95['precision']:.3f})"
                   if r95 else "—")
                + " | "
                + (f"≤{cur['threshold']:g} ({cur['precision']:.3f}/"
                   f"{cur['recall']:.3f})" if cur else "—")
                + " |")
        lines += ["", "Gợi ý cho lần quét sau (Youden, trên tập đã "
                  "nhãn này):", ""]
        for signal, rep in result["signals"].items():
            lines.append(f"- `{_CLI_FLAG[signal]} "
                         f"{rep['youden']['threshold']:g}`")
    lines.append("")
    lines.append("Lưu ý: nhãn duyệt tay không phải mẫu ngẫu nhiên "
                 "của dataset — cut-off tối ưu trên hàng đợi thiên "
                 "lệch (risk top-k) sẽ thiên lệch theo. Duyệt thêm "
                 "mẫu cặp bị loại / cặp biên để hiệu chuẩn đáng tin.")
    return "\n".join(lines) + "\n"
