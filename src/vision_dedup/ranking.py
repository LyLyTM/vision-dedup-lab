"""Review-queue ranking quality, calibration, fusion (v0.20-v0.21).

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

# ---- signal fusion: one learned ordering from many signals (v0.21) ----
#
# v0.20 compared orderings one signal at a time and found no single
# signal dominates everywhere (luma wins the head, nMAD is more
# monotone in the tail, segment distance is a 5-step staircase).
# The obvious next step -- average the signals -- has two traps:
# raw scales are incomparable (Hamming bits vs embedding distance
# vs support counts), and weights fitted and scored on the same
# labelled queue flatter themselves.  So fusion here works on
# *rank percentiles* (0 = best in queue, 1 = worst, ties averaged),
# weights live on the simplex (non-negative, sum 1: a signal can be
# ignored, never inverted -- inversion would mean the signal's
# stated direction was wrong, which is a finding to report, not a
# weight to hide), and quality is reported out-of-fold: stratified
# folds, weights and the percentile reference distribution fitted
# on the training folds only, test pairs scored against that
# reference.  Equal-weight (Borda) and reciprocal-rank fusion are
# the no-learning baselines; the best single signal is reported
# with its selection bias noted (it was picked on the same labels).


def rank_percentiles(values: Sequence, *, reverse: bool = False
                     ) -> List[float]:
    """Rank percentile per value: 0 best, 1 worst, ties averaged.

    Smaller is better unless ``reverse``.  A single value is 0.0
    (it is trivially the best of its queue)."""
    vals = [_number(v, f"values[{i}]") for i, v in enumerate(values)]
    n = len(vals)
    if n <= 1:
        return [0.0] * n
    order = sorted(range(n), key=lambda i: vals[i], reverse=reverse)
    out = [0.0] * n
    start = 0
    while start < n:
        end = start
        while end + 1 < n and vals[order[end + 1]] == vals[order[start]]:
            end += 1
        pct = ((start + end) / 2.0) / (n - 1)
        for pos in range(start, end + 1):
            out[order[pos]] = pct
        start = end + 1
    return out


def _percentile_against(value: float, reference_sorted: List[float],
                        reverse: bool) -> float:
    """Percentile of ``value`` against a reference distribution.

    Fraction of reference values strictly better, plus half the
    ties -- the same convention as ``rank_percentiles`` but for a
    pair that was not in the reference queue (out-of-fold scoring
    must not let a test pair rank itself)."""
    import bisect
    lo = bisect.bisect_left(reference_sorted, value)
    hi = bisect.bisect_right(reference_sorted, value)
    better = (len(reference_sorted) - hi) if reverse else lo
    return (better + 0.5 * (hi - lo)) / len(reference_sorted)


def _fusion_rows(items, label_key, score_keys, reverse_keys):
    """Labelled, fully-scored rows + counts of what was excluded."""
    rows, unlabelled, missing = [], 0, 0
    for item in items:
        label = item.get(label_key)
        if label is None:
            unlabelled += 1
            continue
        label = _check_labels([label])[0]
        scores = []
        for key in score_keys:
            value = item.get(key)
            if value is None:
                scores = None
                break
            scores.append(_number(value, f"{key} của một cặp"))
        if scores is None:
            missing += 1
        else:
            rows.append((label, scores))
    return rows, unlabelled, missing


def fuse_scores(items: Sequence[dict], *, score_keys: Sequence[str],
                weights: Optional[dict] = None,
                reverse_keys: Sequence[str] = (),
                method: str = "weighted") -> List[Optional[float]]:
    """One fused score per item (smaller = review first).

    ``method="weighted"``: weighted mean of rank percentiles
    (``weights`` per signal, default equal; need not sum to 1).
    ``method="rrf"``: reciprocal-rank fusion, ``-sum w/(60+rank)``
    with average ranks for ties.  Items missing any signal score
    ``None`` -- counted by the caller, never silently imputed."""
    if method not in ("weighted", "rrf"):
        raise ValueError(f"method phải là weighted/rrf, nhận {method!r}")
    keys = list(score_keys)
    if not keys:
        raise ValueError("score_keys rỗng")
    w = []
    for key in keys:
        value = 1.0 if weights is None else weights.get(key, 0.0)
        value = _number(value, f"weights[{key!r}]")
        if value < 0:
            raise ValueError("trọng số gộp không được âm "
                             "(tín hiệu ngược chiều là phát hiện, "
                             "không phải trọng số)")
        w.append(value)
    if sum(w) <= 0:
        raise ValueError("tổng trọng số gộp phải dương")
    reverse = set(reverse_keys)
    columns = []
    for key in keys:
        present = [(i, item.get(key)) for i, item in enumerate(items)
                   if item.get(key) is not None]
        pct = rank_percentiles(
            [v for _, v in present], reverse=key in reverse)
        column = [None] * len(items)
        for (i, _), p in zip(present, pct):
            column[i] = p
        columns.append(column)
    present_counts = [sum(1 for v in col if v is not None)
                      for col in columns]
    out: List[Optional[float]] = []
    for i in range(len(items)):
        if any(col[i] is None for col in columns):
            out.append(None)
        elif method == "weighted":
            out.append(sum(wj * col[i]
                           for wj, col in zip(w, columns)) / sum(w))
        else:
            # percentile p over n present ~ rank p*(n-1)+1
            total = 0.0
            for wj, col, n_present in zip(w, columns, present_counts):
                rank = col[i] * max(n_present - 1, 0) + 1.0
                total += wj / (60.0 + rank)
            out.append(-total)
    return out


def _fit_weights(features, labels, *, iterations, prior):
    """Simplex weights by pointwise logistic loss + Adam.

    Model: P(duplicate) = sigmoid(scale * (bias - w . percentile)).
    ``w = softmax(theta)`` keeps weights non-negative and summing
    to 1; ``prior`` is an L2 pull of theta toward 0 (uniform
    weights), so a signal must earn its deviation from Borda.
    Deterministic: zero init, full-batch gradients."""
    m = len(features[0])
    theta = [0.0] * m
    bias = 0.5
    log_scale = math.log(6.0)
    params = theta + [bias, log_scale]
    mt = [0.0] * len(params)
    vt = [0.0] * len(params)
    n = len(labels)
    for step in range(1, iterations + 1):
        theta, bias, log_scale = params[:-2], params[-2], params[-1]
        peak = max(theta)
        exps = [math.exp(t - peak) for t in theta]
        total = sum(exps)
        w = [e / total for e in exps]
        scale = math.exp(log_scale)
        grad_w = [0.0] * m
        grad_bias = 0.0
        grad_log_scale = 0.0
        for feats, label in zip(features, labels):
            fused = sum(wj * fj for wj, fj in zip(w, feats))
            z = scale * (bias - fused)
            # sigmoid, overflow-safe
            prob = (1.0 / (1.0 + math.exp(-z)) if z >= 0
                    else math.exp(z) / (1.0 + math.exp(z)))
            err = (prob - (1.0 if label else 0.0)) / n
            grad_bias += err * scale
            grad_log_scale += err * z
            coeff = -err * scale
            for j in range(m):
                grad_w[j] += coeff * feats[j]
        mean_g = sum(wj * gj for wj, gj in zip(w, grad_w))
        grads = [wj * (gj - mean_g) + prior * tj
                 for wj, gj, tj in zip(w, grad_w, theta)]
        grads += [grad_bias, grad_log_scale]
        for j in range(len(params)):
            mt[j] = 0.9 * mt[j] + 0.1 * grads[j]
            vt[j] = 0.999 * vt[j] + 0.001 * grads[j] ** 2
            m_hat = mt[j] / (1.0 - 0.9 ** step)
            v_hat = vt[j] / (1.0 - 0.999 ** step)
            params[j] -= 0.05 * m_hat / (math.sqrt(v_hat) + 1e-8)
    theta = params[:-2]
    peak = max(theta)
    exps = [math.exp(t - peak) for t in theta]
    total = sum(exps)
    return [e / total for e in exps]


def _ordering_metrics(scores, labels, ks):
    order = sorted(range(len(labels)), key=lambda i: scores[i])
    ordered = [labels[i] for i in order]
    return {
        "average_precision": average_precision(ordered),
        "at_k": precision_recall_at_k(ordered, ks),
        "budget_for_recall": budget_for_recall(ordered),
    }


def fit_fusion_weights(items: Sequence[dict], *, label_key: str,
                       score_keys: Sequence[str],
                       reverse_keys: Sequence[str] = (),
                       ks: Sequence[int] = DEFAULT_KS,
                       folds: int = 5, iterations: int = 800,
                       prior: float = 0.02, seed: int = 20261218
                       ) -> dict:
    """Learn fusion weights, scored honestly out-of-fold.

    Only labelled items with every signal present take part
    (excluded counts are reported).  Folds are stratified and
    seeded; each fold's weights and percentile reference come
    from its training part only.  The returned ``weights`` are
    refitted on all rows for actual use; ``out_of_fold`` is the
    quality estimate to quote, ``in_sample`` shows the flattery
    gap.  Baselines (equal-weight Borda, RRF, best single) are
    scored on the full queue -- they fit nothing, except best
    single's selection, which is flagged."""
    import random
    keys = list(score_keys)
    if len(keys) < 2:
        raise ValueError("gộp tín hiệu cần ít nhất 2 tín hiệu")
    if len(set(keys)) != len(keys):
        raise ValueError("score_keys trùng lặp")
    if not isinstance(folds, int) or isinstance(folds, bool) \
            or folds < 2:
        raise ValueError("folds phải là số nguyên >= 2")
    if iterations < 1 or prior < 0:
        raise ValueError("iterations >= 1 và prior >= 0")
    ks = _check_ks(ks)
    reverse = set(reverse_keys)
    rows, unlabelled, missing = _fusion_rows(
        items, label_key, keys, reverse)
    labels = [r[0] for r in rows]
    positives = sum(labels)
    if positives < folds or len(labels) - positives < folds:
        raise ValueError(
            f"cần ít nhất {folds} cặp mỗi lớp để chia {folds} fold "
            f"(có {positives} dương / {len(labels) - positives} âm) "
            "-- hàng đợi nhãn một lớp không học trọng số được")
    raw = [r[1] for r in rows]

    def features_for(indices, reference=None):
        """Rank-percentile features; reference=None ranks within
        ``indices`` themselves, else against the reference rows."""
        cols = []
        for j, key in enumerate(keys):
            if reference is None:
                cols.append(rank_percentiles(
                    [raw[i][j] for i in indices],
                    reverse=key in reverse))
            else:
                ref = sorted(raw[i][j] for i in reference)
                cols.append([_percentile_against(
                    raw[i][j], ref, key in reverse) for i in indices])
        return [[cols[j][t] for j in range(len(keys))]
                for t in range(len(indices))]

    rng = random.Random(seed)
    fold_of = [0] * len(rows)
    for cls in (True, False):
        idx = [i for i, lab in enumerate(labels) if lab is cls]
        rng.shuffle(idx)
        for t, i in enumerate(idx):
            fold_of[i] = t % folds
    oof_scores = [None] * len(rows)
    fold_weights = []
    for fold in range(folds):
        train = [i for i in range(len(rows)) if fold_of[i] != fold]
        test = [i for i in range(len(rows)) if fold_of[i] == fold]
        w = _fit_weights(features_for(train),
                         [labels[i] for i in train],
                         iterations=iterations, prior=prior)
        fold_weights.append({k: round(wj, 4)
                             for k, wj in zip(keys, w)})
        for i, feats in zip(test, features_for(test, reference=train)):
            oof_scores[i] = sum(wj * fj for wj, fj in zip(w, feats))
    all_idx = list(range(len(rows)))
    weights = _fit_weights(features_for(all_idx), labels,
                           iterations=iterations, prior=prior)
    in_scores = [sum(wj * fj for wj, fj in zip(weights, feats))
                 for feats in features_for(all_idx)]

    def baseline(method, w=None):
        scores = fuse_scores(
            [{k: raw[i][j] for j, k in enumerate(keys)}
             for i in all_idx],
            score_keys=keys, weights=w, reverse_keys=reverse,
            method=method)
        return _ordering_metrics(scores, labels, ks)

    singles = {}
    for j, key in enumerate(keys):
        order = sorted(all_idx, key=lambda i: raw[i][j],
                       reverse=key in reverse)
        singles[key] = average_precision([labels[i] for i in order])
    best_key = max(keys, key=lambda k: singles[k])
    return {
        "n": len(rows), "unlabelled": unlabelled,
        "excluded_missing": missing, "positives": positives,
        "prevalence": round(positives / len(rows), 4),
        "score_keys": keys, "reverse_keys": sorted(reverse),
        "folds": folds, "ks": ks,
        "weights": {k: round(wj, 4) for k, wj in zip(keys, weights)},
        "fold_weights": fold_weights,
        "out_of_fold": _ordering_metrics(oof_scores, labels, ks),
        "in_sample": _ordering_metrics(in_scores, labels, ks),
        "baselines": {
            "equal_weight": baseline("weighted"),
            "rrf": baseline("rrf"),
            "best_single": {"key": best_key,
                            "average_precision": singles[best_key],
                            "selection_bias": True},
            "single_average_precision": singles,
        },
    }


def fusion_to_markdown(result: dict) -> str:
    """Human-readable fusion report (Vietnamese, like the CLI)."""
    ks = result["ks"]

    def row(name, metrics):
        cells = []
        for entry in metrics["at_k"]:
            p = ("—" if entry["precision"] is None
                 else f"{entry['precision']:.3f}")
            r = ("—" if entry["recall"] is None
                 else f"{entry['recall']:.3f}")
            cells.append(f"{p}/{r}")
        budget = metrics["budget_for_recall"]
        ap = metrics["average_precision"]
        return (f"| {name} | {'—' if ap is None else f'{ap:.3f}'} | "
                + " | ".join(cells)
                + f" | {budget['0.50']}/{budget['0.90']} |")

    lines = [
        "## Gộp tín hiệu xếp hạng (trọng số học từ nhãn)",
        "",
        f"{result['n']} cặp đủ nhãn + đủ tín hiệu "
        f"({result['positives']} trùng, tỉ lệ nền "
        f"{result['prevalence']}; loại {result['unlabelled']} chưa "
        f"nhãn, {result['excluded_missing']} thiếu tín hiệu). "
        "Điểm gộp = trung bình có trọng số của rank-percentile "
        "từng tín hiệu (0 tốt nhất); trọng số không âm, tổng 1. "
        f"Chất lượng trích dẫn là out-of-fold ({result['folds']} "
        "fold phân tầng, trọng số + phân phối tham chiếu chỉ học "
        "trên phần train của fold); in-sample chỉ để thấy khoảng "
        "tự khen. Best-single được chọn trên chính nhãn này nên "
        "lạc quan do chọn lựa.",
        "",
        "Trọng số học được: " + ", ".join(
            f"`{k}` {v:.3f}" for k, v in result["weights"].items())
        + ".",
        "",
        "| thứ tự | AP | " + " | ".join(f"P@{k}/R@{k}" for k in ks)
        + " | ngân sách R50/R90 |",
        "|---|---:|" + "---:|" * len(ks) + "---:|",
        row("gộp học trọng số (out-of-fold)", result["out_of_fold"]),
        row("gộp học trọng số (in-sample)", result["in_sample"]),
        row("gộp đều trọng số (Borda)",
            result["baselines"]["equal_weight"]),
        row("reciprocal-rank fusion", result["baselines"]["rrf"]),
    ]
    best = result["baselines"]["best_single"]
    lines.append(
        f"\nTín hiệu đơn tốt nhất: `{best['key']}` AP "
        f"{best['average_precision']:.3f} (chọn trên cùng nhãn -- "
        "lạc quan do chọn lựa). AP từng tín hiệu: " + ", ".join(
            f"`{k}` {v:.3f}" for k, v in
            result["baselines"]["single_average_precision"].items())
        + ".")
    return "\n".join(lines) + "\n"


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
