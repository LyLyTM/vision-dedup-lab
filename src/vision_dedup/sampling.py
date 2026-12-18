"""Design-based review sampling + IPW calibration (v0.30).

v0.20 measured the problem: cut-offs calibrated from a score-selected
review sample are biased in both directions (risk top-40 Youden 0.088,
decile-stratified 0.806, full queue 0.550 on the same CIFAR-10 dirty
queue), because a reviewer who only labels the head of the queue
cannot estimate anything about its tail.  The fix is survey sampling,
not more labels of the same kind:

* ``stratified_review_sample`` splits the queue into score strata
  whose population shares grow geometrically toward the tail (ratio
  1.35 per stratum by default, so the head -- where duplicates live
  -- is sliced finest), draws a seeded random sample inside each
  stratum under a chosen allocation, and stamps every drawn pair with
  its ``inclusion_probability`` and ``sampling_weight`` (1/pi).  Every
  pair in the queue keeps a positive chance of being labelled -- the
  one property a top-k review structurally lacks.  Equal-size rank
  bands would make every allocation identical, which is why the
  bands are geometric: allocation is precisely the choice of how
  much to oversample the head.
* ``weighted_estimates`` then reads the filled-in verdicts back with
  Horvitz-Thompson / inverse-probability weighting: each labelled
  pair stands for ``weight`` queue pairs, so prevalence, precision /
  recall / FPR at a cut-off, weighted AUC and the weighted Youden
  cut-off estimate the *whole queue*, not the labelled subset.  The
  naive unweighted numbers are reported alongside so the size of the
  selection bias stays visible, plus the effective sample size
  (sum w)^2 / sum w^2, which is what the labels are actually worth
  after weighting.

Allocations: ``proportional`` (sample mirrors the queue; weights all
equal, i.e. plain random sampling with stratification insurance),
``equal`` (same labels per stratum; oversamples the head where
duplicates live, weights correct it back), ``sqrt`` (between the two).
The benchmark (bench_review_sampling) finds ``sqrt`` the best
default trade-off in both the CIFAR-like and Tiny-like regimes:
``equal`` finds more duplicates and estimates precision at a fixed
cut-off best, but its unequal weights cost ~40% of the effective
sample size and bias ratio estimates (AUC, recall) when duplicates
are rare; ``proportional`` keeps ESS but spends labels where nothing
is.  IPW is unbiased for totals (prevalence); ratios are only
approximately unbiased, and the approximation is worst exactly when
the positive class is rare and weights are unequal.  A stratum allocated zero labels is refused: pi = 0 for a
whole slice of the queue makes queue-wide estimation impossible, and
silently pretending otherwise is exactly the top-k failure.
"""
from __future__ import annotations

import math
import random
from typing import List, Optional, Sequence

ALLOCATIONS = ("proportional", "equal", "sqrt")


def _score(item: dict, score_key: str) -> float:
    value = item.get(score_key)
    if value is None or isinstance(value, bool):
        raise ValueError(
            f"cặp thiếu điểm {score_key!r} / pair has no {score_key!r} "
            "score; lấy mẫu phân tầng cần điểm cho mọi cặp")
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ValueError(
            f"điểm {score_key!r} không phải số: {value!r}") from None


def _allocate(sizes: List[int], budget: int, allocation: str) -> List[int]:
    """Largest-remainder allocation, capped at stratum size."""
    if allocation == "proportional":
        raw = [float(s) for s in sizes]
    elif allocation == "equal":
        raw = [1.0] * len(sizes)
    elif allocation == "sqrt":
        raw = [math.sqrt(s) for s in sizes]
    else:
        raise ValueError(
            f"allocation phải là một trong {ALLOCATIONS}, "
            f"không phải {allocation!r}")
    total_raw = sum(raw)
    quota = [budget * r / total_raw for r in raw]
    take = [min(size, int(q)) for size, q in zip(sizes, quota)]
    # Hand out the remainder by largest fractional part, respecting
    # caps; loop because a capped stratum frees labels for the rest.
    while sum(take) < budget:
        best, best_frac = None, -1.0
        for i, (size, q) in enumerate(zip(sizes, quota)):
            if take[i] < size and q - int(q) > best_frac:
                best, best_frac = i, q - int(q)
        if best is None:  # every stratum capped: budget > queue
            break
        take[best] += 1
        quota[best] = int(quota[best])  # do not win twice on one frac
    return take


def stratified_review_sample(items: Sequence[dict], *, budget: int,
                             score_key: str = "distance",
                             strata: int = 10,
                             allocation: str = "sqrt",
                             band_ratio: float = 1.35,
                             seed: int = 0) -> List[dict]:
    """Draw a stratified random review sample with known weights.

    Strata are rank bands of ``score_key`` (stratum 0 = smallest
    scores = most duplicate-like) whose sizes grow geometrically by
    ``band_ratio`` toward the tail (1.0 = equal bands).  Returns
    copies of the drawn items, in score order, each stamped with
    ``stratum``, ``stratum_size``, ``inclusion_probability`` and
    ``sampling_weight``.  Deterministic for a given ``seed``.
    """
    items = list(items)
    if not items:
        raise ValueError("hàng đợi rỗng / empty queue")
    if budget < 1:
        raise ValueError("budget phải >= 1")
    if strata < 1:
        raise ValueError("strata phải >= 1")
    strata = min(strata, len(items))
    if budget < strata:
        raise ValueError(
            f"budget {budget} < {strata} tầng: tầng nào cũng cần ít "
            "nhất 1 nhãn, nếu không xác suất vào mẫu của cả một lát "
            "hàng đợi bằng 0 và không ước lượng toàn hàng đợi được; "
            "tăng budget hoặc giảm strata")
    budget = min(budget, len(items))
    if band_ratio < 1.0:
        raise ValueError("band_ratio phải >= 1 (tầng đuôi không nhỏ "
                         "hơn tầng đầu)")
    order = sorted(range(len(items)),
                   key=lambda i: (_score(items[i], score_key), i))
    # Geometric rank bands: shares proportional to band_ratio**s,
    # largest-remainder rounded, every band at least one pair.
    shares = [band_ratio ** s for s in range(strata)]
    total_share = sum(shares)
    sizes = [max(1, int(len(items) * sh / total_share))
             for sh in shares]
    while sum(sizes) > len(items):
        i = max(range(strata), key=lambda j: sizes[j])
        sizes[i] -= 1
    while sum(sizes) < len(items):
        i = max(range(strata),
                key=lambda j: len(items) * shares[j] / total_share
                - sizes[j])
        sizes[i] += 1
    bands: List[List[int]] = []
    start = 0
    for size in sizes:
        bands.append(order[start:start + size])
        start += size
    take = _allocate([len(b) for b in bands], budget, allocation)
    if any(t == 0 for t in take):
        raise ValueError(
            "phân bổ để một tầng 0 nhãn / allocation starves a "
            "stratum; tăng budget hoặc giảm strata")
    rng = random.Random(seed)
    drawn = []
    for s, (band, k) in enumerate(zip(bands, take)):
        chosen = set(rng.sample(band, k)) if k < len(band) else set(band)
        pi = k / len(band)
        for i in band:
            if i in chosen:
                drawn.append({**items[i], "stratum": s,
                              "stratum_size": len(band),
                              "inclusion_probability": pi,
                              "sampling_weight": 1.0 / pi})
    return drawn


def _label(item: dict) -> Optional[bool]:
    decision = item.get("decision")
    if decision == "duplicate":
        return True
    if decision == "not_duplicate":
        return False
    label = item.get("label")
    if isinstance(label, bool):
        return label
    return None


def _weight(item: dict) -> float:
    weight = item.get("sampling_weight")
    if weight is None:
        pi = item.get("inclusion_probability")
        if pi is None:
            raise ValueError(
                "cặp đã nhãn thiếu sampling_weight/"
                "inclusion_probability; ước lượng IPW cần trọng số "
                "thiết kế của mọi cặp (xem stratified_review_sample)")
        weight = 1.0 / float(pi)
    weight = float(weight)
    if not math.isfinite(weight) or weight <= 0:
        raise ValueError(f"sampling_weight phải dương hữu hạn: {weight!r}")
    return weight


def weighted_estimates(items: Sequence[dict], *,
                       score_key: str = "distance",
                       threshold: Optional[float] = None) -> dict:
    """IPW (Horvitz-Thompson) queue-wide estimates from labelled pairs.

    ``items`` are the labelled sample (``decision`` or boolean
    ``label``, plus ``sampling_weight``).  Unlabelled/unsure rows are
    counted and excluded -- note that exclusion is only design-valid
    if non-response is unrelated to the label; the report says how
    many were dropped.  Returns estimated queue size, duplicate
    prevalence, effective sample size, weighted AUC (smaller score =
    duplicate), the weighted Youden cut-off, and -- when ``threshold``
    is given -- precision/recall/FPR at that cut-off, each next to
    its naive unweighted counterpart.
    """
    rows = []
    dropped = 0
    for item in items:
        label = _label(item)
        if label is None:
            dropped += 1
            continue
        rows.append((_score(item, score_key), label, _weight(item)))
    if not rows:
        raise ValueError("không có cặp nào đã nhãn để ước lượng")
    pos = [(s, w) for s, lab, w in rows if lab]
    neg = [(s, w) for s, lab, w in rows if not lab]
    w_total = sum(w for _, _, w in rows)
    w_pos = sum(w for _, w in pos)
    w_neg = sum(w for _, w in neg)
    ess = w_total * w_total / sum(w * w for _, _, w in rows)

    def confusion(thr: float, weighted: bool) -> dict:
        tp = sum((w if weighted else 1.0) for s, w in pos if s <= thr)
        fp = sum((w if weighted else 1.0) for s, w in neg if s <= thr)
        p_tot = w_pos if weighted else float(len(pos))
        n_tot = w_neg if weighted else float(len(neg))
        precision = tp / (tp + fp) if tp + fp else None
        recall = tp / p_tot if p_tot else None
        fpr = fp / n_tot if n_tot else None
        return {"threshold": thr, "tp": tp, "fp": fp,
                "precision": precision, "recall": recall, "fpr": fpr}

    result = {
        "labelled": len(rows), "dropped_unlabelled": dropped,
        "duplicate_labelled": len(pos), "not_duplicate_labelled": len(neg),
        "estimated_queue_size": w_total,
        "estimated_duplicates": w_pos,
        "prevalence": w_pos / w_total if w_total else None,
        "naive_prevalence": len(pos) / len(rows),
        "effective_sample_size": ess,
        "max_weight": max(w for _, _, w in rows),
        "score_key": score_key,
    }
    if pos and neg:
        wins = 0.0
        for ps, pw in pos:
            for ns, nw in neg:
                wins += pw * nw * (1.0 if ps < ns
                                    else 0.5 if ps == ns else 0.0)
        result["auc"] = wins / (w_pos * w_neg)
        naive_wins = sum(1.0 if ps < ns else 0.5 if ps == ns else 0.0
                         for ps, _ in pos for ns, _ in neg)
        result["naive_auc"] = naive_wins / (len(pos) * len(neg))
        candidates = sorted({s for s, _, _ in rows})
        best = None
        for thr in candidates:
            point = confusion(thr, weighted=True)
            j = point["recall"] - point["fpr"]
            key = (j, point["precision"] or 0.0, -thr)
            if best is None or key > best[0]:
                best = (key, {**point, "youden_j": j})
        result["youden"] = best[1]
        naive_best = None
        for thr in candidates:
            point = confusion(thr, weighted=False)
            j = point["recall"] - point["fpr"]
            key = (j, point["precision"] or 0.0, -thr)
            if naive_best is None or key > naive_best[0]:
                naive_best = (key, {**point, "youden_j": j})
        result["naive_youden"] = naive_best[1]
    else:
        result["auc"] = None
        result["naive_auc"] = None
        result["youden"] = None
        result["naive_youden"] = None
    if threshold is not None:
        result["at_threshold"] = confusion(threshold, weighted=True)
        result["naive_at_threshold"] = confusion(threshold,
                                                 weighted=False)
    return result


def _fmt(value, digits=3):
    return "—" if value is None else f"{value:.{digits}f}"


def weighted_to_markdown(result: dict) -> str:
    lines = [
        "# Ước lượng toàn hàng đợi từ mẫu duyệt phân tầng (IPW)",
        "",
        f"- Đã nhãn: {result['labelled']} cặp "
        f"({result['duplicate_labelled']} trùng / "
        f"{result['not_duplicate_labelled']} không trùng; "
        f"bỏ {result['dropped_unlabelled']} chưa nhãn/không chắc)",
        f"- Cỡ hàng đợi ước lượng: {result['estimated_queue_size']:.1f} "
        f"cặp, trùng ước lượng {result['estimated_duplicates']:.1f}",
        f"- Tỉ lệ trùng toàn hàng đợi: **{_fmt(result['prevalence'])}** "
        f"(ngây thơ trên mẫu đã nhãn: "
        f"{_fmt(result['naive_prevalence'])} — lệch chọn mẫu)",
        f"- Cỡ mẫu hiệu dụng sau trọng số: "
        f"{result['effective_sample_size']:.1f}/"
        f"{result['labelled']} (trọng số lớn nhất "
        f"{result['max_weight']:.1f})",
        f"- AUC `{result['score_key']}` có trọng số: "
        f"{_fmt(result['auc'])} (ngây thơ {_fmt(result['naive_auc'])})",
    ]
    if result.get("youden"):
        y, ny = result["youden"], result["naive_youden"]
        lines.append(
            f"- Cut-off Youden có trọng số: ≤ {y['threshold']:g} "
            f"(P {_fmt(y['precision'])}, R {_fmt(y['recall'])}, "
            f"FPR {_fmt(y['fpr'])}); ngây thơ ≤ {ny['threshold']:g} "
            f"(P {_fmt(ny['precision'])}, R {_fmt(ny['recall'])})")
    if result.get("at_threshold"):
        a, na = result["at_threshold"], result["naive_at_threshold"]
        lines.append(
            f"- Tại ngưỡng ≤ {a['threshold']:g}: P "
            f"{_fmt(a['precision'])}, R {_fmt(a['recall'])}, FPR "
            f"{_fmt(a['fpr'])} (ngây thơ P {_fmt(na['precision'])}, "
            f"R {_fmt(na['recall'])})")
    lines += [
        "",
        "Ước lượng IPW chỉ đúng khi mọi cặp trong hàng đợi đều có "
        "xác suất vào mẫu dương và trọng số ghi đúng thiết kế lấy "
        "mẫu; cặp chưa nhãn bị loại khỏi ước lượng nên nếu người "
        "duyệt bỏ qua cặp khó một cách hệ thống, ước lượng vẫn lệch.",
    ]
    return "\n".join(lines) + "\n"
