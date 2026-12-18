"""Threshold calibration and transfer for verification distances (v0.25).

Every cut-off in this repo was calibrated on CIFAR-10/100 (32x32):
opponent coeffs=4/size=16 at 0.026 for planted crops (v0.14), 0.035
and 0.075 for full-frame cleanup (v0.19).  On Tiny ImageNet-200
(64x64, v0.24) those cut-offs kept 0 of the 271 segment-first
dirty-queue pairs.  Was that because the pairs were collisions, or
because the distance distribution itself moves with image size?

This module is the measuring instrument for that question.  Given
distance samples for known duplicates (positives: planted transforms
of real images, or human verdicts) and known non-duplicates
(negatives: random pairs, or verdicts), it computes:

* :func:`auc_lower_is_positive` -- separation, tie-aware;
* :func:`threshold_at_recall` / :func:`threshold_at_fpr` -- the
  order-statistic cut-offs for a recall or false-positive budget,
  with the achieved rate reported next to the target (order
  statistics on finite samples rarely hit the target exactly, and
  pretending otherwise is how cut-offs acquire false precision);
* :func:`bootstrap_threshold_ci` -- how much a recall-target
  threshold wobbles under resampling, so a "shift" between datasets
  can be compared against sampling noise;
* :func:`transfer_report` -- apply a threshold calibrated on one
  distribution to another and report what recall/FPR actually do.

Distances are "lower = more duplicate-like" throughout, matching
every verification signal in :mod:`vision_dedup.verify`.  Nothing
here assumes a parametric form; all estimates are empirical.
"""
from __future__ import annotations

import bisect
import math
import random
from dataclasses import dataclass
from typing import Dict, Sequence, Tuple


def _check_distances(name: str, values: Sequence[float]) -> list:
    vals = [float(v) for v in values]
    if not vals:
        raise ValueError(f"{name} distances must be non-empty")
    if any(not math.isfinite(v) for v in vals):
        raise ValueError(f"{name} distances must be finite")
    return vals


def quantile(values: Sequence[float], q: float) -> float:
    """Nearest-rank quantile: smallest value with at least ``q``
    of the sample at or below it.  ``q`` must be in (0, 1]."""
    vals = sorted(_check_distances("quantile input", values))
    if not 0.0 < q <= 1.0:
        raise ValueError(f"q must be in (0, 1], got {q}")
    rank = max(1, math.ceil(q * len(vals)))
    return vals[rank - 1]


def auc_lower_is_positive(positive: Sequence[float],
                          negative: Sequence[float]) -> float:
    """Mann-Whitney AUC where lower distance = more duplicate-like.

    1.0 means every positive is strictly below every negative;
    ties count one half.  0.5 is chance.
    """
    pos = _check_distances("positive", positive)
    neg = sorted(_check_distances("negative", negative))
    wins = 0.0
    for value in pos:
        lo = bisect.bisect_left(neg, value)
        hi = bisect.bisect_right(neg, value)
        wins += (len(neg) - hi) + 0.5 * (hi - lo)
    return wins / (len(pos) * len(neg))


def recall_at(positive: Sequence[float], threshold: float) -> float:
    """Fraction of positives at or below ``threshold``."""
    pos = _check_distances("positive", positive)
    return sum(1 for v in pos if v <= threshold) / len(pos)


def fpr_at(negative: Sequence[float], threshold: float) -> float:
    """Fraction of negatives at or below ``threshold``."""
    neg = _check_distances("negative", negative)
    return sum(1 for v in neg if v <= threshold) / len(neg)


def threshold_at_recall(positive: Sequence[float],
                        recall: float) -> float:
    """Smallest observed distance achieving at least ``recall``.

    This is the ``ceil(recall * n)``-th order statistic, so the
    achieved recall is ``ceil(recall * n) / n`` -- at or above the
    target, never below, and the gap is pure sample granularity.
    """
    if not 0.0 < recall <= 1.0:
        raise ValueError(f"recall must be in (0, 1], got {recall}")
    return quantile(positive, recall)


def threshold_at_fpr(negative: Sequence[float], fpr: float) -> float:
    """Largest observed distance whose FPR stays at or below ``fpr``.

    Returns ``-inf`` when even the smallest negative distance would
    exceed the budget (``fpr * n < 1``): no threshold on this sample
    can spend less than one false positive, and saying so beats
    returning a number that silently overspends.
    """
    neg = sorted(_check_distances("negative", negative))
    if not 0.0 <= fpr < 1.0:
        raise ValueError(f"fpr must be in [0, 1), got {fpr}")
    allowed = int(fpr * len(neg))
    if allowed < 1:
        return float("-inf")
    # Ties at the boundary count fully, so step back while the
    # value at the cut still has copies beyond the budget.
    cut = neg[allowed - 1]
    while allowed >= 1 and bisect.bisect_right(neg, cut) > int(
            fpr * len(neg)):
        allowed -= 1
        if allowed < 1:
            return float("-inf")
        cut = neg[allowed - 1]
    return cut


@dataclass(frozen=True)
class ThresholdCalibration:
    """Empirical cut-offs for one distance distribution pair."""

    n_positive: int
    n_negative: int
    auc: float
    positive_quantiles: Dict[float, float]
    negative_quantiles: Dict[float, float]
    # target recall -> (threshold, achieved recall, achieved FPR)
    by_recall: Dict[float, Tuple[float, float, float]]
    # target FPR -> (threshold, achieved recall, achieved FPR)
    by_fpr: Dict[float, Tuple[float, float, float]]
    youden_threshold: float
    youden_recall: float
    youden_fpr: float


def calibrate_from_distances(
        positive: Sequence[float], negative: Sequence[float],
        recall_targets: Sequence[float] = (0.75, 0.90, 0.95, 0.99),
        fpr_targets: Sequence[float] = (0.001, 0.01, 0.05),
        quantiles: Sequence[float] = (0.1, 0.25, 0.5, 0.75, 0.9),
        ) -> ThresholdCalibration:
    """Calibrate cut-offs from labelled distance samples."""
    pos = _check_distances("positive", positive)
    neg = _check_distances("negative", negative)
    by_recall = {}
    for target in recall_targets:
        thr = threshold_at_recall(pos, target)
        by_recall[target] = (thr, recall_at(pos, thr), fpr_at(neg, thr))
    by_fpr = {}
    for target in fpr_targets:
        thr = threshold_at_fpr(neg, target)
        by_fpr[target] = (thr, recall_at(pos, thr), fpr_at(neg, thr))
    # Youden's J over observed positive distances (the optimum of a
    # step function is attained at an observed value).
    best_thr, best_j = pos[0], -2.0
    neg_sorted = sorted(neg)
    for thr in sorted(set(pos)):
        j = recall_at(pos, thr) - bisect.bisect_right(
            neg_sorted, thr) / len(neg)
        if j > best_j:
            best_thr, best_j = thr, j
    return ThresholdCalibration(
        n_positive=len(pos), n_negative=len(neg),
        auc=auc_lower_is_positive(pos, neg),
        positive_quantiles={q: quantile(pos, q) for q in quantiles},
        negative_quantiles={q: quantile(neg, q) for q in quantiles},
        by_recall=by_recall, by_fpr=by_fpr,
        youden_threshold=best_thr,
        youden_recall=recall_at(pos, best_thr),
        youden_fpr=fpr_at(neg, best_thr))


def bootstrap_threshold_ci(positive: Sequence[float], recall: float,
                           reps: int = 1000, seed: int = 0,
                           level: float = 0.95) -> Tuple[float, float]:
    """Percentile bootstrap CI for :func:`threshold_at_recall`.

    Resamples the positive distances with replacement.  The width of
    this interval is the yardstick for "did the threshold really move
    between datasets, or is that sampling noise?".
    """
    pos = _check_distances("positive", positive)
    if reps < 10:
        raise ValueError(f"reps must be >= 10, got {reps}")
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must be in (0, 1), got {level}")
    if not 0.0 < recall <= 1.0:
        raise ValueError(f"recall must be in (0, 1], got {recall}")
    rng = random.Random(seed)
    n = len(pos)
    stats = []
    for _ in range(reps):
        sample = [pos[rng.randrange(n)] for _ in range(n)]
        stats.append(threshold_at_recall(sample, recall))
    tail = (1.0 - level) / 2.0
    return quantile(stats, tail), quantile(stats, 1.0 - tail)


@dataclass(frozen=True)
class TransferReport:
    """What a source-calibrated threshold does on a target sample."""

    threshold: float
    source_recall: float
    source_fpr: float
    target_recall: float
    target_fpr: float

    @property
    def recall_delta(self) -> float:
        return self.target_recall - self.source_recall

    @property
    def fpr_delta(self) -> float:
        return self.target_fpr - self.source_fpr


def transfer_report(threshold: float,
                    source_positive: Sequence[float],
                    source_negative: Sequence[float],
                    target_positive: Sequence[float],
                    target_negative: Sequence[float]) -> TransferReport:
    """Score one threshold on source and target distributions."""
    return TransferReport(
        threshold=threshold,
        source_recall=recall_at(source_positive, threshold),
        source_fpr=fpr_at(source_negative, threshold),
        target_recall=recall_at(target_positive, threshold),
        target_fpr=fpr_at(target_negative, threshold))


def threshold_calibration_to_markdown(
        calibration: ThresholdCalibration, title: str = "") -> str:
    """Render a calibration as a Markdown table."""
    lines = []
    if title:
        lines.append(f"### {title}")
        lines.append("")
    lines.append(
        f"positives {calibration.n_positive}, negatives "
        f"{calibration.n_negative}, AUC {calibration.auc:.3f}, "
        f"Youden threshold {calibration.youden_threshold:.4f} "
        f"(recall {calibration.youden_recall:.3f}, "
        f"FPR {calibration.youden_fpr:.4f})")
    lines.append("")
    lines.append("| target | threshold | recall | FPR |")
    lines.append("|---|---|---|---|")
    for target, (thr, rec, fpr) in sorted(calibration.by_recall.items()):
        lines.append(f"| recall {target:.2f} | {thr:.4f} | "
                     f"{rec:.3f} | {fpr:.4f} |")
    for target, (thr, rec, fpr) in sorted(calibration.by_fpr.items()):
        thr_text = "-inf" if thr == float("-inf") else f"{thr:.4f}"
        lines.append(f"| FPR {target:.3f} | {thr_text} | "
                     f"{rec:.3f} | {fpr:.4f} |")
    return "\n".join(lines) + "\n"


@dataclass(frozen=True)
class ImpliedDuplicate:
    """Duplicate fraction implied by a same-label proxy rate (v0.29).

    ``implied`` is the raw estimate ``(rate - base) / (1 - base)`` and
    may be negative when the observed rate sits below the random-pair
    floor -- that is evidence *against* duplicates, and clamping it to
    zero would hide how far below the floor the sample fell.  The
    interval is a Wilson score interval for the rate, mapped through
    the same linear transform, so it can also cross zero.
    """

    same_label: int
    total: int
    base_rate: float
    rate: float
    implied: float
    ci_low: float
    ci_high: float

    @property
    def consistent_with_zero(self) -> bool:
        """True when the interval includes no duplicates at all."""
        return self.ci_low <= 0.0 <= self.ci_high


def implied_duplicate_fraction(same_label: int, total: int,
                               base_rate: float,
                               z: float = 1.96) -> ImpliedDuplicate:
    """Estimate the duplicate fraction behind a same-label rate.

    Model: a fraction ``f`` of the candidate pairs are true
    duplicates (same label with probability 1) and the rest are
    collisions, same-label at the random-pair ``base_rate`` (1/n_classes
    for a balanced dataset, measured in v0.23/v0.24).  Then
    ``rate = f + (1 - f) * base_rate``, so
    ``f = (rate - base_rate) / (1 - base_rate)``.

    The point estimate alone misleads when the same-label count is
    single-digit (Tiny ImageNet v0.24: 7 of 271), so a Wilson interval
    (``z`` = 1.96 for ~95%) is always returned alongside.  The model
    itself breaks when duplicates carry *different* labels -- v0.24
    found all 27 exact Tiny duplicates did -- in which case this is a
    lower bound at best, never a measurement.
    """
    if total <= 0:
        raise ValueError(f"total must be > 0, got {total}")
    if not 0 <= same_label <= total:
        raise ValueError(
            f"same_label must be in [0, total], got {same_label}/{total}")
    if not 0.0 <= base_rate < 1.0:
        raise ValueError(f"base_rate must be in [0, 1), got {base_rate}")
    if z <= 0 or not math.isfinite(z):
        raise ValueError(f"z must be positive and finite, got {z}")
    rate = same_label / total
    denom = 1.0 + z * z / total
    centre = (rate + z * z / (2 * total)) / denom
    half = (z * math.sqrt(rate * (1.0 - rate) / total
                          + z * z / (4 * total * total)) / denom)
    scale = 1.0 - base_rate
    return ImpliedDuplicate(
        same_label=same_label, total=total, base_rate=base_rate,
        rate=rate, implied=(rate - base_rate) / scale,
        ci_low=(centre - half - base_rate) / scale,
        ci_high=(centre + half - base_rate) / scale)
