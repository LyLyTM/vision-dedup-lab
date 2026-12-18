"""v0.30 benchmark: how to spend a human-labelling budget.

v0.20 showed cut-offs calibrated from a score-selected review sample
are biased both ways.  This benchmark simulates dirty queues with
known ground truth in the two regimes measured so far -- CIFAR-like
(n=701, duplicate prevalence 0.455, opponent AUC ~0.65) and
Tiny-like (n=1,429, prevalence 0.022 implied, AUC ~0.70) -- and
spends labelling budgets of 40/80/160 five ways: risk top-k (naive
estimates on the labelled head), simple random, and stratified by
score decile under proportional / sqrt / equal allocation with IPW
(Horvitz-Thompson) estimates.  Scores are lognormal mixtures; the
truth each estimate is judged against is that rep's full queue.
200 reps per cell.
"""
from __future__ import annotations

import math
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from vision_dedup.sampling import (stratified_review_sample,  # noqa: E402
                                   weighted_estimates)

REPS = 200
BUDGETS = (40, 80, 160)
THRESHOLD = 0.075  # legacy opponent cut-off, v0.12/v0.27
REGIMES = {
    # name: (n, prevalence, dup median, neg median, log-sigma)
    "CIFAR-like": (701, 0.455, 0.15, 0.26, 1.0),
    "Tiny-like": (1429, 0.022, 0.12, 0.25, 1.0),
}
DESIGNS = ("topk-naive", "random", "strat-prop", "strat-sqrt",
           "strat-equal")


def make_queue(rng, n, prevalence, med_pos, med_neg, sigma):
    items = []
    for i in range(n):
        dup = rng.random() < prevalence
        median = med_pos if dup else med_neg
        score = math.exp(rng.gauss(math.log(median), sigma))
        items.append({"a": f"q{i}", "b": f"t{i}", "score": score,
                      "label": dup})
    return items


def truth(queue):
    full = [{**it, "sampling_weight": 1.0} for it in queue]
    est = weighted_estimates(full, score_key="score",
                             threshold=THRESHOLD)
    return {"prevalence": est["prevalence"], "auc": est["auc"],
            "youden_thr": est["youden"]["threshold"],
            "precision": est["at_threshold"]["precision"],
            "recall": est["at_threshold"]["recall"]}


def spend(queue, design, budget, seed):
    if design == "topk-naive":
        head = sorted(queue, key=lambda it: it["score"])[:budget]
        sample = [{**it, "sampling_weight": 1.0} for it in head]
    elif design == "random":
        sample = stratified_review_sample(
            queue, budget=budget, score_key="score", strata=1,
            allocation="proportional", seed=seed)
    else:
        sample = stratified_review_sample(
            queue, budget=budget, score_key="score", strata=10,
            allocation={"strat-prop": "proportional",
                        "strat-sqrt": "sqrt",
                        "strat-equal": "equal"}[design], seed=seed)
    return weighted_estimates(sample, score_key="score",
                              threshold=THRESHOLD)


def main() -> None:
    for name, (n, prev, med_pos, med_neg, sigma) in REGIMES.items():
        print(f"\n== {name}: n={n}, prevalence={prev}, "
              f"threshold={THRESHOLD}, {REPS} reps ==")
        # errors[budget][design][metric] = list of signed errors
        errors = {b: {d: {"prevalence": [], "auc": [],
                           "log_youden_thr": [], "precision": [],
                           "recall": [], "ess": [], "dup_found": []}
                      for d in DESIGNS} for b in BUDGETS}
        auc_truth, prev_truth = [], []
        for rep in range(REPS):
            rng = random.Random(10_000 + rep)
            queue = make_queue(rng, n, prev, med_pos, med_neg, sigma)
            t = truth(queue)
            auc_truth.append(t["auc"])
            prev_truth.append(t["prevalence"])
            for budget in BUDGETS:
                for design in DESIGNS:
                    est = spend(queue, design, budget,
                                seed=50_000 + rep)
                    e = errors[budget][design]
                    e["prevalence"].append(est["prevalence"]
                                           - t["prevalence"])
                    if est["auc"] is not None:
                        e["auc"].append(est["auc"] - t["auc"])
                        e["log_youden_thr"].append(
                            math.log(est["youden"]["threshold"]
                                     / t["youden_thr"]))
                    if est["at_threshold"]["precision"] is not None:
                        e["precision"].append(
                            est["at_threshold"]["precision"]
                            - t["precision"])
                    if est["at_threshold"]["recall"] is not None:
                        e["recall"].append(
                            est["at_threshold"]["recall"] - t["recall"])
                    e["ess"].append(est["effective_sample_size"])
                    e["dup_found"].append(est["duplicate_labelled"])
        print(f"truth: prevalence {sum(prev_truth)/REPS:.3f}, "
              f"AUC {sum(auc_truth)/REPS:.3f}")
        for budget in BUDGETS:
            print(f"\nbudget {budget}: bias / RMSE per design")
            print(f"{'design':<12} {'prev':>15} {'auc':>15} "
                  f"{'logYoudenThr':>15} {'prec@thr':>15} "
                  f"{'rec@thr':>15} {'ESS':>6} {'dup':>6}")
            for design in DESIGNS:
                e = errors[budget][design]
                cells = []
                for metric in ("prevalence", "auc", "log_youden_thr",
                               "precision", "recall"):
                    vals = e[metric]
                    if vals:
                        bias = sum(vals) / len(vals)
                        rmse = math.sqrt(sum(v * v for v in vals)
                                         / len(vals))
                        cells.append(f"{bias:+.3f}/{rmse:.3f}")
                    else:
                        cells.append("n/a")
                ess = sum(e["ess"]) / len(e["ess"])
                dup = sum(e["dup_found"]) / len(e["dup_found"])
                print(f"{design:<12} " + " ".join(
                    f"{c:>15}" for c in cells)
                    + f" {ess:>6.1f} {dup:>6.1f}")


if __name__ == "__main__":
    main()
