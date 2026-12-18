"""Turn review verdicts into a dataset cleanup plan (v0.17).

v0.15 exports a review queue, v0.16 calibrates thresholds from the
filled-in verdicts; this module answers the operational question:
*which files do I actually remove?*

Policy, deliberately conservative -- a plan is exported, nothing is
ever deleted by this tool:

* Only pairs a human labelled ``duplicate`` create removal edges by
  default.  ``include_kept=True`` additionally trusts unlabelled
  pairs the automatic filter kept, and those removals are marked
  ``unconfirmed`` so they can be audited separately.
* Duplicate edges form connected components (transitivity: A~B and
  B~C put A, B, C in one cluster even if A~C was never reviewed).
  Each component keeps exactly one representative and proposes
  removing the rest.
* The representative prefers the split you want to protect
  (``keep_split``, default ``train`` -- leakage is fixed by removing
  the val/test copy, not the training one), then higher duplicate
  degree, then lexicographic path, so the plan is deterministic.
* A ``not_duplicate`` verdict *inside* a duplicate component is a
  transitivity conflict: the labels cannot all be right, so the
  whole component is demoted to ``review`` and nothing in it is
  proposed for removal.
* ``unsure`` and unlabelled kept pairs that touch no duplicate
  component are listed as ``review`` pairs, never removals.

Export writes ``cleanup.csv`` (one row per file action),
``cleanup.json`` (full plan with evidence edges) and ``remove.txt``
(one path per line, confirmed removals only unless
``include_unconfirmed``) for tools like ``xargs rm`` / dataset
scripts -- after a human reads the plan.
"""
from __future__ import annotations

import csv
import json
import os
from typing import Dict, List, Optional

_SPLITS = ("train", "val", "valid", "validation", "test")


def _infer_split(path: str, given: Optional[str]) -> Optional[str]:
    if given:
        return str(given).strip().lower() or None
    first = str(path).replace(os.sep, "/").split("/")[0].lower()
    return first if first in _SPLITS else None


def build_cleanup_plan(items: List[dict], include_kept: bool = False,
                       keep_split: str = "train") -> dict:
    """Build a keep/remove/review plan from normalised verdict items.

    ``items`` are dicts as returned by
    :func:`vision_dedup.verdicts.load_review_verdicts` (``a``, ``b``,
    ``decision``, ``status``, optional ``split_a``/``split_b``).
    """
    keep_split = (keep_split or "train").strip().lower()
    parent: Dict[str, str] = {}
    split_of: Dict[str, Optional[str]] = {}
    degree: Dict[str, int] = {}
    dup_edges, conflict_candidates, review_pairs = [], [], []
    confirmed_nodes = set()

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: str, y: str) -> None:
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[max(rx, ry)] = min(rx, ry)

    for item in items:
        a, b = item.get("a"), item.get("b")
        if not a or not b or a == b:
            continue
        split_of.setdefault(a, _infer_split(a, item.get("split_a")))
        split_of.setdefault(b, _infer_split(b, item.get("split_b")))
        decision = item.get("decision") or ""
        edge = {"a": a, "b": b, "decision": decision,
                "status": item.get("status"),
                "cross_split": bool(item.get("cross_split"))}
        if decision == "duplicate" or (
                include_kept and not decision
                and item.get("status") == "kept"):
            edge["confirmed"] = decision == "duplicate"
            dup_edges.append(edge)
            union(a, b)
            degree[a] = degree.get(a, 0) + 1
            degree[b] = degree.get(b, 0) + 1
            if edge["confirmed"]:
                confirmed_nodes.update((a, b))
        elif decision == "not_duplicate":
            conflict_candidates.append(edge)
        else:  # unsure, or unlabelled and not trusted
            if decision == "unsure" or item.get("status") == "kept":
                review_pairs.append(edge)

    components: Dict[str, List[str]] = {}
    for node in list(parent):
        components.setdefault(find(node), []).append(node)

    conflicts: Dict[str, List[dict]] = {}
    for edge in conflict_candidates:
        a, b = edge["a"], edge["b"]
        if a in parent and b in parent and find(a) == find(b):
            conflicts.setdefault(find(a), []).append(edge)

    def rep_key(path: str):
        return (0 if split_of.get(path) == keep_split else 1,
                -degree.get(path, 0), path)

    # Group edges by component root once: scanning every edge for
    # every component is O(components x edges), which is the first
    # thing that breaks when a plan is built from a full-dataset
    # scan (tens of thousands of candidate pairs).
    edges_by_root: Dict[str, List[dict]] = {}
    for edge in dup_edges:
        edges_by_root.setdefault(find(edge["a"]), []).append(edge)

    actions, component_rows = [], []
    for idx, root in enumerate(
            sorted(components, key=lambda r: min(components[r])), 1):
        members = sorted(components[root])
        edges = edges_by_root.get(root, [])
        comp_conflicts = conflicts.get(root, [])
        representative = min(members, key=rep_key)
        component_rows.append({
            "id": idx, "members": members,
            "representative": representative,
            "splits": {m: split_of.get(m) for m in members},
            "edges": edges, "conflicts": comp_conflicts,
            "cross_split": len({split_of.get(m) for m in members
                                if split_of.get(m)}) > 1,
        })
        for member in members:
            if comp_conflicts:
                action, reason = "review", (
                    "xung đột nhãn: cặp not_duplicate nằm trong cụm "
                    "duplicate (transitivity conflict)")
            elif member == representative:
                action, reason = "keep", (
                    f"đại diện cụm (ưu tiên split {keep_split})")
            else:
                action = "remove"
                reason = ("trùng với đại diện cụm"
                          if member in confirmed_nodes
                          else "trùng theo cặp kept chưa duyệt tay")
            actions.append({
                "path": member, "action": action, "reason": reason,
                "component": idx, "split": split_of.get(member),
                "keep_instead": (representative
                                 if action == "remove" else None),
                "confirmed": member in confirmed_nodes,
            })

    touched = {row["path"] for row in actions}
    review_pairs = [e for e in review_pairs
                    if e["a"] not in touched or e["b"] not in touched]
    actions.sort(key=lambda r: (r["component"], r["path"]))
    summary = {
        "components": len(component_rows),
        "conflict_components": sum(1 for c in component_rows
                                   if c["conflicts"]),
        "keep": sum(1 for r in actions if r["action"] == "keep"),
        "remove": sum(1 for r in actions if r["action"] == "remove"),
        "remove_confirmed": sum(1 for r in actions
                                if r["action"] == "remove"
                                and r["confirmed"]),
        "remove_unconfirmed": sum(1 for r in actions
                                  if r["action"] == "remove"
                                  and not r["confirmed"]),
        "review_files": sum(1 for r in actions
                            if r["action"] == "review"),
        "review_pairs": len(review_pairs),
        "cross_split_components": sum(1 for c in component_rows
                                      if c["cross_split"]),
        "largest_component": max(
            (len(c["members"]) for c in component_rows), default=0),
        "files_in_components": sum(len(c["members"])
                                   for c in component_rows),
    }
    return {"policy": {"include_kept": include_kept,
                       "keep_split": keep_split},
            "summary": summary, "components": component_rows,
            "actions": actions, "review_pairs": review_pairs}


def cleanup_to_markdown(plan: dict) -> str:
    s = plan["summary"]
    lines = [
        "# Kế hoạch làm sạch dataset / cleanup plan",
        "",
        f"- Cụm trùng: {s['components']} "
        f"(cross-split: {s['cross_split_components']}, "
        f"xung đột nhãn: {s['conflict_components']})",
        f"- Giữ: {s['keep']} · Đề xuất loại: {s['remove']} "
        f"(đã duyệt tay: {s['remove_confirmed']}, "
        f"chưa duyệt: {s['remove_unconfirmed']}) · "
        f"Cần xem lại: {s['review_files']} file, "
        f"{s['review_pairs']} cặp",
        "",
        "Công cụ chỉ xuất kế hoạch, không xóa file. Đọc kỹ trước khi "
        "áp dụng `remove.txt`.",
        "",
    ]
    for comp in plan["components"]:
        flag = " ⚠ xung đột nhãn" if comp["conflicts"] else ""
        lines.append(f"## Cụm {comp['id']}{flag} — giữ "
                     f"`{comp['representative']}`")
        for member in comp["members"]:
            mark = "giữ" if member == comp["representative"] else "loại"
            if comp["conflicts"]:
                mark = "xem lại"
            lines.append(f"- [{mark}] `{member}` "
                         f"({comp['splits'].get(member) or '?'})")
        lines.append("")
    return "\n".join(lines)


def export_cleanup_plan(plan: dict, out_dir: str,
                        include_unconfirmed: bool = False) -> dict:
    """Write cleanup.csv / cleanup.json / remove.txt / cleanup.md."""
    os.makedirs(out_dir, exist_ok=True)
    paths = {name: os.path.join(out_dir, name) for name in
             ("cleanup.csv", "cleanup.json", "remove.txt", "cleanup.md")}
    with open(paths["cleanup.csv"], "w", newline="",
              encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["path", "action", "split", "component",
                            "keep_instead", "confirmed", "reason"])
        writer.writeheader()
        for row in plan["actions"]:
            writer.writerow({k: row.get(k) for k in writer.fieldnames})
    with open(paths["cleanup.json"], "w", encoding="utf-8") as fh:
        json.dump(plan, fh, ensure_ascii=False, indent=2)
    removals = [r["path"] for r in plan["actions"]
                if r["action"] == "remove"
                and (r["confirmed"] or include_unconfirmed)]
    with open(paths["remove.txt"], "w", encoding="utf-8") as fh:
        fh.write("".join(p + "\n" for p in removals))
    with open(paths["cleanup.md"], "w", encoding="utf-8") as fh:
        fh.write(cleanup_to_markdown(plan))
    return paths


def actions_by_split(plan: dict, action: str) -> Dict[str, int]:
    """Count plan actions of one kind per split (``?`` = unknown)."""
    counts: Dict[str, int] = {}
    for row in plan["actions"]:
        if row["action"] == action:
            key = row.get("split") or "?"
            counts[key] = counts.get(key, 0) + 1
    return counts


def sweep_cleanup_plans(items: List[dict], radii,
                        keep_split: str = "train",
                        include_kept: bool = False) -> List[dict]:
    """Build one cleanup plan per distance radius (v0.18).

    ``items`` are verdict dicts as in :func:`build_cleanup_plan`
    plus a numeric ``distance`` (hash Hamming distance, embedding
    distance, ...).  At radius ``r`` only items with
    ``distance <= r`` take part; items without a distance (a human
    verdict with no score attached) take part at every radius.

    Why sweep instead of picking one radius: duplicate edges are
    closed transitively, so removal counts do not grow smoothly
    with the radius -- past a percolation point, clusters merge
    into a giant component and one representative "keeps" while
    hundreds of unrelated files are proposed for removal, or a
    single ``not_duplicate`` conflict demotes the whole giant
    component to review.  The sweep makes that cliff visible
    before a radius is trusted with ``remove.txt``.

    Returns one row per radius: the plan summary plus
    ``remove_by_split`` / ``review_by_split`` counts and
    ``pairs_used``.
    """
    rows = sweep_cleanup_plans_by_threshold(
        items, radii, score_key="distance", keep_split=keep_split,
        include_kept=include_kept)
    for row in rows:
        row["radius"] = row.pop("threshold")
    return rows


def sweep_cleanup_plans_by_threshold(items: List[dict], thresholds,
                                     score_key: str = "distance",
                                     keep_split: str = "train",
                                     include_kept: bool = False
                                     ) -> List[dict]:
    """Build one cleanup plan per score threshold (v0.19).

    Generalises :func:`sweep_cleanup_plans` from an integer hash
    radius to any numeric score carried on the items -- an
    embedding distance (``opponent_embedding_distance``), an nMAD,
    a calibrated probability.  At threshold ``t`` only items with
    ``item[score_key] <= t`` take part; items without that score
    (a human verdict with no number attached) take part at every
    threshold, so a sweep over automatic scores never silently
    drops a pair a person already judged.

    The question this answers that a radius sweep cannot: a hash
    radius is a coarse staircase (CIFAR-10 pHash distances are all
    even, so the plan jumps from radius 8 to 10 with nothing in
    between), while a continuous score can be swept finely enough
    to see whether the percolation cliff is a property of the
    dataset or an artefact of the staircase -- and whether a
    better-ordered score (embedding distance orders pairs by
    actual similarity, not by which side of a median each DCT
    coefficient fell) pushes the cliff further out at the same
    removal count.

    Raises ``ValueError`` if a present score is not a real number
    (a string score from a hand-edited CSV would otherwise compare
    silently wrong in Python 2 style or crash mid-sweep).
    Returns one row per threshold, same shape as the radius sweep
    with ``threshold``/``score_key`` instead of ``radius``.
    """
    scored = []
    for item in items:
        value = item.get(score_key)
        if value is not None and not isinstance(value, (int, float)):
            raise ValueError(
                f"score {score_key!r} must be numeric, got {value!r}")
        scored.append((value, item))
    rows = []
    for threshold in thresholds:
        selected = [item for value, item in scored
                    if value is None or value <= threshold]
        plan = build_cleanup_plan(selected, include_kept=include_kept,
                                  keep_split=keep_split)
        row = {"threshold": threshold, "score_key": score_key,
               "pairs_used": len(selected)}
        row.update(plan["summary"])
        row["remove_by_split"] = actions_by_split(plan, "remove")
        row["review_by_split"] = actions_by_split(plan, "review")
        rows.append(row)
    return rows


def percolation_cliff(rows: List[dict],
                      metric: str = "largest_component") -> Optional[dict]:
    """Largest step-to-step jump of ``metric`` across a sweep (v0.19).

    ``rows`` are sweep rows in threshold order (either sweep
    flavour; the step label is read from ``threshold`` or
    ``radius``).  The cliff is the consecutive pair with the
    largest ratio ``after / before`` (ties broken by the larger
    absolute jump; a step from 0 counts as ratio ``after``, so
    0 -> 2 does not beat 74 -> 1,003), because percolation is
    multiplicative: a largest component going 74 -> 1,003 (x13.5)
    is the event, while the already-giant component growing
    1,003 -> 10,946 has a far larger delta but is just more of
    the same regime.  Sweep finely enough that no single step
    spans the whole small-cluster regime, or the ratio will
    (correctly, for that coarse sweep) crown that step instead.

    Returns ``None`` for fewer than two rows, else a dict with
    ``metric``, ``from_threshold``, ``to_threshold``, ``before``,
    ``after``, ``delta`` and ``ratio``.  Read it as "the threshold
    just before ``to_threshold`` is the last one whose plan still
    looks like the small-cluster regime" -- not as a recommended
    operating point, which also depends on precision at that
    threshold.
    """
    if len(rows) < 2:
        return None

    def label(row):
        return row.get("threshold", row.get("radius"))

    best = None
    for prev, cur in zip(rows, rows[1:]):
        before, after = prev[metric], cur[metric]
        ratio = after / before if before else float(after)
        candidate = {"metric": metric,
                     "from_threshold": label(prev),
                     "to_threshold": label(cur),
                     "before": before, "after": after,
                     "delta": after - before, "ratio": ratio}
        if best is None or (ratio, candidate["delta"]) > \
                (best["ratio"], best["delta"]):
            best = candidate
    return best
