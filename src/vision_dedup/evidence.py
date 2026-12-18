"""Evidence trail: from a similarity score to *why* two images match.

Segment hashing (v0.2/v0.4) reports one number — the minimum Hamming
distance over 35x35 window pairs. That number says *that* two images
are near-duplicates, but not *how* one was derived from the other, and
a bare score is hard to audit: is this pair a centre crop, an
aspect-ratio reframe, a re-encode, or a false positive that happens to
share one small window?

This module turns the winning window pair into an auditable
explanation, in the spirit of "from similarity to evidence" copy
detection (predict the transformation, not just the score):

* which window of A matches which window of B, and how close;
* the inferred relation — same frame (photometric / resize /
  re-encode), B is a crop of A (with the estimated crop rectangle and
  retained-area fraction), A is a crop of B, or both share only a
  sub-region (both reframed). The crop rectangle is recovered by
  *window composition*: if window ``w_b`` of B matches window ``w_a``
  of A and B is the sub-rectangle R of A, then ``w_a = R o w_b``, so
  R can be solved for continuously — e.g. ``band-top64`` of A matching
  ``band-top88`` of B implies B is roughly the top 0.64/0.88 = 73% of
  A, even though neither window is a full frame. If the solved R
  spills outside the unit square, neither image contains the other:
  they only share a sub-region.
* how much better the best pair is than the runner-up (margin), and
  how far apart the two *global* hashes are — a large global distance
  with a small window distance is itself evidence of reframing;
* the top-k window matches as a trail, so a human (or a downstream
  verifier) can check the claim instead of trusting one number.

Honest limits, also measured in benchmarks/bench_evidence.py: the
inferred crop rectangle comes from one window pair on a fixed ladder
(0.88/0.76/0.64/0.52 rungs), so it is an estimate with rung-scale
error, not exact bounds; photometric changes (brightness, noise,
re-encode) leave no window signature and are reported as same-frame;
and when the best distance exceeds the threshold the verdict is
``no_match`` — the trail is still returned, but no relation is claimed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

from .hashes import SEGMENT_WINDOWS, hamming, segment_hashes

Rect = Tuple[float, float, float, float]


def _area(rect: Rect) -> float:
    return (rect[2] - rect[0]) * (rect[3] - rect[1])


def compose_rect(rect_a: Rect, rect_b: Rect) -> Rect:
    """Solve R with ``rect_a = R o rect_b`` (B's frame inside A's).

    If B shows sub-rectangle R of A, a window at ``rect_b`` inside B
    covers ``rect_a`` inside A, where each axis maps affinely:
    ``a0 = R0 + b0 * Rw`` and ``a1 = R0 + b1 * Rw``. Two equations,
    two unknowns per axis. R inside the unit square means B is a crop
    of A; R spilling outside means the frames only overlap.
    """
    rw = (rect_a[2] - rect_a[0]) / (rect_b[2] - rect_b[0])
    rh = (rect_a[3] - rect_a[1]) / (rect_b[3] - rect_b[1])
    x0 = rect_a[0] - rect_b[0] * rw
    y0 = rect_a[1] - rect_b[1] * rh
    return (x0, y0, x0 + rw, y0 + rh)


def _clip(rect: Rect) -> Rect:
    return tuple(min(1.0, max(0.0, v)) for v in rect)  # type: ignore


def window_name(index: int, windows=SEGMENT_WINDOWS) -> str:
    """Human-readable name of ladder window ``index`` from its geometry.

    ``windows`` is the ladder the index belongs to (v0.28: pass
    ``EXTENDED_SEGMENT_WINDOWS`` for extended-ladder indices).
    Off-centre grid windows are named by scale and top-left corner,
    e.g. ``grid70@0.10,0.20`` -- calling them centre/corner would
    claim a position they do not have.
    """
    x0, y0, x1, y1 = windows[index]
    w, h = x1 - x0, y1 - y0
    pct = round(100 * max(w, h)) if (w == 1.0 or h == 1.0) else round(100 * w)
    if (x0, y0, x1, y1) == (0.0, 0.0, 1.0, 1.0):
        return "full"
    if w == 1.0:  # full-width horizontal band
        where = ("top" if y0 == 0.0 else
                 "bottom" if y1 == 1.0 else "h-center")
        return f"band-{where}{round(100 * h)}"
    if h == 1.0:  # full-height vertical band
        where = ("left" if x0 == 0.0 else
                 "right" if x1 == 1.0 else "v-center")
        return f"band-{where}{round(100 * w)}"
    eps = 1e-9
    if (abs(x0 - (1.0 - w) / 2.0) < eps
            and abs(y0 - (1.0 - h) / 2.0) < eps):
        return f"center{pct}"
    corner = ("top-left" if (x0, y0) == (0.0, 0.0) else
              "top-right" if (x1, y0) == (1.0, 0.0) else
              "bottom-left" if (x0, y1) == (0.0, 1.0) else
              "bottom-right" if (x1, y1) == (1.0, 1.0) else None)
    if corner is not None:
        return f"corner-{corner}{pct}"
    return f"grid{pct}@{x0:.2f},{y0:.2f}"


@dataclass
class WindowMatch:
    index_a: int
    index_b: int
    distance: int
    # Ladder the indices belong to (v0.28); excluded from eq/repr so
    # matches compare by indices + distance as before.
    windows: tuple = field(default=SEGMENT_WINDOWS, repr=False,
                           compare=False)

    @property
    def rect_a(self) -> Rect:
        return self.windows[self.index_a]

    @property
    def rect_b(self) -> Rect:
        return self.windows[self.index_b]

    def to_dict(self) -> dict:
        return {
            "window_a": window_name(self.index_a, self.windows),
            "window_b": window_name(self.index_b, self.windows),
            "rect_a": [round(v, 4) for v in self.rect_a],
            "rect_b": [round(v, 4) for v in self.rect_b],
            "distance": self.distance,
        }


@dataclass
class Evidence:
    """Auditable explanation of one image pair's segment-hash match."""

    distance: int                 # best window-pair Hamming distance
    global_distance: int          # full-frame vs full-frame distance
    threshold: int
    relation: str                 # see explain_pair docstring
    best: WindowMatch             # raw minimum-distance window pair
    explanation: WindowMatch      # pair the relation is inferred from
    runner_up_distance: Optional[int]  # 2nd-best pair (margin check)
    crop_rect: Optional[Rect] = None   # estimated, clipped to [0, 1]
    trail: List[WindowMatch] = field(default_factory=list)

    @property
    def is_match(self) -> bool:
        return self.distance <= self.threshold

    @property
    def margin(self) -> Optional[int]:
        if self.runner_up_distance is None:
            return None
        return self.runner_up_distance - self.distance

    @property
    def estimated_crop_rect(self) -> Optional[Rect]:
        """Where the cropped image sits inside the other, if inferred.

        Recovered by window composition (see compose_rect), clipped to
        the unit square. An estimate with rung-scale error, not exact
        bounds.
        """
        return self.crop_rect

    @property
    def retained_area(self) -> Optional[float]:
        rect = self.estimated_crop_rect
        return _area(rect) if rect is not None else None

    def summary(self) -> str:
        """One-line Vietnamese explanation for reports."""
        b = self.explanation
        head = (f"khoảng cách cửa sổ {b.distance} "
                f"({window_name(b.index_a, b.windows)} ↔ "
                f"{window_name(b.index_b, b.windows)}), "
                f"toàn cục {self.global_distance}")
        if self.best.distance < b.distance:
            head += f", cặp min thô {self.distance}"
        if self.relation == "no_match":
            return f"không khớp ở ngưỡng {self.threshold}: {head}"
        if self.relation == "same_frame":
            return f"cùng khung hình (đổi sáng/màu, resize hoặc nén lại): {head}"
        if self.relation == "b_is_crop_of_a":
            return (f"B là bản crop của A, giữ ~{self.retained_area:.0%} "
                    f"diện tích tại {self._rect_str(self.crop_rect)}: {head}")
        if self.relation == "a_is_crop_of_b":
            return (f"A là bản crop của B, giữ ~{self.retained_area:.0%} "
                    f"diện tích tại {self._rect_str(self.crop_rect)}: {head}")
        return (f"cả hai cùng bị reframe, chỉ còn vùng chung "
                f"{self._rect_str(b.rect_a)} ↔ {self._rect_str(b.rect_b)}: {head}")

    @staticmethod
    def _rect_str(rect: Rect) -> str:
        return "(" + ", ".join(f"{v:.2f}" for v in rect) + ")"

    def to_dict(self) -> dict:
        rect = self.estimated_crop_rect
        return {
            "distance": self.distance,
            "global_distance": self.global_distance,
            "threshold": self.threshold,
            "is_match": self.is_match,
            "relation": self.relation,
            "best_match": self.best.to_dict(),
            "explanation_match": self.explanation.to_dict(),
            "runner_up_distance": self.runner_up_distance,
            "margin": self.margin,
            "estimated_crop_rect": ([round(v, 4) for v in rect]
                                    if rect is not None else None),
            "retained_area": (round(self.retained_area, 4)
                              if self.retained_area is not None else None),
            "trail": [m.to_dict() for m in self.trail],
            "summary": self.summary(),
        }


def explain_pair(hashes_a: Sequence[int], hashes_b: Sequence[int],
                 threshold: int = 8, top_k: int = 3,
                 windows=SEGMENT_WINDOWS) -> Evidence:
    """Explain a segment-hash pair as an evidence trail.

    ``relation`` is one of:

    * ``same_frame`` — full frame matches full frame: photometric
      change, resize or re-encode, no reframing signature;
    * ``b_is_crop_of_a`` / ``a_is_crop_of_b`` — one side's full frame
      matches a sub-window of the other: the estimated crop rectangle
      and retained-area fraction are reported;
    * ``shared_subregion`` — only sub-windows match: both images were
      reframed away from a common original;
    * ``no_match`` — best distance exceeds ``threshold``; the trail is
      still returned for inspection but no relation is claimed.

    Ties are broken toward larger windows, so identical images explain
    as ``same_frame`` (full ↔ full) rather than an arbitrary sub-window
    that also happens to match exactly.

    The relation is inferred from an *explanation* pair chosen with an
    Occam penalty, not blindly from the raw minimum: with 1,225 window
    pairs, some sub-window pair beats the full-frame pair by a bit or
    two by chance even for a purely photometric change (measured:
    brightness+noise, global distance 2, best sub-window 0). So a
    one-full-frame (crop) explanation pays +2 bits and a
    both-sub-window (shared region) explanation +4 bits against the
    same-frame explanation; a more complex story must win by more
    than its penalty. ``distance``/``best`` still report the raw
    minimum, and the trail lists raw top-k pairs.
    """
    n = len(windows)
    if len(hashes_a) != n or len(hashes_b) != n:
        raise ValueError(
            f"expected {n} segment hashes per image for this ladder, "
            f"got {len(hashes_a)} and {len(hashes_b)}")
    if top_k < 1:
        raise ValueError("top_k must be >= 1")
    scored = []
    for i, ha in enumerate(hashes_a):
        area_a = _area(windows[i])
        for j, hb in enumerate(hashes_b):
            scored.append((hamming(ha, hb),
                           -min(area_a, _area(windows[j])), i, j))
    scored.sort()
    matches = [WindowMatch(i, j, d, windows)
               for d, _neg_area, i, j in scored]
    best = matches[0]
    runner_up = matches[1].distance if len(matches) > 1 else None

    def penalty(m: WindowMatch) -> int:
        return (0 if m.index_a == 0 and m.index_b == 0 else
                2 if m.index_a == 0 or m.index_b == 0 else 4)

    explanation = min(
        matches,
        key=lambda m: (m.distance + penalty(m),
                       -min(_area(m.rect_a), _area(m.rect_b)),
                       m.index_a, m.index_b))
    # Relation from window composition, not just which side is full:
    # a sub-window/sub-window match can still imply a clean crop
    # (band-top64 of A ~ band-top88 of B => B is the top ~73% of A),
    # and an identical sub-window pair implies the same frame.
    tol = 0.05  # ladder rungs are 0.12 apart; allow half-rung spill

    def inside(r: Rect) -> bool:
        return (r[0] >= -tol and r[1] >= -tol
                and r[2] <= 1.0 + tol and r[3] <= 1.0 + tol)

    r_b_in_a = compose_rect(explanation.rect_a, explanation.rect_b)
    r_a_in_b = compose_rect(explanation.rect_b, explanation.rect_a)
    crop_rect: Optional[Rect] = None
    if best.distance > threshold:
        relation = "no_match"
    elif (r_b_in_a[2] - r_b_in_a[0] >= 0.93
          and r_b_in_a[3] - r_b_in_a[1] >= 0.93
          and abs(r_b_in_a[0]) <= tol and abs(r_b_in_a[1]) <= tol):
        relation = "same_frame"
    elif inside(r_b_in_a):
        relation = "b_is_crop_of_a"
        crop_rect = _clip(r_b_in_a)
    elif inside(r_a_in_b):
        relation = "a_is_crop_of_b"
        crop_rect = _clip(r_a_in_b)
    else:
        relation = "shared_subregion"
    return Evidence(
        distance=best.distance,
        global_distance=hamming(hashes_a[0], hashes_b[0]),
        threshold=threshold,
        relation=relation,
        best=best,
        explanation=explanation,
        runner_up_distance=runner_up,
        crop_rect=crop_rect,
        trail=matches[:top_k],
    )


def explain_images(img_a, img_b, threshold: int = 8,
                   top_k: int = 3, windows=SEGMENT_WINDOWS) -> Evidence:
    """Convenience wrapper: hash two grayscale matrices and explain."""
    return explain_pair(segment_hashes(img_a, windows=windows),
                        segment_hashes(img_b, windows=windows),
                        threshold=threshold, top_k=top_k,
                        windows=windows)
