"""Two-stage cross-split search: cheap global candidates, segment verify.

Segment hashing is the crop-resistant representation in this package,
but it costs ~35x a single global pHash per image (35 windows), so
segment-hashing a whole dataset just to check for leakage is wasteful
when most images have no near-duplicate at all. The two-stage search
splits the work:

  Stage 1 (candidate generation): index the *global* pHash of every
  reference image in a MultiIndex and, for each query, collect every
  reference within ``candidate_radius``. This is one hash per image
  plus an exact Hamming-radius search.

  Stage 2 (verification): segment hashes are computed *lazily*, only
  for images that appear in at least one candidate pair, and a pair is
  kept only if its segment distance (minimum over all window pairs)
  is within ``segment_threshold``.

What this buys, and what it cannot buy, is worth stating plainly
(measured on CIFAR-10 in benchmarks/bench_twostage_cifar10.py):

* Because the segment ladder includes the full frame, segment distance
  is never larger than global distance. Verification therefore never
  rejects a pair already inside the segment threshold globally; its
  value is at the margin -- pairs with global distance in
  (segment_threshold, candidate_radius] survive only if some window
  pair matches well, which is the signature of a reframed duplicate
  rather than a hash collision.
* The converse is the hard limit: a duplicate whose *global* distance
  exceeds ``candidate_radius`` never becomes a candidate, however well
  its windows match. Hard crops move the global pHash 18-30 bits, so
  no usable candidate radius recovers them; for crop leakage the
  segment representation must be indexed directly
  (:func:`segment_index_search`), at full segment-hashing cost.

:func:`segment_index_search` is that direct route, kept exact: every
reference window hash goes into one MultiIndex, every query window is
searched at the segment threshold, and pair distances are the minimum
over the window pairs found. It returns exactly the pairs whose
segment distance is within threshold (asserted against brute force in
the tests), without comparing all image pairs.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Mapping, Sequence, Tuple

from .hashes import (Matrix, SEGMENT_WINDOWS, crop_fraction, hamming,
                     resize_bilinear, segment_distance)
from .index import MultiIndex

SegmentProvider = Callable[[str], Sequence[int]]


@dataclass(frozen=True)
class PairMatch:
    """One verified query/reference pair with both distances."""

    query_id: str
    reference_id: str
    global_distance: int
    segment_distance: int


@dataclass(frozen=True)
class TwoStageResult:
    """Matches plus the cost accounting that justifies the design."""

    matches: Tuple[PairMatch, ...]
    candidate_pairs: int
    segment_hashed_queries: int
    segment_hashed_references: int
    distance_evals: int  # exact verifications inside the stage-1 index


def _check_radius(name: str, value: int) -> None:
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}")


def two_stage_search(
    query_hashes: Mapping[str, int],
    reference_hashes: Mapping[str, int],
    query_segments: SegmentProvider,
    reference_segments: SegmentProvider,
    candidate_radius: int = 12,
    segment_threshold: int = 8,
) -> TwoStageResult:
    """Global-radius candidates verified by lazy segment distance.

    ``query_segments`` / ``reference_segments`` are called at most once
    per image, and only for images in at least one candidate pair --
    that laziness is the point, so providers may decode and hash on
    demand. Matches are sorted by (segment distance, global distance,
    query id, reference id).
    """
    _check_radius("candidate_radius", candidate_radius)
    _check_radius("segment_threshold", segment_threshold)
    index = MultiIndex()
    for ref_id, value in reference_hashes.items():
        index.add(value, ref_id)

    candidates = []  # (global_distance, query_id, reference_id)
    for query_id, value in query_hashes.items():
        for ref_id, dist in index.search(value, candidate_radius):
            candidates.append((dist, query_id, ref_id))

    query_cache: Dict[str, Sequence[int]] = {}
    reference_cache: Dict[str, Sequence[int]] = {}

    def cached(cache: Dict[str, Sequence[int]], provider: SegmentProvider,
               item_id: str) -> Sequence[int]:
        if item_id not in cache:
            cache[item_id] = provider(item_id)
        return cache[item_id]

    matches = []
    for global_dist, query_id, ref_id in candidates:
        seg_dist = segment_distance(
            cached(query_cache, query_segments, query_id),
            cached(reference_cache, reference_segments, ref_id))
        if seg_dist <= segment_threshold:
            matches.append(PairMatch(query_id, ref_id, global_dist,
                                     seg_dist))
    matches.sort(key=lambda m: (m.segment_distance, m.global_distance,
                                m.query_id, m.reference_id))
    return TwoStageResult(
        matches=tuple(matches),
        candidate_pairs=len(candidates),
        segment_hashed_queries=len(query_cache),
        segment_hashed_references=len(reference_cache),
        distance_evals=index.distance_evals,
    )


def segment_index_search(
    query_segments: Mapping[str, Sequence[int]],
    reference_segments: Mapping[str, Sequence[int]],
    segment_threshold: int = 8,
) -> Tuple[PairMatch, ...]:
    """Exact segment-distance pairs via one index over all windows.

    Window 0 of each segment tuple is taken as the full frame for the
    reported global distance (true for :func:`segment_hashes`). Every
    pair with segment distance <= ``segment_threshold`` is returned,
    sorted as in :func:`two_stage_search`; no pair outside it is.
    """
    _check_radius("segment_threshold", segment_threshold)
    index = MultiIndex()
    for ref_id, windows in reference_segments.items():
        for win, value in enumerate(windows):
            index.add(value, f"{ref_id}\x00{win}")

    best: Dict[Tuple[str, str], int] = {}
    for query_id, windows in query_segments.items():
        for value in windows:
            for item_id, dist in index.search(value, segment_threshold):
                ref_id = item_id.rsplit("\x00", 1)[0]
                key = (query_id, ref_id)
                if key not in best or dist < best[key]:
                    best[key] = dist

    matches = [
        PairMatch(query_id, ref_id,
                  hamming(query_segments[query_id][0],
                          reference_segments[ref_id][0]),
                  seg_dist)
        for (query_id, ref_id), seg_dist in best.items()
    ]
    matches.sort(key=lambda m: (m.segment_distance, m.global_distance,
                                m.query_id, m.reference_id))
    return tuple(matches)


# ------------------------------------------------- segment-first + verify
# v0.9: the two-stage search cannot see hard crops (their global pHash
# moves 18-30 bits, past any usable candidate radius), so crop leakage
# needs the segment representation indexed directly. Measured in v0.8,
# segment-first at threshold 8 floods false positives at 32x32
# (same-label 0.445 on a CIFAR-10 subset): with 1,225 window pairs per
# image pair, unrelated images collide in *some* window pair by chance.
# Two defences, both measured in benchmarks/bench_segment_first_cifar10.py:
#
# * a tighter segment threshold (0/2/4/6 instead of 8) -- pHash
#   distances are always even, so odd thresholds buy nothing;
# * region verification: the winning window pair claims "these two
#   regions frame the same content", so compare the actual pixels of
#   the two windows (resized to a common size, mean absolute
#   difference). A chance hash collision between unrelated windows
#   has unrelated pixels; a real crop duplicate does not.
#
# segment_match_search is segment_index_search plus the winning window
# indices (needed for region verification and for evidence), with
# deterministic tie-breaking: smallest distance, then smallest query
# window, then smallest reference window.


@dataclass(frozen=True)
class SegmentMatch:
    """One segment-first pair with its winning window pair."""

    query_id: str
    reference_id: str
    global_distance: int
    segment_distance: int
    query_window: int
    reference_window: int


@dataclass(frozen=True)
class SegmentSearchResult:
    """Segment-first matches plus cost accounting."""

    matches: Tuple[SegmentMatch, ...]
    indexed_windows: int
    distance_evals: int  # exact verifications inside the window index


@dataclass(frozen=True)
class VerifiedMatch:
    """A segment match that survived region-MAD verification."""

    match: SegmentMatch
    region_mad: float


def segment_match_search(
    query_segments: Mapping[str, Sequence[int]],
    reference_segments: Mapping[str, Sequence[int]],
    segment_threshold: int = 8,
) -> SegmentSearchResult:
    """Exact segment-first pairs, with the winning window pair each.

    Same exactness contract as :func:`segment_index_search` (every
    pair with segment distance <= ``segment_threshold``, no pair
    outside it; asserted against brute force in the tests), plus the
    window indices achieving the minimum. Window 0 of each segment
    tuple is taken as the full frame for the reported global distance
    (true for :func:`segment_hashes`). Matches are sorted by
    (segment distance, global distance, query id, reference id).
    """
    _check_radius("segment_threshold", segment_threshold)
    index = MultiIndex()
    indexed = 0
    for ref_id, windows in reference_segments.items():
        for win, value in enumerate(windows):
            index.add(value, f"{ref_id}\x00{win}")
            indexed += 1

    # best[(query, ref)] = (distance, query_window, reference_window)
    best: Dict[Tuple[str, str], Tuple[int, int, int]] = {}
    for query_id, windows in query_segments.items():
        for qwin, value in enumerate(windows):
            for item_id, dist in index.search(value, segment_threshold):
                ref_id, _, rwin_s = item_id.rpartition("\x00")
                cand = (dist, qwin, int(rwin_s))
                key = (query_id, ref_id)
                if key not in best or cand < best[key]:
                    best[key] = cand

    matches = [
        SegmentMatch(query_id, ref_id,
                     hamming(query_segments[query_id][0],
                             reference_segments[ref_id][0]),
                     dist, qwin, rwin)
        for (query_id, ref_id), (dist, qwin, rwin) in best.items()
    ]
    matches.sort(key=lambda m: (m.segment_distance, m.global_distance,
                                m.query_id, m.reference_id))
    return SegmentSearchResult(matches=tuple(matches),
                               indexed_windows=indexed,
                               distance_evals=index.distance_evals)


def region_mad(query_img: Matrix, query_window: int,
               reference_img: Matrix, reference_window: int,
               size: int = 16, normalize: bool = False,
               windows: Sequence[Tuple[float, float, float, float]]
               = SEGMENT_WINDOWS) -> float:
    """Pixel MAD between two ladder windows, resized to ``size`` square.

    The windows are the fractional rectangles of ``windows``
    (default :data:`SEGMENT_WINDOWS`; pass
    ``EXTENDED_SEGMENT_WINDOWS`` when the winning window indices came
    from the extended ladder, v0.27); both are cropped and bilinear-resized to
    ``size`` x ``size`` so windows of different scales compare
    pixel-for-pixel. 0 means the two regions are pixel-identical up to
    resampling; unrelated natural-image regions sit around 40-70.

    With ``normalize=True`` each window's mean is subtracted first, so
    a pure brightness shift -- the most common photometric difference
    between duplicate copies, and one the pHash itself ignores --
    contributes ~0 instead of exactly the shift size. Measured on
    CIFAR-10 (bench_segment_first_cifar10.py): raw MAD verification
    at <= 20 keeps 0.92 of planted centre crops but only 0.14 of
    centre-crop + brightness + noise, because the +20 brightness
    shift alone saturates the threshold; the normalized variant is
    the one to threshold on when copies may be re-exposed.
    """
    if size <= 0:
        raise ValueError(f"size must be > 0, got {size}")
    for name, win in (("query_window", query_window),
                      ("reference_window", reference_window)):
        if not 0 <= win < len(windows):
            raise ValueError(
                f"{name} must be in [0, {len(windows)}), got {win}")
    qa = resize_bilinear(crop_fraction(query_img,
                                       *windows[query_window]),
                         size, size)
    rb = resize_bilinear(crop_fraction(reference_img,
                                       *windows[reference_window]),
                         size, size)
    if normalize:
        mean_a = sum(sum(row) for row in qa) / (size * size)
        mean_b = sum(sum(row) for row in rb) / (size * size)
    else:
        mean_a = mean_b = 0.0
    total = 0.0
    for row_a, row_b in zip(qa, rb):
        for va, vb in zip(row_a, row_b):
            total += abs((va - mean_a) - (vb - mean_b))
    return total / (size * size)


ImageProvider = Callable[[str], Matrix]


def verify_segment_matches(
    matches: Sequence[SegmentMatch],
    query_images: ImageProvider,
    reference_images: ImageProvider,
    mad_threshold: float = 20.0,
    size: int = 16,
    normalize: bool = False,
    windows: Sequence[Tuple[float, float, float, float]]
    = SEGMENT_WINDOWS,
) -> Tuple[VerifiedMatch, ...]:
    """Keep matches whose winning windows also agree in pixels.

    Image providers are called lazily and cached per image id, so
    only images appearing in ``matches`` are ever decoded. Order of
    the input is preserved.
    """
    if mad_threshold < 0:
        raise ValueError(f"mad_threshold must be >= 0, got {mad_threshold}")
    query_cache: Dict[str, Matrix] = {}
    reference_cache: Dict[str, Matrix] = {}

    def cached(cache: Dict[str, Matrix], provider: ImageProvider,
               item_id: str) -> Matrix:
        if item_id not in cache:
            cache[item_id] = provider(item_id)
        return cache[item_id]

    kept = []
    for match in matches:
        mad = region_mad(cached(query_cache, query_images, match.query_id),
                         match.query_window,
                         cached(reference_cache, reference_images,
                                match.reference_id),
                         match.reference_window, size=size,
                         normalize=normalize, windows=windows)
        if mad <= mad_threshold:
            kept.append(VerifiedMatch(match, mad))
    return tuple(kept)
