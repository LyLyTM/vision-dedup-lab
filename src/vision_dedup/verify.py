"""Stronger verification for segment-first crop candidates (v0.10).

v0.9 verified a segment-first candidate by one number: the
mean-normalized pixel MAD (nMAD) of the single winning window pair.
On the exact 1,000 x 10,000 CIFAR-10 subset, segment <= 8 + nMAD <= 15
cut the 701-pair flood to 79 pairs at same-label 0.696 while keeping
0.75-0.80 of planted crops. That leaves two questions this module
answers with features, measured in benchmarks/bench_verify_cifar10.py:

* Is the winning window pair *supported*? A real crop duplicate
  frames the same content at several neighbouring ladder rungs, so
  many window pairs should be close; a chance collision between
  unrelated 32x32 images is usually one isolated window pair.
  :func:`window_support` counts window pairs within a threshold and
  the distinct query windows that have a close partner -- evidence
  that costs nothing beyond the hashes already computed.

* Does a richer comparison of the winning regions separate better
  than luma nMAD at 16x16? Candidates, all zero-dependency:
  multi-scale nMAD (8/16/32), gradient-magnitude MAD (structure
  without brightness), per-channel colour nMAD (the luma projection
  throws colour away -- two different-coloured objects can share a
  luma pattern), and a light DCT embedding: the continuous 8x8
  low-frequency coefficients the pHash binarises, L2-normalised with
  DC dropped, compared by cosine distance. The embedding is the
  cheapest possible "feature" -- no model, no weights -- and it
  keeps the coefficient magnitudes the hash discards.

:func:`pair_features` bundles everything for one candidate pair so a
benchmark (or a caller with labelled pairs) can pick thresholds on
evidence instead of folklore. No combined score is baked in: the
right operating point depends on how much manual review a dataset
owner can afford, and the benchmark reports the trade-offs.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence, Tuple

from .hashes import (Matrix, SEGMENT_WINDOWS, _dct2d_low, crop_fraction,
                     hamming, resize_bilinear)
from .twostage import region_mad


def _check_window(name: str, win: int,
                  windows: Sequence[Tuple[float, float, float, float]]
                  = SEGMENT_WINDOWS) -> None:
    if not 0 <= win < len(windows):
        raise ValueError(
            f"{name} must be in [0, {len(windows)}), got {win}")


def _window_pixels(img: Matrix, window: int, size: int,
                   windows: Sequence[Tuple[float, float, float, float]]
                   = SEGMENT_WINDOWS) -> Matrix:
    return resize_bilinear(
        crop_fraction(img, *windows[window]), size, size)


# ------------------------------------------------------------ support
@dataclass(frozen=True)
class WindowSupport:
    """How much of the ladder agrees, not just the single best pair."""

    best: int             # minimum window-pair distance (= segment dist)
    second_best: int      # second-smallest window-pair distance
    pairs_within: int     # window pairs within the threshold
    query_windows_within: int    # distinct query windows with a partner
    reference_windows_within: int


def window_support(query_segments: Sequence[int],
                   reference_segments: Sequence[int],
                   threshold: int = 8) -> WindowSupport:
    """Support statistics over all window pairs of two segment tuples.

    ``second_best`` is the second-smallest of the |Q| x |R| pairwise
    distances (counting multiplicity): a duplicate supported at two
    neighbouring rungs has a small second-best, an isolated chance
    collision does not.
    """
    if threshold < 0:
        raise ValueError(f"threshold must be >= 0, got {threshold}")
    if not query_segments or not reference_segments:
        raise ValueError("segment tuples must be non-empty")
    distances = []
    pairs_within = 0
    query_hit = [False] * len(query_segments)
    reference_hit = [False] * len(reference_segments)
    for qi, q in enumerate(query_segments):
        for ri, r in enumerate(reference_segments):
            d = hamming(q, r)
            distances.append(d)
            if d <= threshold:
                pairs_within += 1
                query_hit[qi] = True
                reference_hit[ri] = True
    distances.sort()
    return WindowSupport(
        best=distances[0],
        second_best=distances[1] if len(distances) > 1 else distances[0],
        pairs_within=pairs_within,
        query_windows_within=sum(query_hit),
        reference_windows_within=sum(reference_hit),
    )


# ------------------------------------------------- region comparisons
def region_gradient_mad(query_img: Matrix, query_window: int,
                        reference_img: Matrix, reference_window: int,
                        size: int = 16,
                        windows: Sequence[Tuple[float, float, float, float]] = SEGMENT_WINDOWS) -> float:
    """MAD of Sobel gradient magnitudes of the two windows.

    Gradient magnitude is invariant to a constant brightness shift by
    construction (no mean subtraction needed) and reacts to edge
    structure rather than absolute tone. Windows are resized to
    ``size`` square first, like :func:`region_mad`.
    """
    if size < 3:
        raise ValueError(f"size must be >= 3 for Sobel, got {size}")
    _check_window("query_window", query_window, windows)
    _check_window("reference_window", reference_window, windows)
    ga = _sobel_magnitude(
        _window_pixels(query_img, query_window, size, windows))
    gb = _sobel_magnitude(
        _window_pixels(reference_img, reference_window, size, windows))
    total = 0.0
    count = 0
    for row_a, row_b in zip(ga, gb):
        for va, vb in zip(row_a, row_b):
            total += abs(va - vb)
            count += 1
    return total / count


def _sobel_magnitude(img: Matrix) -> Matrix:
    """Sobel gradient magnitude, interior pixels only ((n-2) square)."""
    out: Matrix = []
    for y in range(1, len(img) - 1):
        row = []
        for x in range(1, len(img[0]) - 1):
            gx = (img[y - 1][x + 1] + 2 * img[y][x + 1] + img[y + 1][x + 1]
                  - img[y - 1][x - 1] - 2 * img[y][x - 1]
                  - img[y + 1][x - 1])
            gy = (img[y + 1][x - 1] + 2 * img[y + 1][x] + img[y + 1][x + 1]
                  - img[y - 1][x - 1] - 2 * img[y - 1][x]
                  - img[y - 1][x + 1])
            row.append(math.hypot(gx, gy) / 4.0)
        out.append(row)
    return out


def region_color_mad(query_channels: Sequence[Matrix], query_window: int,
                     reference_channels: Sequence[Matrix],
                     reference_window: int, size: int = 16,
                     normalize: bool = True,
                     windows: Sequence[Tuple[float, float, float, float]] = SEGMENT_WINDOWS) -> float:
    """Mean per-channel region MAD (colour-aware verification).

    ``query_channels`` / ``reference_channels`` are equal-length
    sequences of per-channel matrices (e.g. R, G, B planes). Each
    channel is compared with :func:`region_mad` -- mean-normalized
    per channel by default, so a white-balance/brightness shift
    contributes ~0 while a genuinely different colour layout does
    not hide inside the luma projection.
    """
    if not query_channels or len(query_channels) != len(reference_channels):
        raise ValueError("channel sequences must be non-empty and "
                         "equal length")
    total = 0.0
    for q_chan, r_chan in zip(query_channels, reference_channels):
        total += region_mad(q_chan, query_window, r_chan,
                            reference_window, size=size,
                            normalize=normalize, windows=windows)
    return total / len(query_channels)


def _check_coeffs_size(coeffs: int, size: int) -> None:
    if coeffs < 2 or coeffs > 32:
        raise ValueError(f"coeffs must be in [2, 32], got {coeffs}")
    if size < coeffs or size > 64:
        raise ValueError(
            f"size must be in [coeffs, 64], got size={size} "
            f"coeffs={coeffs}")


def region_embedding(img: Matrix, window: int,
                     coeffs: int = 8,
                     size: int = 32,
                     windows: Sequence[Tuple[float, float, float, float]] = SEGMENT_WINDOWS) -> Tuple[float, ...]:
    """Light DCT embedding of one ladder window.

    The window is resized to ``size`` x ``size`` (32, the pHash
    working size, by default), its low-frequency ``coeffs`` x
    ``coeffs`` DCT block is taken, the DC term dropped (brightness
    invariance), and the rest L2-normalised. This is exactly the
    information pHash thresholds into bits, kept continuous. A flat
    window has no AC energy and embeds to zeros.

    A smaller ``size`` (v0.14) attacks the resize cost that dominates
    small-``coeffs`` verification, at a price: ``coeffs`` of a 16x16
    DCT reach twice the relative frequency of the same block of a
    32x32 DCT, so distances/thresholds are not interchangeable
    between sizes -- recalibrate (benchmarks/bench_coeffs_cifar10.py).
    """
    _check_coeffs_size(coeffs, size)
    _check_window("window", window, windows)
    return _embedding_of_small(
        _window_pixels(img, window, size, windows), coeffs)


def _embedding_of_small(small: Matrix,
                        coeffs: int) -> Tuple[float, ...]:
    """DCT embedding of an already-resized square plane."""
    dct = _dct2d_low(small, coeffs)
    flat = [dct[y][x] for y in range(coeffs) for x in range(coeffs)][1:]
    norm = math.sqrt(sum(v * v for v in flat))
    # A flat window's AC coefficients are floating-point residue
    # (~1e-12 of DC); normalising them would amplify noise into a
    # unit vector, so treat relatively-zero AC energy as flat.
    if norm <= 1e-9 * max(1.0, abs(dct[0][0])):
        return tuple(0.0 for _ in flat)
    return tuple(v / norm for v in flat)


def embedding_distance(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine distance ``1 - cos`` in [0, 2] for embedding vectors.

    Two zero embeddings (both flat windows) are distance 0; a flat
    window against a textured one is distance 1.
    """
    if len(a) != len(b) or not a:
        raise ValueError("embeddings must be non-empty and equal length")
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0 if norm_a == norm_b else 1.0
    cos = max(-1.0, min(1.0, dot / (norm_a * norm_b)))
    return 1.0 - cos


def region_embedding_distance(query_img: Matrix, query_window: int,
                              reference_img: Matrix,
                              reference_window: int,
                              coeffs: int = 8,
                              size: int = 32,
                              windows: Sequence[Tuple[float, float, float, float]] = SEGMENT_WINDOWS) -> float:
    """Cosine distance between the DCT embeddings of two windows."""
    return embedding_distance(
        region_embedding(query_img, query_window, coeffs, size, windows),
        region_embedding(reference_img, reference_window, coeffs, size,
                         windows))


# ------------------------------------------------- colour embedding
def color_embedding(channels: Sequence[Matrix], window: int,
                    coeffs: int = 8,
                    weights: Sequence[float] | None = None,
                    size: int = 32,
                    windows: Sequence[Tuple[float, float, float, float]] = SEGMENT_WINDOWS,
                    ) -> Tuple[float, ...]:
    """Per-channel DCT embedding of one ladder window (v0.12).

    Each channel is embedded exactly like :func:`region_embedding`
    (low-frequency DCT block, DC dropped, L2-normalised on its own),
    scaled by ``sqrt(weight)`` and concatenated. Normalising per
    channel makes the embedding invariant to a per-channel gain --
    a white-balance shift cancels exactly -- while the colour layout
    the luma projection discards stays visible: two windows with the
    same luma pattern but different colours embed far apart.

    ``weights`` defaults to equal weight per channel; pass luma
    weights (0.299, 0.587, 0.114) to down-weight chroma instead.
    A channel with no AC energy contributes zeros, so a grayscale
    copy (all planes equal) still embeds sensibly.
    """
    if not channels:
        raise ValueError("channels must be non-empty")
    if weights is None:
        weights = [1.0] * len(channels)
    if len(weights) != len(channels) or any(w < 0 for w in weights) \
            or not any(weights):
        raise ValueError("weights must match channels, be >= 0, "
                         "and not all zero")
    out: list[float] = []
    for chan, weight in zip(channels, weights):
        scale = math.sqrt(weight)
        out.extend(scale * v
                   for v in region_embedding(chan, window, coeffs, size,
                                             windows))
    return tuple(out)


def region_color_embedding_distance(
        query_channels: Sequence[Matrix], query_window: int,
        reference_channels: Sequence[Matrix], reference_window: int,
        coeffs: int = 8,
        weights: Sequence[float] | None = None,
        size: int = 32,
        windows: Sequence[Tuple[float, float, float, float]] = SEGMENT_WINDOWS) -> float:
    """Cosine distance between per-channel DCT embeddings."""
    if len(query_channels) != len(reference_channels):
        raise ValueError("channel sequences must have equal length")
    return embedding_distance(
        color_embedding(query_channels, query_window, coeffs, weights,
                        size, windows),
        color_embedding(reference_channels, reference_window, coeffs,
                        weights, size, windows))


def opponent_channels(
        rgb: Sequence[Matrix]) -> Tuple[Matrix, Matrix, Matrix]:
    """RGB planes -> opponent planes (Y, R-G, B-(R+G)/2).

    The opponent basis decorrelates what RGB repeats: Y carries the
    luma structure, the two chroma planes carry colour layout with
    zero mean on gray. Embedding opponent planes (instead of RGB)
    spends the coefficient budget once on structure and once on
    colour, rather than three times on correlated channels.
    """
    if len(rgb) != 3:
        raise ValueError("opponent_channels needs exactly 3 planes")
    r, g, b = rgb
    h, w = len(r), len(r[0])
    y_plane = [[0.299 * r[j][i] + 0.587 * g[j][i] + 0.114 * b[j][i]
                for i in range(w)] for j in range(h)]
    rg_plane = [[r[j][i] - g[j][i] for i in range(w)] for j in range(h)]
    by_plane = [[b[j][i] - 0.5 * (r[j][i] + g[j][i])
                 for i in range(w)] for j in range(h)]
    return y_plane, rg_plane, by_plane

def _opponent_embedding(rgb: Sequence[Matrix], window: int,
                        coeffs: int,
                        size: int = 32,
                        windows: Sequence[Tuple[float, float, float, float]] = SEGMENT_WINDOWS) -> Tuple[float, ...]:
    if len(rgb) != 3:
        raise ValueError("opponent embedding needs exactly 3 planes")
    _check_coeffs_size(coeffs, size)
    _check_window("window", window, windows)
    # The opponent transform is a per-pixel linear combination and
    # bilinear resize is linear, so they commute: resize each RGB
    # plane's window to size x size first, then form opponent planes
    # there, instead of converting the full-resolution image and
    # resizing three full planes. Same embedding (up to float
    # rounding), a fraction of the work on large images.
    small = [_window_pixels(chan, window, size, windows)
             for chan in rgb]
    out: list[float] = []
    for plane in opponent_channels(small):
        out.extend(_embedding_of_small(plane, coeffs))
    return tuple(out)


def opponent_embedding(rgb: Sequence[Matrix], window: int,
                       coeffs: int = 8,
                       size: int = 32,
                       windows: Sequence[Tuple[float, float, float, float]] = SEGMENT_WINDOWS) -> Tuple[float, ...]:
    """Opponent-plane DCT embedding of one ladder window (v0.25).

    Public counterpart of :func:`color_embedding` for the opponent
    basis, so callers calibrating thresholds (see
    :mod:`vision_dedup.thresholds`) can embed each image once and
    score many pairs with :func:`embedding_distance` instead of
    recomputing both embeddings per pair.
    """
    return _opponent_embedding(rgb, window, coeffs, size, windows)


def region_opponent_embedding_distance(
        query_rgb: Sequence[Matrix], query_window: int,
        reference_rgb: Sequence[Matrix], reference_window: int,
        coeffs: int = 8,
        size: int = 32,
        windows: Sequence[Tuple[float, float, float, float]] = SEGMENT_WINDOWS) -> float:
    """Cosine distance between opponent-plane DCT embeddings (v0.13).

    Numerically equal to embedding ``opponent_channels(rgb)`` via
    :func:`region_color_embedding_distance` at the same ``size``,
    but the opponent planes are formed after the window resize (the
    two linear operations commute), so cost no longer scales with
    full image size.
    """
    return embedding_distance(
        _opponent_embedding(query_rgb, query_window, coeffs, size,
                            windows),
        _opponent_embedding(reference_rgb, reference_window, coeffs,
                            size, windows))


# ------------------------------------------------------------ bundle
@dataclass(frozen=True)
class VerificationFeatures:
    """Every v0.10 verification signal for one candidate pair."""

    segment_distance: int
    support: WindowSupport
    nmad8: float
    nmad16: float
    nmad32: float
    gradient_mad: float
    embedding_distance: float       # 8x8 DCT coeffs, DC dropped
    embedding4_distance: float      # 4x4 DCT coeffs, DC dropped
    color_nmad: float = float("nan")  # nan when colour not supplied
    # v0.12 colour embeddings, nan when colour not supplied
    color_embedding_distance: float = float("nan")     # RGB planes
    opponent_embedding_distance: float = float("nan")  # Y/R-G/B-Y
    # v0.13 cheap 4x4-coeff variants (15 dims/plane vs 63)
    color_embedding4_distance: float = float("nan")
    opponent_embedding4_distance: float = float("nan")


def pair_features(query_img: Matrix, query_segments: Sequence[int],
                  query_window: int,
                  reference_img: Matrix,
                  reference_segments: Sequence[int],
                  reference_window: int,
                  query_channels: Sequence[Matrix] = (),
                  reference_channels: Sequence[Matrix] = (),
                  support_threshold: int = 8,
                  windows: Sequence[Tuple[float, float, float, float]] = SEGMENT_WINDOWS) -> VerificationFeatures:
    """Compute all verification features for one candidate pair.

    ``query_window`` / ``reference_window`` are the winning window
    pair from :func:`segment_match_search`; ``windows`` is the ladder
    those indices belong to (v0.27: pass ``EXTENDED_SEGMENT_WINDOWS``
    for extended-ladder matches). Colour channels are
    optional; without them ``color_nmad`` is NaN rather than a
    silently luma-only number.
    """
    support = window_support(query_segments, reference_segments,
                             support_threshold)
    color = float("nan")
    color_emb = float("nan")
    opponent_emb = float("nan")
    color_emb4 = float("nan")
    opponent_emb4 = float("nan")
    if query_channels or reference_channels:
        color = region_color_mad(query_channels, query_window,
                                 reference_channels, reference_window,
                                 windows=windows)
        color_emb = region_color_embedding_distance(
            query_channels, query_window,
            reference_channels, reference_window, windows=windows)
        color_emb4 = region_color_embedding_distance(
            query_channels, query_window,
            reference_channels, reference_window, coeffs=4,
            windows=windows)
        if len(query_channels) == 3 and len(reference_channels) == 3:
            opponent_emb = region_opponent_embedding_distance(
                query_channels, query_window,
                reference_channels, reference_window, windows=windows)
            opponent_emb4 = region_opponent_embedding_distance(
                query_channels, query_window,
                reference_channels, reference_window, coeffs=4,
                windows=windows)
    return VerificationFeatures(
        segment_distance=support.best,
        support=support,
        nmad8=region_mad(query_img, query_window, reference_img,
                         reference_window, size=8, normalize=True,
                         windows=windows),
        nmad16=region_mad(query_img, query_window, reference_img,
                          reference_window, size=16, normalize=True,
                          windows=windows),
        nmad32=region_mad(query_img, query_window, reference_img,
                          reference_window, size=32, normalize=True,
                          windows=windows),
        gradient_mad=region_gradient_mad(
            query_img, query_window, reference_img, reference_window,
            windows=windows),
        embedding_distance=region_embedding_distance(
            query_img, query_window, reference_img, reference_window,
            coeffs=8, windows=windows),
        embedding4_distance=region_embedding_distance(
            query_img, query_window, reference_img, reference_window,
            coeffs=4, windows=windows),
        color_nmad=color,
        color_embedding_distance=color_emb,
        opponent_embedding_distance=opponent_emb,
        color_embedding4_distance=color_emb4,
        opponent_embedding4_distance=opponent_emb4,
    )
