"""Optional neural embeddings (CLIP / DINO) next to the classical hashes (v0.31).

Every signal up to v0.30 is weight-free: perceptual hashes, segment
hashes, and the DCT/opponent embeddings of ``verify.py`` are all
closed-form.  They are excellent at "same pixels, edited" and blind to
"same thing, re-photographed" -- a semantic near-duplicate (same
object/scene, different photo) moves every hash to random distance.
Pretrained vision encoders (CLIP, DINOv2) put such pairs close in
cosine space, at the price of model weights, a runtime, and ~100x the
per-image cost of a pHash.

This module keeps that price optional and explicit:

* the core stays zero-dependency -- cosine geometry, exact nearest
  neighbours, threshold pairs and JSON embedding files are pure
  Python, so embeddings computed *anywhere* (a GPU box, another
  framework) can be loaded and compared here;
* ``OnnxEmbedder`` is the one batteries-included path: it lazy-imports
  ``onnxruntime`` + ``numpy`` + ``Pillow`` (install the ``neural``
  extra) and runs a user-supplied ONNX vision model with the
  preprocessing preset of its family.  No weights are bundled or
  downloaded by this package -- where the model came from, and under
  what licence, stays the user's decision, recorded in the embedding
  file's metadata;
* distances are cosine distances (``1 - cos``), the same convention
  as the DCT embedding in ``verify.py``, so thresholds, ranking
  fusion (v0.21) and cleanup sweeps (v0.19) treat neural and
  classical signals alike.

The v0.31 benchmark (``benchmarks/bench_neural_cifar10.py``) measures
quantized CLIP ViT-B/32 and DINOv2-small against pHash / segment /
opponent on the usual 1,000 x 10,000 CIFAR-10 subset: planted
transforms, the segment<=8 dirty queue, cross-split nearest
neighbours, and the disagreement region (neural-close but hash-far
and vice versa) where the two families actually differ.
"""
from __future__ import annotations

import bisect
import json
import math
import os
from dataclasses import dataclass
from typing import (Dict, Iterable, List, Mapping, Optional, Sequence,
                    Tuple)

from .thresholds import implied_duplicate_fraction

# Preprocessing presets: (input_size, mean, std, output_kind).
# output_kind "image_embeds": the graph already returns one vector per
# image (CLIP vision tower exported with its projection).
# output_kind "cls": the graph returns token states; token 0 is the
# [CLS] embedding (DINOv2).
PRESETS: Dict[str, dict] = {
    "clip-vit-b32": {
        "input_size": 224,
        "mean": (0.48145466, 0.4578275, 0.40821073),
        "std": (0.26862954, 0.26130258, 0.27577711),
        "output": "image_embeds",
    },
    "dinov2-small": {
        "input_size": 224,
        "mean": (0.485, 0.456, 0.406),
        "std": (0.229, 0.224, 0.225),
        "output": "cls",
    },
}


def _check_vector(vec: Sequence[float], name: str) -> List[float]:
    values = [float(v) for v in vec]
    if not values:
        raise ValueError(f"{name}: vector rỗng / empty vector")
    if any(not math.isfinite(v) for v in values):
        raise ValueError(f"{name}: vector chứa NaN/inf / non-finite value")
    return values


def normalize_vector(vec: Sequence[float]) -> List[float]:
    """L2-normalise; a zero vector has no direction and is refused."""
    values = _check_vector(vec, "normalize_vector")
    norm = math.sqrt(sum(v * v for v in values))
    if norm == 0.0:
        raise ValueError("vector 0 không chuẩn hoá được / zero vector")
    return [v / norm for v in values]


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    va = _check_vector(a, "cosine_similarity a")
    vb = _check_vector(b, "cosine_similarity b")
    if len(va) != len(vb):
        raise ValueError(
            f"lệch số chiều {len(va)} != {len(vb)} / dimension mismatch")
    na = math.sqrt(sum(v * v for v in va))
    nb = math.sqrt(sum(v * v for v in vb))
    if na == 0.0 or nb == 0.0:
        raise ValueError("vector 0 không có cosine / zero vector")
    return sum(x * y for x, y in zip(va, vb)) / (na * nb)


def cosine_distance(a: Sequence[float], b: Sequence[float]) -> float:
    """1 - cosine similarity, in [0, 2]; same convention as verify.py."""
    return 1.0 - cosine_similarity(a, b)


def nearest_neighbours(
        queries: Mapping[str, Sequence[float]],
        references: Mapping[str, Sequence[float]],
        k: int = 1,
        exclude_self: bool = True) -> Dict[str, List[Tuple[str, float]]]:
    """Exact k nearest references per query by cosine distance.

    Pure Python O(|Q| * |R| * d): right for review queues and
    candidate sets, not for scanning a million-image corpus -- that
    is what the hash multi-index (and, at larger scale, an ANN index
    over these same embeddings) is for.  Ties break by reference id
    so results are deterministic.
    """
    if k < 1:
        raise ValueError("k phải >= 1 / k must be >= 1")
    refs = {rid: normalize_vector(vec)
            for rid, vec in references.items()}
    out: Dict[str, List[Tuple[str, float]]] = {}
    for qid, qvec in queries.items():
        q = normalize_vector(qvec)
        scored = []
        for rid, r in refs.items():
            if exclude_self and rid == qid:
                continue
            if len(r) != len(q):
                raise ValueError(
                    f"lệch số chiều {len(q)} != {len(r)} "
                    f"/ dimension mismatch at {rid!r}")
            scored.append((1.0 - sum(x * y for x, y in zip(q, r)), rid))
        scored.sort()
        out[qid] = [(rid, dist) for dist, rid in scored[:k]]
    return out


def pairs_below_threshold(
        embeddings: Mapping[str, Sequence[float]],
        max_distance: float) -> List[Tuple[str, str, float]]:
    """All unordered pairs with cosine distance <= ``max_distance``.

    Exact O(n^2 * d), sorted by distance then ids.  The neural
    analogue of a hash-radius scan -- with the same warning as
    v0.18: sweep the threshold before trusting one, because
    transitive clusters percolate.
    """
    if max_distance < 0:
        raise ValueError("max_distance phải >= 0")
    ids = sorted(embeddings)
    unit = {i: normalize_vector(embeddings[i]) for i in ids}
    pairs: List[Tuple[str, str, float]] = []
    for pos, a in enumerate(ids):
        va = unit[a]
        for b in ids[pos + 1:]:
            vb = unit[b]
            if len(va) != len(vb):
                raise ValueError(
                    f"lệch số chiều {len(va)} != {len(vb)} "
                    f"/ dimension mismatch at {b!r}")
            dist = 1.0 - sum(x * y for x, y in zip(va, vb))
            if dist <= max_distance:
                pairs.append((a, b, dist))
    pairs.sort(key=lambda p: (p[2], p[0], p[1]))
    return pairs


@dataclass(frozen=True)
class LabelSweepRow:
    """One threshold of :func:`distance_label_sweep`.

    ``rate``/``implied``/``ci_*`` are ``None`` when no pair passes
    the threshold: an empty kept set has no same-label rate, and
    reporting 0.0 would read as "all collisions" instead of "no
    evidence".  ``queries_touched`` is ``None`` unless query ids
    were supplied.
    """

    threshold: float
    pairs: int
    same_label: int
    rate: Optional[float]
    implied: Optional[float]
    ci_low: Optional[float]
    ci_high: Optional[float]
    queries_touched: Optional[int]


def distance_label_sweep(
        distances: Sequence[float],
        same_label: Sequence[bool],
        thresholds: Sequence[float],
        base_rate: float,
        query_ids: Optional[Sequence[object]] = None,
) -> List[LabelSweepRow]:
    """Same-label rate + implied duplicates vs a distance cut-off.

    The cross-split threshold sweep of the v0.31/v0.33 benchmarks as
    a reusable instrument: for each threshold, keep pairs with
    ``distance <= threshold`` and report how many, how many share a
    label, the implied-duplicate estimate with its Wilson interval
    (``thresholds.implied_duplicate_fraction``), and -- when
    ``query_ids`` is given -- how many distinct queries the kept
    pairs touch (the leakage-relevant count: one val image with 50
    close train neighbours is one leaked image, not fifty).

    Same-label is a proxy, not ground truth: a true duplicate
    shares a label only if the labelling is consistent, and
    v0.24 found all 27 exact Tiny ImageNet duplicates carried
    different labels, so on such data ``implied`` is a lower bound
    at best.  Thresholds may be given in any order; rows come back
    in the order given.  Distances must be finite; a NaN distance
    is refused rather than silently never passing a cut-off.
    """
    dist = [float(d) for d in distances]
    same = [bool(s) for s in same_label]
    if len(dist) != len(same):
        raise ValueError(
            f"distances/same_label lệch độ dài {len(dist)} != "
            f"{len(same)} / length mismatch")
    if any(not math.isfinite(d) for d in dist):
        raise ValueError("distance chứa NaN/inf / non-finite distance")
    if query_ids is not None and len(query_ids) != len(dist):
        raise ValueError(
            f"query_ids lệch độ dài {len(query_ids)} != {len(dist)} "
            "/ length mismatch")
    if not 0.0 <= base_rate < 1.0:
        raise ValueError(f"base_rate phải trong [0, 1), got {base_rate}")
    # One sorted pass with prefix sums, so a 10M-pair cross-split
    # matrix sweeps in O(n log n) instead of O(n * thresholds).
    order = sorted(range(len(dist)), key=lambda i: dist[i])
    sorted_dist = [dist[i] for i in order]
    prefix_same = [0]
    for i in order:
        prefix_same.append(prefix_same[-1] + same[i])
    thr_list = []
    for thr in thresholds:
        thr = float(thr)
        if not math.isfinite(thr):
            raise ValueError(f"threshold không hữu hạn / {thr}")
        thr_list.append(thr)
    touched_at: Dict[int, int] = {}
    if query_ids is not None:
        seen: set = set()
        pos = 0
        for count in sorted({bisect.bisect_right(sorted_dist, t)
                             for t in thr_list}):
            while pos < count:
                seen.add(query_ids[order[pos]])
                pos += 1
            touched_at[count] = len(seen)
    rows: List[LabelSweepRow] = []
    for thr in thr_list:
        count = bisect.bisect_right(sorted_dist, thr)
        n_same = prefix_same[count]
        touched = touched_at[count] if query_ids is not None else None
        if not count:
            rows.append(LabelSweepRow(thr, 0, 0, None, None, None,
                                      None, touched))
            continue
        est = implied_duplicate_fraction(n_same, count, base_rate)
        rows.append(LabelSweepRow(
            thr, count, n_same, est.rate, est.implied,
            est.ci_low, est.ci_high, touched))
    return rows


def save_embeddings(path: str,
                    embeddings: Mapping[str, Sequence[float]],
                    model: Optional[str] = None) -> None:
    """Write embeddings as JSON with the model name recorded.

    The model name is provenance, not decoration: cosine thresholds
    do not transfer between encoders (the v0.31 benchmark measures
    CLIP and DINO cut-offs differing by design), so a file that does
    not say which encoder produced it is a future bug.
    """
    payload = {
        "model": model,
        "embeddings": {i: _check_vector(v, f"save_embeddings {i!r}")
                       for i, v in embeddings.items()},
    }
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False)
    os.replace(tmp, path)


def load_embeddings(path: str) -> Tuple[Optional[str], Dict[str, List[float]]]:
    """Read a file written by :func:`save_embeddings`.

    A bare ``{id: [floats]}`` object (no wrapper) is also accepted,
    with model ``None`` -- embeddings exported by other tools should
    not need reformatting to be compared here.
    """
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError("file embedding phải là JSON object")
    if "embeddings" in data:
        model = data.get("model")
        raw = data["embeddings"]
    else:
        model, raw = None, data
    if not isinstance(raw, dict) or not raw:
        raise ValueError("file embedding rỗng / no embeddings")
    embeddings = {str(i): _check_vector(v, f"load_embeddings {i!r}")
                  for i, v in raw.items()}
    dims = {len(v) for v in embeddings.values()}
    if len(dims) != 1:
        raise ValueError(
            f"embedding lệch số chiều {sorted(dims)} "
            "/ inconsistent dimensions")
    return model, embeddings


class OnnxEmbedder:
    """Run a CLIP/DINO-family vision encoder exported to ONNX.

    Requires the optional ``neural`` extra (onnxruntime, numpy,
    Pillow); importing this module does not.  ``preset`` names the
    preprocessing family (see :data:`PRESETS`) -- feeding a model the
    wrong mean/std silently degrades embeddings instead of erroring,
    so the preset is a required, explicit choice.
    """

    def __init__(self, model_path: str, preset: str,
                 batch_size: int = 16,
                 threads: Optional[int] = None) -> None:
        if preset not in PRESETS:
            raise ValueError(
                f"preset {preset!r} không có; chọn một trong "
                f"{sorted(PRESETS)} / unknown preset")
        if batch_size < 1:
            raise ValueError("batch_size phải >= 1")
        try:
            import numpy  # noqa: F401
            import onnxruntime
            from PIL import Image  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "OnnxEmbedder cần extra tùy chọn: "
                "pip install 'vision-dedup-lab[neural]' "
                f"(thiếu {exc.name})") from exc
        self.preset_name = preset
        self.preset = PRESETS[preset]
        self.batch_size = batch_size
        options = onnxruntime.SessionOptions()
        if threads:
            options.intra_op_num_threads = threads
        self._session = onnxruntime.InferenceSession(
            model_path, options, providers=["CPUExecutionProvider"])
        self._input_name = self._session.get_inputs()[0].name

    def _preprocess(self, image) -> "object":
        """PIL image -> CHW float32 array, preset mean/std.

        Resize so the shorter side is the input size, then centre
        crop -- the standard CLIP/DINO evaluation transform.  Square
        inputs (CIFAR, most thumbnails) are a plain resize.
        """
        import numpy as np
        from PIL import Image

        size = self.preset["input_size"]
        img = image.convert("RGB")
        w, h = img.size
        scale = size / min(w, h)
        if scale != 1.0:
            img = img.resize((round(w * scale), round(h * scale)),
                             Image.BICUBIC)
        w, h = img.size
        left, top = (w - size) // 2, (h - size) // 2
        img = img.crop((left, top, left + size, top + size))
        arr = np.asarray(img, dtype=np.float32) / 255.0
        mean = np.array(self.preset["mean"], dtype=np.float32)
        std = np.array(self.preset["std"], dtype=np.float32)
        return ((arr - mean) / std).transpose(2, 0, 1)

    def embed_images(self, images: Iterable) -> List[List[float]]:
        """Embed PIL images, L2-normalised, in input order."""
        import numpy as np

        images = list(images)
        out: List[List[float]] = []
        for start in range(0, len(images), self.batch_size):
            batch = np.stack([self._preprocess(im)
                              for im in images[start:start + self.batch_size]])
            result = self._session.run(None, {self._input_name: batch})[0]
            if self.preset["output"] == "cls":
                if result.ndim != 3:
                    raise ValueError(
                        f"preset cls chờ output [batch, tokens, dim], "
                        f"nhận shape {result.shape}")
                result = result[:, 0, :]
            elif result.ndim != 2:
                raise ValueError(
                    f"preset image_embeds chờ output [batch, dim], "
                    f"nhận shape {result.shape}")
            norms = np.linalg.norm(result, axis=1, keepdims=True)
            if np.any(norms == 0):
                raise ValueError("model trả vector 0 / zero embedding")
            out.extend((result / norms).astype(float).tolist())
        return out

    def embed_paths(self, paths: Sequence[str]) -> Dict[str, List[float]]:
        """Embed image files; keys are the paths as given."""
        from PIL import Image

        images = []
        for path in paths:
            with Image.open(path) as img:
                images.append(img.convert("RGB").copy())
        return dict(zip(paths, self.embed_images(images)))
