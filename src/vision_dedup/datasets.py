"""Readers for public benchmark datasets in their raw on-disk form.

Currently: CIFAR-10 binary release (``cifar-10-batches-bin/``), the
format distributed at https://www.cs.toronto.edu/~kriz/cifar.html —
five ``data_batch_*.bin`` training files plus ``test_batch.bin``,
each record 3073 bytes: 1 label byte, then the red, green and blue
32x32 planes in row-major order.

The reader streams records and converts to the same grayscale matrix
representation the hashers consume, using the ITU-R 601-2 luma weights
Pillow's ``convert("L")`` uses, so hashes computed here match hashes
computed from the same images saved as PNG/JPEG files (up to the
rounding Pillow applies). No dataset is bundled with this package;
point the reader at a copy you downloaded yourself.
"""
from __future__ import annotations

import os
from typing import Iterator, List, Tuple

from .hashes import Matrix

CIFAR10_CLASSES: Tuple[str, ...] = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)

_RECORD_BYTES = 1 + 3 * 32 * 32  # label + RGB planes
_TRAIN_FILES = tuple(f"data_batch_{i}.bin" for i in range(1, 6))
_TEST_FILE = "test_batch.bin"


def cifar10_record_to_gray(record: bytes) -> Matrix:
    """Convert one 3073-byte CIFAR-10 binary record to a gray matrix."""
    if len(record) != _RECORD_BYTES:
        raise ValueError(
            f"CIFAR-10 record must be {_RECORD_BYTES} bytes, "
            f"got {len(record)}")
    red, green, blue = record[1:1025], record[1025:2049], record[2049:3073]
    return [[0.299 * red[y * 32 + x] + 0.587 * green[y * 32 + x]
             + 0.114 * blue[y * 32 + x] for x in range(32)]
            for y in range(32)]


def cifar10_record_to_rgb(record: bytes) -> Tuple[Matrix, Matrix, Matrix]:
    """Convert one 3073-byte CIFAR-10 binary record to (R, G, B) planes.

    Colour-aware verification (vision_dedup.verify.region_color_mad)
    needs the channels the luma projection discards.
    """
    if len(record) != _RECORD_BYTES:
        raise ValueError(
            f"CIFAR-10 record must be {_RECORD_BYTES} bytes, "
            f"got {len(record)}")
    planes = []
    for start in (1, 1025, 2049):
        plane = record[start:start + 1024]
        planes.append([[float(plane[y * 32 + x]) for x in range(32)]
                       for y in range(32)])
    return planes[0], planes[1], planes[2]


def iter_cifar10_binary(
        directory: str) -> Iterator[Tuple[str, int, int, Matrix, bytes]]:
    """Yield ``(split, index, label, gray, raw_pixels)`` per image.

    ``split`` is ``"train"`` for the five data batches (indices
    0..49999 in file order) and ``"test"`` for the test batch
    (0..9999). ``raw_pixels`` is the 3072 RGB bytes without the label,
    kept for exact-duplicate checks and pixel-space verification.
    Raises ``FileNotFoundError`` if a batch file is missing and
    ``ValueError`` if a file size is not a whole number of records.
    """
    plan = [("train", name) for name in _TRAIN_FILES]
    plan.append(("test", _TEST_FILE))
    counters = {"train": 0, "test": 0}
    for split, name in plan:
        path = os.path.join(directory, name)
        with open(path, "rb") as fh:
            data = fh.read()
        if len(data) % _RECORD_BYTES:
            raise ValueError(
                f"{name}: {len(data)} bytes is not a whole number of "
                f"{_RECORD_BYTES}-byte records")
        for off in range(0, len(data), _RECORD_BYTES):
            record = data[off:off + _RECORD_BYTES]
            index = counters[split]
            counters[split] += 1
            yield split, index, record[0], cifar10_record_to_gray(record), \
                record[1:]


def cifar10_class_counts(directory: str) -> dict:
    """Label histogram per split, without converting any pixels."""
    counts: dict = {}
    plan = [("train", name) for name in _TRAIN_FILES]
    plan.append(("test", _TEST_FILE))
    for split, name in plan:
        with open(os.path.join(directory, name), "rb") as fh:
            data = fh.read()
        hist = counts.setdefault(split, [0] * len(CIFAR10_CLASSES))
        for off in range(0, len(data), _RECORD_BYTES):
            hist[data[off]] += 1
    return counts
