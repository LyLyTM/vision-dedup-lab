"""Readers for public benchmark datasets in their raw on-disk form.

Currently: the CIFAR-10 and CIFAR-100 binary releases, distributed at
https://www.cs.toronto.edu/~kriz/cifar.html. CIFAR-10
(``cifar-10-batches-bin/``) is five ``data_batch_*.bin`` training
files plus ``test_batch.bin``, each record 3073 bytes: 1 label byte,
then the red, green and blue 32x32 planes in row-major order.
CIFAR-100 (``cifar-100-binary/``) is ``train.bin`` plus ``test.bin``,
each record 3074 bytes: 1 coarse-label byte (20 superclasses),
1 fine-label byte (100 classes), then the same RGB planes. The two
label levels matter for leakage work: a random pair shares a
CIFAR-10 label 10% of the time but a CIFAR-100 fine label only 1%,
so same-label rates on CIFAR-100 are a far cleaner proxy for true
duplicates (v0.23 benchmark).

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


_CIFAR100_RECORD_BYTES = 2 + 3 * 32 * 32  # coarse + fine + RGB planes
_CIFAR100_FILES = (("train", "train.bin"), ("test", "test.bin"))
CIFAR100_FINE_CLASSES = 100
CIFAR100_COARSE_CLASSES = 20


def cifar100_record_to_gray(record: bytes) -> Matrix:
    """Convert one 3074-byte CIFAR-100 binary record to a gray matrix."""
    if len(record) != _CIFAR100_RECORD_BYTES:
        raise ValueError(
            f"CIFAR-100 record must be {_CIFAR100_RECORD_BYTES} bytes, "
            f"got {len(record)}")
    # Same pixels as a CIFAR-10 record shifted by one label byte.
    return cifar10_record_to_gray(record[1:])


def cifar100_record_to_rgb(
        record: bytes) -> Tuple[Matrix, Matrix, Matrix]:
    """Convert one 3074-byte CIFAR-100 binary record to (R, G, B)."""
    if len(record) != _CIFAR100_RECORD_BYTES:
        raise ValueError(
            f"CIFAR-100 record must be {_CIFAR100_RECORD_BYTES} bytes, "
            f"got {len(record)}")
    return cifar10_record_to_rgb(record[1:])


def iter_cifar100_binary(
        directory: str) -> Iterator[Tuple[str, int, int, int, Matrix, bytes]]:
    """Yield ``(split, index, fine, coarse, gray, raw_pixels)``.

    ``split`` is ``"train"`` (``train.bin``, indices 0..49999) then
    ``"test"`` (``test.bin``, 0..9999). Note the on-disk order is
    coarse label first, fine label second; the tuple puts fine first
    because it is the primary label for same-label analysis.
    ``raw_pixels`` is the 3072 RGB bytes without the label bytes.
    Raises ``FileNotFoundError`` if a file is missing and
    ``ValueError`` if a file size is not a whole number of records.
    """
    counters = {"train": 0, "test": 0}
    for split, name in _CIFAR100_FILES:
        path = os.path.join(directory, name)
        with open(path, "rb") as fh:
            data = fh.read()
        if len(data) % _CIFAR100_RECORD_BYTES:
            raise ValueError(
                f"{name}: {len(data)} bytes is not a whole number of "
                f"{_CIFAR100_RECORD_BYTES}-byte records")
        for off in range(0, len(data), _CIFAR100_RECORD_BYTES):
            record = data[off:off + _CIFAR100_RECORD_BYTES]
            index = counters[split]
            counters[split] += 1
            yield split, index, record[1], record[0], \
                cifar100_record_to_gray(record), record[2:]


def cifar100_class_counts(directory: str) -> dict:
    """Fine/coarse label histograms per split, no pixel conversion.

    Returns ``{split: {"fine": [100 counts], "coarse": [20 counts]}}``.
    The official release is exactly balanced (500 fine / 2500 coarse
    per train class, 100 / 500 per test class), so any deviation
    means the wrong file or a truncated download.
    """
    counts: dict = {}
    for split, name in _CIFAR100_FILES:
        with open(os.path.join(directory, name), "rb") as fh:
            data = fh.read()
        if len(data) % _CIFAR100_RECORD_BYTES:
            raise ValueError(
                f"{name}: {len(data)} bytes is not a whole number of "
                f"{_CIFAR100_RECORD_BYTES}-byte records")
        fine = [0] * CIFAR100_FINE_CLASSES
        coarse = [0] * CIFAR100_COARSE_CLASSES
        for off in range(0, len(data), _CIFAR100_RECORD_BYTES):
            coarse[data[off]] += 1
            fine[data[off + 1]] += 1
        counts[split] = {"fine": fine, "coarse": coarse}
    return counts


def cifar100_label_names(directory: str) -> Tuple[List[str], List[str]]:
    """Read ``(fine_names, coarse_names)`` from the label-name files."""
    def _read(name: str) -> List[str]:
        with open(os.path.join(directory, name), "r",
                  encoding="utf-8") as fh:
            return [line.strip() for line in fh if line.strip()]
    return _read("fine_label_names.txt"), _read("coarse_label_names.txt")
