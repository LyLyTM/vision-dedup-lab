"""vision-dedup-lab: perceptual-hash near-duplicate & leakage scanner."""

from .index import BKTree, MultiIndex, UnionFind
from .hashes import (HASHERS, SEGMENT_WINDOWS, crop_fraction, format_hash,
                     hamming, hash_image, hash_image_segments,
                     segment_distance, segment_hashes)
from .scan import ScanReport, scan

__version__ = "0.2.0"
__all__ = [
    "BKTree", "MultiIndex", "UnionFind", "HASHERS", "SEGMENT_WINDOWS",
    "ScanReport", "crop_fraction", "format_hash", "hamming", "hash_image",
    "hash_image_segments", "scan", "segment_distance", "segment_hashes",
    "__version__",
]
