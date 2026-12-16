"""vision-dedup-lab: perceptual-hash near-duplicate & leakage scanner."""

from .index import BKTree, MultiIndex, UnionFind
from .hashes import (HASHERS, SEGMENT_WINDOWS, crop_fraction, format_hash,
                     hamming, hash_image, hash_image_segments,
                     segment_distance, segment_hashes)
from .evidence import Evidence, WindowMatch, explain_images, explain_pair, window_name
from .scan import ScanReport, scan

__version__ = "0.5.0"
__all__ = [
    "BKTree", "MultiIndex", "UnionFind", "HASHERS", "SEGMENT_WINDOWS",
    "Evidence", "WindowMatch", "explain_images", "explain_pair",
    "window_name",
    "ScanReport", "crop_fraction", "format_hash", "hamming", "hash_image",
    "hash_image_segments", "scan", "segment_distance", "segment_hashes",
    "__version__",
]
