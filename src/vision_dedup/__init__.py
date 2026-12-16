"""vision-dedup-lab: perceptual-hash near-duplicate & leakage scanner."""

from .index import BKTree, MultiIndex, UnionFind
from .hashes import HASHERS, format_hash, hamming, hash_image
from .scan import ScanReport, scan

__version__ = "0.1.0"
__all__ = [
    "BKTree", "MultiIndex", "UnionFind", "HASHERS", "ScanReport",
    "format_hash", "hamming", "hash_image", "scan", "__version__",
]
