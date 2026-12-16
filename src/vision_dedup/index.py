"""Near-duplicate search over 64-bit hashes: multi-index hashing + BK-tree.

Why not just a BK-tree? Hamming distances between random 64-bit hashes
concentrate tightly around 32 (±4), so at a search radius of ~10 the
triangle-inequality window [d-r, d+r] contains almost every edge and
the tree barely prunes (measured: only ~1.3x fewer distance
evaluations than brute force — see docs/benchmark-results.md).

Multi-index hashing (Norouzi et al., "Fast Exact Search in Hamming
Space with Multi-Index Hashing", TPAMI 2014) fits this regime: split
the hash into m blocks; if two hashes differ in <= r bits, at least one
block differs in <= floor(r/m) bits (pigeonhole). Enumerating all
variants of each query block within that small radius and looking them
up in per-block hash tables yields a tiny candidate set, which is then
verified exactly. Results are exact, not approximate.
"""
from __future__ import annotations

from itertools import combinations
from typing import Dict, Iterator, List, Tuple

from .hashes import hamming

HASH_BITS = 64


def _variants(value: int, bits: int, radius: int) -> Iterator[int]:
    """All `bits`-bit values within Hamming distance `radius` of value."""
    yield value
    positions = range(bits)
    for k in range(1, radius + 1):
        for combo in combinations(positions, k):
            v = value
            for p in combo:
                v ^= 1 << p
            yield v


class MultiIndex:
    """Exact Hamming-radius search via multi-index hashing.

    m=4 blocks of 16 bits suits radii up to ~12: the per-block radius
    floor(r/4) stays <= 3, so variant enumeration stays cheap
    (<= 697 lookups/block) while candidate sets stay under a few
    percent of the dataset. Larger radii fall back to a linear scan,
    where no index structure helps much anyway.
    """

    def __init__(self, blocks: int = 4) -> None:
        if HASH_BITS % blocks:
            raise ValueError("blocks must divide 64")
        self.blocks = blocks
        self.block_bits = HASH_BITS // blocks
        self._mask = (1 << self.block_bits) - 1
        self._tables: List[Dict[int, List[str]]] = [dict() for _ in range(blocks)]
        self._hashes: Dict[str, int] = {}
        self.distance_evals = 0   # exact verifications performed
        self.table_lookups = 0    # variant lookups performed

    def __len__(self) -> int:
        return len(self._hashes)

    def _block(self, value: int, i: int) -> int:
        return (value >> (i * self.block_bits)) & self._mask

    def add(self, value: int, item_id: str) -> None:
        self._hashes[item_id] = value
        for i in range(self.blocks):
            self._tables[i].setdefault(self._block(value, i), []).append(item_id)

    def search(self, value: int, radius: int) -> Iterator[Tuple[str, int]]:
        """Yield (item_id, distance) for every entry within `radius`."""
        block_radius = radius // self.blocks
        if block_radius > 3:
            candidates = list(self._hashes)
        else:
            seen: set[str] = set()
            candidates = []
            for i in range(self.blocks):
                table = self._tables[i]
                for variant in _variants(self._block(value, i),
                                         self.block_bits, block_radius):
                    self.table_lookups += 1
                    for item_id in table.get(variant, ()):
                        if item_id not in seen:
                            seen.add(item_id)
                            candidates.append(item_id)
        for item_id in candidates:
            self.distance_evals += 1
            d = hamming(value, self._hashes[item_id])
            if d <= radius:
                yield item_id, d


class _Node:
    __slots__ = ("value", "ids", "children")

    def __init__(self, value: int, item_id: str) -> None:
        self.value = value
        self.ids: List[str] = [item_id]
        self.children: Dict[int, "_Node"] = {}


class BKTree:
    """Classic BK-tree, kept as a comparison baseline (see module doc)."""

    def __init__(self) -> None:
        self._root: _Node | None = None
        self._size = 0
        self.distance_evals = 0

    def __len__(self) -> int:
        return self._size

    def add(self, value: int, item_id: str) -> None:
        self._size += 1
        if self._root is None:
            self._root = _Node(value, item_id)
            return
        node = self._root
        while True:
            d = hamming(value, node.value)
            if d == 0:
                node.ids.append(item_id)
                return
            child = node.children.get(d)
            if child is None:
                node.children[d] = _Node(value, item_id)
                return
            node = child

    def search(self, value: int, radius: int) -> Iterator[Tuple[str, int]]:
        if self._root is None:
            return
        stack = [self._root]
        while stack:
            node = stack.pop()
            self.distance_evals += 1
            d = hamming(value, node.value)
            if d <= radius:
                for item_id in node.ids:
                    yield item_id, d
            lo, hi = d - radius, d + radius
            for edge, child in node.children.items():
                if lo <= edge <= hi:
                    stack.append(child)


class UnionFind:
    """Disjoint-set union with path compression, for duplicate clusters."""

    def __init__(self) -> None:
        self._parent: Dict[str, str] = {}

    def find(self, x: str) -> str:
        parent = self._parent.setdefault(x, x)
        if parent != x:
            self._parent[x] = self.find(parent)
            return self._parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self._parent[rb] = ra

    def groups(self) -> List[List[str]]:
        by_root: Dict[str, List[str]] = {}
        for x in list(self._parent):
            by_root.setdefault(self.find(x), []).append(x)
        return [sorted(g) for g in by_root.values() if len(g) > 1]
