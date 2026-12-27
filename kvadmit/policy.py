"""Causal store admission for a prefix-addressed KV offload tier."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Hashable, Sequence
from dataclasses import dataclass

POLICIES = ("always", "second", "fixed", "adaptive")


@dataclass(slots=True)
class _Bucket:
    reused: int = 0
    resolved: int = 0

    def observe(self, reused: bool) -> None:
        # Bound the history so yesterday's workload doesn't dominate forever.
        if self.resolved >= 2048:
            self.resolved //= 2
            self.reused //= 2
        self.reused += int(reused)
        self.resolved += 1

    def estimate(self) -> float:
        # Two successes in ten pseudo-observations. New classes get a trial.
        return (self.reused + 2) / (self.resolved + 10)


def prefix_length(keys: Sequence[Hashable], index: dict, limit: int) -> int:
    n = min(len(keys), limit)
    for i in range(n):
        if keys[i] not in index:
            return i
    return n


class Admission:
    """One controller per serial store, called once per completed prompt.

    Keys are unique, chained block IDs (including every previous block) in
    prefix order. A repeated ID must denote the same complete causal prefix.
    All lengths, including capacity and the return value, are in blocks.
    """

    def __init__(self, capacity: int, policy: str = "adaptive", *, tolerance: float = 0.01):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("capacity must be a positive integer")
        if policy not in POLICIES:
            raise ValueError(f"policy must be one of {POLICIES}")
        if not 0 <= tolerance <= 1:
            raise ValueError("tolerance must be between zero and one")
        self.capacity = capacity
        self.policy = policy
        self.tolerance = tolerance
        self.price = 0.10
        # The LRU holds no KV data. A pending entry points to the bucket
        # responsible for the decision at insertion. None means resolved.
        self._shadow: OrderedDict[Hashable, _Bucket | None] = OrderedDict()
        self._buckets: dict[tuple[int, int], _Bucket] = {}

    @property
    def tracked_blocks(self) -> int:
        return len(self._shadow)

    def cutoff(self, keys: Sequence[Hashable], resident: int) -> int:
        """Return an *exclusive* end. Transfer only keys[resident:end]."""
        n = min(len(keys), self.capacity)
        if type(resident) is not int or not 0 <= resident <= n:
            raise ValueError("resident must be a valid prefix length")
        if not n or self.policy == "always":
            return n

        h = prefix_length(keys, self._shadow, n)
        # The reference cache is metadata only. A shadow hit earns admission,
        # never a physical cache hit. A rejected suffix can earn a second try.
        end = max(resident, h)
        if self.policy == "adaptive":
            # Feedback in block units. Positive excess misses lower the price
            # of a write. This is a soft target, not a per-trace guarantee.
            excess = h - resident
            slack = self.tolerance * (len(keys) - h)
            self.price = min(0.95, max(0.0, self.price + (slack - excess) / self.capacity))

        bucket = None
        if h < n and self.policy != "second":
            # Split the matched fraction at 0, 1/2 and 9/10. Logarithmic
            # length bins distinguish small edits from bulk cold inputs.
            depth = 0 if h == 0 else 1 if 2 * h < n else 2 if 10 * h < 9 * n else 3
            feature = (depth, (n - h).bit_length())
            bucket = self._buckets.get(feature)
            if bucket is None:
                bucket = self._buckets[feature] = _Bucket()
            if bucket.estimate() >= self.price:
                end = n

        self._observe(keys, h, n, bucket)
        return end

    def _observe(self, keys: Sequence[Hashable], h: int, n: int, bucket: _Bucket | None) -> None:
        # Admit even rejected suffixes to the shadow. Label once on FIRST
        # reuse or on eviction. Pending entries are never assumed negative.
        shadow = self._shadow
        protect = len(shadow) + n - h > self.capacity
        for i in range(h):
            key = keys[i]
            old = shadow[key]
            if old is not None:
                old.observe(True)
                shadow[key] = None
            if protect:
                shadow.move_to_end(key)
        while len(shadow) + (n - h) > self.capacity:
            _, old = shadow.popitem(last=False)
            if old is not None:
                old.observe(False)
        # Insert in final recency order. Only already-present keys have
        # to be moved after this. The shadow never holds KV payloads.
        for i in range(n - 1, h - 1, -1):
            shadow[keys[i]] = bucket
        # Parents must be newer than their children. No orphaned suffixes.
        for i in range(h - 1, -1, -1):
            shadow.move_to_end(keys[i])
