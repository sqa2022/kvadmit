"""Small reference offload store. Payload creation is deliberately lazy."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass
from typing import Generic, TypeVar

from .policy import Admission, prefix_length

Page = TypeVar("Page")


@dataclass(frozen=True, slots=True)
class Decision:
    hits: int
    stored: int
    skipped: int


class PrefixCache(Generic[Page]):
    """Serial full-attention cache, evicting tails before their ancestors.

    One request at a time. Use a separate cache for each model, adapter,
    tenant and KV layout. Hold the same lock across lookup, forward and
    commit if sharing across threads. Do not mutate stored pages in place.
    """

    def __init__(self, capacity: int, policy: str = "adaptive", *, tolerance: float = 0.01):
        self.admission = Admission(capacity, policy, tolerance=tolerance)
        self._data: OrderedDict[Hashable, Page] = OrderedDict()

    def __len__(self) -> int:
        return len(self._data)

    def lookup(self, keys: Sequence[Hashable]) -> tuple[Page, ...]:
        """Peek without training. Call commit once, even on a full hit."""
        n = prefix_length(keys, self._data, self.admission.capacity)
        return tuple(self._data[keys[i]] for i in range(n))

    def commit(self, keys: Sequence[Hashable], make_page: Callable[[int], Page]) -> Decision:
        """Observe a completed request and fetch only the admitted payloads."""
        data = self._data
        capacity = self.admission.capacity
        hits = prefix_length(keys, data, capacity)
        end = self.admission.cutoff(keys, hits)
        # Protect matched ancestors while making room. A failed transfer can
        # leave a shorter correct prefix but cannot expose a missing page.
        if len(data) + end - hits > capacity:
            for i in range(hits):
                data.move_to_end(keys[i])
        written = hits
        try:
            for i in range(hits, end):
                if len(data) == capacity:
                    data.popitem(last=False)
                data[keys[i]] = make_page(i)
                written += 1
        finally:
            for i in range(written - 1, -1, -1):
                data.move_to_end(keys[i])
        return Decision(hits, written - hits, len(keys) - written)
