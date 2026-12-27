"""Replay policies against the same requests and the same residency limit."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass

from .cache import PrefixCache
from .policy import POLICIES
from .trace import BLOCK_SIZE, Request


@dataclass
class Result:
    workload: str
    capacity: int
    policy: str
    requests: int = 0
    input_tokens: int = 0
    full_blocks: int = 0
    hit_blocks: int = 0
    writes: int = 0

    @property
    def prefill(self) -> int:
        return self.input_tokens - self.hit_blocks * BLOCK_SIZE

    def report(self, base: Result) -> dict:
        def pct(x: int, y: int):
            return round(100 * x / y, 4) if y else None

        return {
            **asdict(self),
            "prefill": self.prefill,
            "hit_pct": pct(self.input_tokens - self.prefill, self.input_tokens),
            "writes_saved_pct": pct(base.writes - self.writes, base.writes),
            "prefill_delta_pct": pct(self.prefill - base.prefill, base.prefill),
        }


def _no_payload(i: int) -> None:
    return None


def replay(
    requests: Iterable[Request], name: str, capacity: int, policies=POLICIES, tolerance: float = 0.01
) -> list[dict]:
    pairs = [
        (PrefixCache(capacity, p, tolerance=tolerance), Result(name, capacity, p))
        for p in dict.fromkeys(("always", *policies))
    ]
    for keys, tokens in requests:
        for cache, result in pairs:
            step = cache.commit(keys, _no_payload)
            result.requests += 1
            result.input_tokens += tokens
            result.full_blocks += len(keys)
            result.hit_blocks += step.hits
            result.writes += step.stored
    if not pairs[0][1].requests:
        raise ValueError("empty trace")
    return [result.report(pairs[0][1]) for _, result in pairs]
