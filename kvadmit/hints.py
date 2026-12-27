"""Experimental client hints for vLLM's per-request selective offload option."""

from __future__ import annotations

import secrets
from collections.abc import Iterator, Sequence
from contextlib import contextmanager

from .cache import PrefixCache
from .plan import token_keys


def _empty(_i: int) -> None:
    return None


class OffloadHints:
    """Estimate a prefix cap from serial requests to one isolated model replica.

    This is a local simulation, not a query of the server's actual KV state.
    It never reads an API key or sends a request. The caller owns the client.
    """

    def __init__(
        self, capacity: int, block_tokens: int, *, policy: str = "adaptive", tolerance: float = 0.01
    ):
        if type(block_tokens) is not int or not 0 < block_tokens <= 1048576:
            raise ValueError("invalid block size")
        self.block_tokens = block_tokens
        self._config = dict(capacity=capacity, policy=policy, tolerance=tolerance)
        self._busy = False
        self.reset()

    def reset(self) -> None:
        if self._busy:
            raise RuntimeError("cannot reset during a request")
        self._cache = PrefixCache(**self._config)
        self._salt = secrets.token_bytes(16)

    @contextmanager
    def request(self, token_ids: Sequence[int]) -> Iterator[dict]:
        """Yield an OpenAI-compatible extra_body for one complete request.

        Use after applying the chat template. Consume streaming responses
        inside the context. On a failed call forget all estimated residency.
        """
        if self._busy:
            raise RuntimeError("only one in-flight request per planner is supported")
        if not len(token_ids):
            raise ValueError("empty prompt")
        keys = token_keys(token_ids, self.block_tokens, self._salt)
        self._busy = True
        succeeded = False
        try:
            d = self._cache.commit(keys, _empty)
            cap = (d.hits + d.stored) * self.block_tokens
            yield {"kv_transfer_params": {"max_offload_tokens": cap}}
            succeeded = True
        finally:
            self._busy = False
            if not succeeded:
                self.reset()
