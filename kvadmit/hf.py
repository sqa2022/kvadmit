"""Optional one-request-at-a-time Llama adapter for Transformers 4.57.6."""

from __future__ import annotations

import hashlib
import struct
from collections.abc import Sequence

import torch
from transformers import DynamicCache

from .cache import Decision, PrefixCache


def _ids(tokens: Sequence[int], size: int) -> list[bytes]:
    # One incremental digest, snapshotted after each whole block. Leave
    # at least one prompt token uncached to obtain its next-token logits.
    h = hashlib.blake2b(digest_size=32)
    keys = []
    pack = struct.Struct(f"<{size}I").pack
    for i in range(0, (len(tokens) - 1) // size * size, size):
        h.update(pack(*tokens[i : i + size]))
        keys.append(h.digest())
    return keys


class LlamaPrefixCache:
    """Reuses full prefix KV pages across unpadded prompts from one trust domain.

    Keep model weights, tokenizer, adapters and attention settings fixed
    throughout the lifetime of this object. One model on one device.
    """

    def __init__(self, model, capacity: int, block_size: int = 16, policy: str = "adaptive"):
        if type(block_size) is not int or block_size < 1:
            raise ValueError("block_size must be a positive integer")
        if model.config.model_type != "llama" or getattr(model.config, "sliding_window", None):
            raise ValueError("this adapter expects full-attention Llama")
        if getattr(model.config, "rope_scaling", None):
            raise ValueError("only fixed default RoPE is supported by this adapter")
        if model.training:
            raise ValueError("call model.eval() before caching")
        self.model = model
        self.size = block_size
        self.pages = PrefixCache[torch.Tensor](capacity, policy)
        self.bytes_written = 0

    @torch.inference_mode()
    def prefill(self, tokens: Sequence[int]) -> tuple[torch.Tensor, Decision]:
        """Return final-position logits [1, vocab_size] and admission counters."""
        if self.model.training:
            raise ValueError("inference mode required")
        if not 0 < len(tokens) <= self.model.config.max_position_embeddings:
            raise ValueError("a nonempty prompt within the model context limit is required")
        keys = _ids(tokens, self.size)
        device = self.model.device
        cached = self.pages.lookup(keys)
        past = DynamicCache()
        if cached:
            prefix = torch.cat(cached, dim=-2).to(device)
            for i, layer in enumerate(prefix):
                past.update(layer[0], layer[1], i)
        start = len(cached) * self.size
        del cached
        x = torch.tensor([tokens[start:]], dtype=torch.long, device=device)
        out = self.model(input_ids=x, past_key_values=past, use_cache=True, logits_to_keep=1)
        state = out.past_key_values

        def store(i: int) -> torch.Tensor:
            block = slice(i * self.size, (i + 1) * self.size)
            # Stack allocates an independent page even on CPU. A view would
            # hold the whole request in memory, including rejected suffixes.
            page = torch.stack([kv[..., block, :] for layer in state for kv in layer])
            page = page.unflatten(0, (-1, 2)).cpu()
            self.bytes_written += page.numel() * page.element_size()
            return page

        stats = self.pages.commit(keys, store)
        return out.logits[:, -1, :], stats
