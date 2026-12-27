"""Serial replay of an LRU GPU, a CPU offload tier and optional finite storage."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import secrets
import struct
import sys
from collections import OrderedDict
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from .policy import Admission, prefix_length

STRATEGIES = ("gpu-only", "always", "second", "fixed", "adaptive")


def token_keys(tokens: Sequence[int], size: int, salt: bytes) -> tuple[int, ...]:
    """In-memory chained IDs. No token IDs, text or stable fingerprints leave the process."""
    if type(size) is not int or not 0 < size <= 1048576:
        raise ValueError("invalid block size")
    if any(type(t) is not int or not 0 <= t < 2**32 for t in tokens):
        raise ValueError("token IDs must be nonnegative 32-bit integers")
    digest = hashlib.blake2b(digest_size=16, key=salt)
    keys = []
    pack = struct.Struct(f"<{size}I").pack
    for i in range(0, len(tokens) - size + 1, size):
        digest.update(pack(*tokens[i : i + size]))
        keys.append(int.from_bytes(digest.digest(), "little"))
    return tuple(keys)


@dataclass(frozen=True, slots=True)
class Prompt:
    keys: tuple[int, ...]
    tokens: int
    count: bool = True


def prompts(path: Path, size: int, warmup: float = 0, limit: int = 0) -> Iterable[Prompt]:
    """Input order is execution order. Timestamp is in milliseconds."""
    salt = secrets.token_bytes(16)
    previous = -math.inf
    mode = None
    with path.open(encoding="utf-8-sig") as src:
        for number, line in enumerate(src, 1):
            try:
                r = json.loads(line)
                if not isinstance(r, dict):
                    raise ValueError
                now = r.get("timestamp", None if warmup else number)
                if type(now) not in (int, float) or not math.isfinite(now) or now < previous:
                    raise ValueError
                previous = now
                kind = "token_ids" if "token_ids" in r else "hash_ids"
                if (mode and mode != kind) or ("hash_ids" in r and "token_ids" in r):
                    raise ValueError
                mode = kind
                values = r[kind]
                if not isinstance(values, list):
                    raise ValueError
                tokens = len(values) if kind == "token_ids" else r["input_length"]
                if type(tokens) is not int or tokens <= 0 or r.get("input_length", tokens) != tokens:
                    raise ValueError
                if limit and tokens > limit:
                    continue
                if kind == "token_ids":
                    keys = token_keys(values, size, salt)
                else:
                    full = tokens // size
                    if not full <= len(values) <= (tokens + size - 1) // size:
                        raise ValueError
                    keys = tuple(values[:full])
                    if any(type(k) is not int for k in keys) or len(set(keys)) != full:
                        raise ValueError
            except (KeyError, TypeError, ValueError, OverflowError):
                raise ValueError(
                    f"invalid record at line {number}: check timestamps, block size and IDs"
                ) from None
            yield Prompt(keys, tokens, now >= 1000 * warmup)


@dataclass(frozen=True)
class Layout:
    gpu: int = 625
    cpu: int = 2500
    storage: int = 0
    block: int = 512
    tracker: int | None = None
    tolerance: float = 0.01

    def __post_init__(self):
        if any(type(k) is not int or k < 0 for k in (self.gpu, self.cpu, self.storage, self.block)):
            raise ValueError("capacities must be nonnegative integers")
        if self.cpu < 1 or not 1 <= self.block <= 1048576:
            raise ValueError("CPU capacity and block size must be positive")
        if self.tracker is not None and (type(self.tracker) is not int or self.tracker < 1):
            raise ValueError("tracker must be positive")
        if not 0 <= self.tolerance <= 1:
            raise ValueError("tolerance must be in [0, 1]")


@dataclass
class Stats:
    policy: str
    requests: int = 0
    tokens: int = 0
    gpu_hits: int = 0
    cpu_loads: int = 0
    storage_loads: int = 0
    cpu_writes: int = 0
    storage_writes: int = 0
    prefill: int = 0

    def report(self, layout: Layout) -> dict:
        return {
            "gpu": layout.gpu,
            "cpu": layout.cpu,
            "storage": layout.storage,
            "block": layout.block,
            "tracker": layout.tracker or 4 * layout.cpu,
            **asdict(self),
            "hit_pct": round(100 * (self.tokens - self.prefill) / self.tokens, 5),
        }


def _refresh(tier: OrderedDict, keys, cap: int):
    # Tie-break by depth within a request. Keep shallower chunks longer.
    for key in reversed(keys):
        tier[key] = None
        tier.move_to_end(key)
    while len(tier) > cap:
        tier.popitem(last=False)


class _Tier:
    def __init__(self, config: Layout, name: str):
        self.cfg = config
        self.stats = Stats(name)
        self.cpu = OrderedDict()
        self.storage = OrderedDict()
        self.tracker = OrderedDict()
        self.gate = (
            Admission(max(config.cpu, config.storage), name, tolerance=config.tolerance)
            if name in ("adaptive", "fixed")
            else None
        )

    def step(self, prompt: Prompt, gpu: int, readable: int):
        keys, cfg, s = prompt.keys, self.cfg, self.stats
        hit = gpu
        cold_reads = []
        new = []
        disk_written = 0
        if s.policy != "gpu-only":
            # Only a contiguous chain is useful. Do not count a later block
            # found after a gap. Reads complete before stores in this model.
            while hit < readable:
                k = keys[hit]
                if k not in self.cpu:
                    if k not in self.storage:
                        break
                    cold_reads.append(k)
                hit += 1
            # If the CPU/storage tier was read, offer only the missing suffix.
            # Otherwise the connector may offer the entire computed prompt.
            start = hit if hit > gpu else 0
            offered = keys[start:]
            if s.policy == "second":
                new = [k for k in offered if k not in self.cpu and k in self.tracker]
                _refresh(self.tracker, offered, cfg.tracker or 4 * cfg.cpu)
            else:
                end = self.gate.cutoff(keys, min(hit, self.gate.capacity)) if self.gate else len(keys)
                new = [k for k in keys[start:end] if k not in self.cpu]
            # A promoted storage page is a load, not a GPU-to-host write.
            selected = set(new)
            touched = [k for k in keys[gpu:hit]]
            touched.extend(k for k in offered if k in self.cpu or k in selected)
            _refresh(self.cpu, touched, cfg.cpu)
            if cfg.storage:
                disk_written = sum(k not in self.storage for k in new)
                _refresh(self.storage, cold_reads + new, cfg.storage)
        if prompt.count:
            s.requests += 1
            s.tokens += prompt.tokens
            s.gpu_hits += gpu
            s.cpu_loads += hit - gpu - len(cold_reads)
            s.storage_loads += len(cold_reads)
            s.cpu_writes += len(new)
            s.storage_writes += disk_written
            s.prefill += prompt.tokens - hit * cfg.block


def compare(stream: Iterable[Prompt], layout: Layout, policies=STRATEGIES) -> list[dict]:
    gpu = OrderedDict()
    names = tuple(dict.fromkeys(policies))
    if not names or not set(names) <= set(STRATEGIES):
        raise ValueError("unknown or empty policy list")
    tiers = [_Tier(layout, p) for p in names]
    for p in stream:
        if p.tokens <= 0 or p.tokens // layout.block != len(p.keys):
            raise ValueError("inconsistent prompt length")
        # Leave one input token for next-token logits, even at an exact boundary.
        readable = (p.tokens - 1) // layout.block
        hits = prefix_length(p.keys, gpu, readable)
        for tier in tiers:
            tier.step(p, hits, readable)
        _refresh(gpu, p.keys, layout.gpu)
    if not tiers[0].stats.requests:
        raise ValueError("no requests remain after warm-up and filtering")
    return [t.stats.report(layout) for t in tiers]


def choose(rows: list[dict], budget_pct: float) -> dict:
    """Minimize block writes subject to the user's observed prefill budget."""
    if not math.isfinite(budget_pct) or budget_pct < 0:
        raise ValueError("budget must be nonnegative")
    base = next(r for r in rows if r["policy"] == "always")
    allowed = base["prefill"] * (1 + budget_pct / 100)
    return min(
        (r for r in rows if r["prefill"] <= allowed),
        key=lambda r: (r["cpu_writes"] + r["storage_writes"], r["prefill"], r["storage_loads"]),
    )


def main(argv):
    ap = argparse.ArgumentParser(prog="kvadmit plan", description=__doc__)
    ap.add_argument("path", type=Path, help="JSONL with hash_ids + input_length, or token_ids")
    ap.add_argument("--gpu", type=int, default=625, help="GPU slots")
    ap.add_argument("--cpu", type=int, default=2500, help="CPU slots")
    ap.add_argument("--storage", type=int, nargs="+", default=[0], help="backing store sizes in slots")
    ap.add_argument("--tracker", type=int, help="IDs tracked for second-use admission (default: 4 x CPU)")
    ap.add_argument("--block", type=int, default=512, help="tokens per block")
    ap.add_argument("--warmup", type=float, default=0, help="seconds to warm up (timestamps in ms)")
    ap.add_argument("--max-prompt", type=int, default=0, help="skip longer prompts (0 keeps all)")
    ap.add_argument("--budget", type=float, default=1, help="permitted extra prefill %% vs always")
    ap.add_argument("--csv", action="store_true")
    args = ap.parse_args(argv)
    if args.max_prompt < 0 or not math.isfinite(args.warmup) or args.warmup < 0:
        ap.error("expected a nonnegative warm-up and max prompt length")
    writer = None
    for slots in args.storage:
        try:
            layout = Layout(args.gpu, args.cpu, slots, args.block, args.tracker)
            rows = compare(prompts(args.path, args.block, args.warmup, args.max_prompt), layout)
            pick = choose(rows, args.budget)
        except (OSError, ValueError) as err:
            ap.error(str(err))
        if args.csv:
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
                writer.writeheader()
            writer.writerows(rows)
            continue
        print(
            f"{rows[0]['requests']:,} requests | {args.block} tokens/block | GPU {args.gpu:,} | "
            f"CPU {args.cpu:,} | storage {slots:,}"
        )
        print(
            f"{'policy':<10} {'hit rate':>9} {'prefill tokens':>17} {'CPU writes':>12} "
            f"{'disk writes':>12} {'disk loads':>12}"
        )
        for r in rows:
            print(
                f"{r['policy']:<10} {r['hit_pct']:8.2f}% {r['prefill']:17,} {r['cpu_writes']:12,} "
                f"{r['storage_writes']:12,} {r['storage_loads']:12,}"
            )
        print(f"Fewest total block writes within +{args.budget:g}% prefill vs always: {pick['policy']}\n")
