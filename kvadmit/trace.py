"""Serial, full-block prompt replay. No session hints or next-use labels."""

from __future__ import annotations

import json
import shutil
import struct
import subprocess
from collections.abc import Iterator
from pathlib import Path
from typing import BinaryIO, NamedTuple

BLOCK_SIZE = 512
_MAGIC = 0x6C63700000000001
_HEADER = 8192
# Skip arrival, chat, session, user and next-use fields entirely.
_RECORD = struct.Struct("<8xq32xIi12x")


class Request(NamedTuple):
    keys: tuple[int, ...]
    tokens: int


def _exact(stream: BinaryIO, n: int) -> bytes:
    data = stream.read(n)
    if len(data) != n:
        raise ValueError(f"truncated LCP trace: expected {n} bytes, got {len(data)}")
    return data


def read_lcp(stream: BinaryIO) -> Iterator[Request]:
    """LCP v1, completion order. Take the final chained ID of each 512-token group."""
    header = _exact(stream, _HEADER)
    magic, version, _, requests, blocks, *rest = struct.unpack_from("<12Q", header)
    if (magic, version, header[-8:]) != (_MAGIC, 1, struct.pack("<Q", _MAGIC)):
        raise ValueError("expected LCP v1")
    unit = rest[-1]
    if unit < 1 or BLOCK_SIZE % unit:
        raise ValueError("source block size must divide 512")
    group = BLOCK_SIZE // unit
    # Each entry is (id, next_access_delta). Never decode the second field.
    entry = struct.Struct(f"<{(group - 1) * 16}xQ8x")
    previous = -1
    seen = 0
    for _ in range(requests):
        completed, n, tokens = _RECORD.unpack(_exact(stream, _RECORD.size))
        if completed < previous or tokens < 0 or n > 10_000_000:
            raise ValueError("invalid LCP request order or size")
        if not tokens // unit <= n <= (tokens + unit - 1) // unit:
            raise ValueError("inconsistent LCP block count")
        previous = completed
        raw = _exact(stream, n * 16)
        seen += n
        data = memoryview(raw)[: (tokens // BLOCK_SIZE) * entry.size]
        yield Request(tuple(v for (v,) in entry.iter_unpack(data)), tokens)
    if seen != blocks or stream.read(1):
        raise ValueError("LCP length disagrees with header")


def read_jsonl(path: Path) -> Iterator[Request]:
    last = float("-inf")
    with path.open(encoding="utf-8") as src:
        for i, line in enumerate(src, 1):
            r = json.loads(line)
            now = r.get("timestamp", i)
            tokens = r["input_length"]
            ids = r["hash_ids"]
            if now < last:
                raise ValueError(f"timestamp decreased on line {i}")
            last = now
            if type(tokens) is not int or tokens < 0 or not isinstance(ids, list):
                raise ValueError(f"invalid input length or ids on line {i}")
            count = tokens // BLOCK_SIZE
            if not count <= len(ids) <= (tokens + BLOCK_SIZE - 1) // BLOCK_SIZE:
                raise ValueError(f"expected 512-token blocks on line {i}")
            keys = tuple(ids[:count])
            if len(set(keys)) != count or any(type(k) is not int for k in keys):
                raise ValueError(f"expected distinct chained integer ids on line {i}")
            yield Request(keys, tokens)


def read_trace(path: Path) -> Iterator[Request]:
    if path.suffix == ".lcp":
        with path.open("rb") as src:
            yield from read_lcp(src)
    elif path.name.endswith(".lcp.zst"):
        try:
            import zstandard
        except ImportError:
            cmd = shutil.which("zstd")
            if not cmd:
                raise SystemExit("Install zstandard or put zstd on PATH to read .lcp.zst")
            with subprocess.Popen([cmd, "-cdq", "--", str(path)], stdout=subprocess.PIPE) as p:
                try:
                    yield from read_lcp(p.stdout)
                    if p.wait():
                        raise ValueError("zstd returned a decompression error")
                finally:
                    if p.poll() is None:
                        p.terminate()
        else:
            with path.open("rb") as raw, zstandard.ZstdDecompressor().stream_reader(raw) as src:
                yield from read_lcp(src)
    else:
        yield from read_jsonl(path)


def demo() -> Iterator[Request]:
    """Synthetic mixed requests for exercising the CLI without a download."""
    for i in range(1200):
        shared = () if i % 3 == 0 else (1, 2, 3, 4)
        start = 10 + 12 * i
        keys = shared + tuple(range(start, start + 12))
        yield Request(keys, 512 * len(keys) + 84)
        if i % 9 == 1:
            yield Request(keys, 512 * len(keys) + 177)
