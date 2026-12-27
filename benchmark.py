"""Reproduce the full table. Downloads are optional and hash-checked."""

from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
import sys
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

from kvadmit.replay import replay
from kvadmit.trace import read_trace

MC = "https://raw.githubusercontent.com/kvcache-ai/Mooncake/d40ad176ab385d2885c186d243719ee4e1d7ed96/FAST25-release/traces/"
FI = "https://huggingface.co/datasets/harvardMadsys/2026_prefixcache/resolve/main/"
SMOL = "https://huggingface.co/HuggingFaceTB/SmolLM2-135M/resolve/93efa2f097d58c2a74874c7e644dbc9b0cee75a2/"
DATA = {
    "toolagent_trace.jsonl": (MC, "48a2db1a13d3bc05e6330140c64f604ba366df20d3c9e128b5c35a01c1fa5f71"),
    "conversation_trace.jsonl": (MC, "b8cbb061a85206d729d91cdc2981f43c9e0d99209dce588d3af5f7934408b9df"),
    "synthetic_trace.jsonl": (MC, "bd070915a98fc0ed264d7cfef2ce746002eb3076a695ec31ba2674c0111ec131"),
    "freeinference.lcp.zst": (FI, "39f75bbba1ce912546517802719ef7742d0db7fa53dcbc66681bba090aa5d1f7"),
}
MODEL = {
    "config.json": (SMOL, "1d556eab73b69c7f11f64c557a2f9c6f440bd4c6b89bb2584a6b498c92603843"),
    "model.safetensors": (SMOL, "80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1"),
}
CAPACITIES = (1024, 4096, 16384, 65536)


def verify(path: Path, expected: str):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    if h.hexdigest() != expected:
        raise ValueError(f"unexpected SHA-256 for {path}: {h.hexdigest()}")


def fetch(root: Path, files: dict, download: bool):
    root.mkdir(parents=True, exist_ok=True)
    for name, (url, digest) in files.items():
        path = root / name
        if path.exists():
            verify(path, digest)
            continue
        if not download:
            raise FileNotFoundError(f"missing {path}, run with --download")
        print("Fetching", name, file=sys.stderr)
        with NamedTemporaryFile(dir=root, delete=False) as f:
            temp = Path(f.name)
        try:
            with (
                urllib.request.urlopen(url + name + "?download=true", timeout=120) as src,
                temp.open("wb") as dst,
            ):
                shutil.copyfileobj(src, dst)
            verify(temp, digest)
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def worker(job):
    path, cap = job
    rows = replay(read_trace(path), path.name, cap)
    print(path.name, cap, rows[0]["requests"], "requests", file=sys.stderr, flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--download", action="store_true", help="fetch missing files")
    parser.add_argument("--mooncake-only", action="store_true")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--out", type=Path, default=Path("replay.csv"))
    args = parser.parse_args()
    files = {n: v for n, v in DATA.items() if not args.mooncake_only or n.endswith(".jsonl")}
    fetch(args.data, files, args.download)
    work = [(args.data / n, cap) for n in files for cap in CAPACITIES]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows = [row for group in pool.map(worker, work) for row in group]
    with args.out.open("w", encoding="utf8", newline="") as dst:
        writer = csv.DictWriter(dst, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
