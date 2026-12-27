"""Check trace lineage, LRU hit totals and the published transfer ledgers."""

from __future__ import annotations

import argparse
import csv
from collections import OrderedDict
from pathlib import Path
from statistics import median

from benchmark import CAPACITIES, DATA, fetch
from kvadmit.trace import read_trace


def require(condition, error):
    if not condition:
        raise ValueError(error)


def audit_traffic(root: Path, index: dict):
    fetch(root, DATA, False)
    for name in DATA:
        parents = {}
        # Independent conventional LRU. Use a separate stack for each capacity.
        lrus = {cap: OrderedDict() for cap in CAPACITIES}
        hits = {cap: 0 for cap in CAPACITIES}
        count = blocks = tokens = 0
        for keys, length in read_trace(root / name):
            count += 1
            blocks += len(keys)
            tokens += length
            parent = None
            for k in keys:
                if parents.setdefault(k, parent) != parent:
                    raise ValueError(f"{name} request {count}: inconsistent lineage for {k}")
                parent = k
            for cap, lru in lrus.items():
                hits[cap] += sum(k in lru for k in keys)
                for k in reversed(keys):
                    lru.pop(k, None)
                    lru[k] = 1
                while len(lru) > cap:
                    lru.popitem(last=False)
        for cap in CAPACITIES:
            r = index[name, cap, "always"]
            expected = [count, blocks, tokens, hits[cap], blocks - hits[cap]]
            actual = [
                int(r[k]) for k in ("requests", "full_blocks", "input_tokens", "hit_blocks", "writes")
            ]
            require(actual == expected, (name, cap, expected, actual))
        print(name, count, "requests,", len(parents), "distinct blocks, LRU matches", flush=True)


def audit_tables(folder: Path):
    with (folder / "replay.csv").open(encoding="utf8") as f:
        ledger = list(csv.DictReader(f))
    index = {(r["workload"], int(r["capacity"]), r["policy"]): r for r in ledger}
    require(len(index) == len(ledger) == 64, "expected 64 unique replay cases")
    for (name, cap, policy), r in index.items():
        baseline = index[name, cap, "always"]
        require(int(r["prefill"]) == int(r["input_tokens"]) - int(r["hit_blocks"]) * 512, r)
        require(int(r["writes"]) + int(r["hit_blocks"]) <= int(r["full_blocks"]), r)
        for metric, key, sign in (("writes_saved_pct", "writes", -1), ("prefill_delta_pct", "prefill", 1)):
            expected = sign * 100 * (int(r[key]) / int(baseline[key]) - 1)
            require(abs(expected - float(r[metric])) <= 0.000051, (policy, metric, r))
    for file in ("copies.csv", "copies256.csv"):
        with (folder / file).open(encoding="utf8") as f:
            rows = list(csv.DictReader(f))
        for r in rows:
            ref = index[r["trace"], int(r["capacity"]), r["policy"]]
            require(all(r[k] == ref[k] for k in ("writes", "hit_blocks")), r)
            require(int(r["writes"]) * int(r["kib"]) * 1024 == int(r["bytes_copied"]), r)
        for cap, kib in sorted({(int(r["capacity"]), int(r["kib"])) for r in rows}):
            times = []
            for policy in ("always", "adaptive"):
                t = [
                    float(r["seconds"])
                    for r in rows
                    if r["policy"] == policy and int(r["capacity"]) == cap and int(r["kib"]) == kib
                ]
                require(len(t) == 4, "expected four repetitions")
                times.append(median(t))
            print(f"{file} {cap} slots {kib} KiB: {times[0]:.4f} -> {times[1]:.4f} seconds")
    return index


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--data", type=Path, help="also check chained IDs and independently replay LRU")
    args = parser.parse_args()
    ledger = audit_tables(args.results)
    if args.data:
        audit_traffic(args.data, ledger)
