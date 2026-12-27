"""Reproduce the finite-storage experiment (no model or accelerator required)."""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from benchmark import DATA, fetch
from kvadmit.plan import Layout, compare, prompts

TRACES = ("toolagent_trace.jsonl", "conversation_trace.jsonl")
SIZES = (0, 2500, 4000, *range(5000, 7001, 250), 8000, 10000, 20000, 200000)
# Hit percentages reported by vLLM PR 78174, ordered by CPU-only all/2,
# then non-evicting storage all/2. These are checks, never policy inputs.
ENDPOINTS = {TRACES[0]: (47.2, 51.2, 63.6, 54.7), TRACES[1]: (11.1, 17.5, 40.8, 24.8)}


def run(job):
    path, storage = job
    layout = Layout(625, 2500, storage, 512, 200000)
    rows = compare(prompts(path, 512, warmup=1200, limit=32768), layout)
    return [dict(trace=path.name, **r) for r in rows]


def verify(rows):
    for name in TRACES:
        subset = {(int(r["storage"]), r["policy"]): r for r in rows if r["trace"] == name}
        rates = tuple(
            round(float(subset[s, p]["hit_pct"]), 1) for s in (0, 200000) for p in ("always", "second")
        )
        if rates != ENDPOINTS[name]:
            raise ValueError(f"unexpected endpoint rates for {name}: {rates}")
        for slots in SIZES:
            a, b = (subset[slots, p] for p in ("always", "second"))
            print(
                f"{name:26} {slots:6} {float(a['hit_pct']):8.3f} {float(b['hit_pct']):8.3f} "
                f"{float(a['hit_pct']) - float(b['hit_pct']):+8.3f}"
            )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--out", type=Path, default=Path("tiers.csv"))
    args = ap.parse_args()
    fetch(args.data, {key: DATA[key] for key in TRACES}, args.download)
    jobs = [(args.data / name, s) for name in TRACES for s in SIZES]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows = [row for group in pool.map(run, jobs) for row in group]
    verify(rows)
    with args.out.open("w", encoding="utf8", newline="") as dst:
        w = csv.DictWriter(dst, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
