from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from .policy import POLICIES
from .replay import replay
from .trace import demo, read_trace


def main():
    if sys.argv[1:2] == ["plan"]:
        from .plan import main as plan

        return plan(sys.argv[2:])
    ap = argparse.ArgumentParser(
        description="Measure KV writes and prefill under different admission rules.",
        epilog="Use kvadmit plan --help to compare GPU, CPU and finite storage tiers.",
    )
    ap.add_argument(
        "trace", nargs="?", type=Path, help="Mooncake JSONL, LCP v1 or .lcp.zst. Default: synthetic demo"
    )
    ap.add_argument("--capacity", type=int, default=4096, help="number of 512-token slots")
    ap.add_argument("--policies", nargs="+", choices=POLICIES, default=POLICIES, help="always is included")
    ap.add_argument("--tolerance", type=float, default=0.01, help="soft excess-miss target for adaptive")
    ap.add_argument("--csv", action="store_true")
    args = ap.parse_args()
    name = args.trace.name if args.trace else "synthetic demo"
    stream = read_trace(args.trace) if args.trace else demo()
    try:
        rows = replay(stream, name, args.capacity, args.policies, args.tolerance)
    except (ValueError, KeyError, OSError) as e:
        ap.error(str(e))
    if args.csv:
        writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        return
    print(f"{name} | {rows[0]['requests']:,} requests | {args.capacity:,} slots x 512 tokens")
    print(
        f"{'policy':<10} {'writes':>13} {'saved':>10} {'prefill tokens':>17} {'change':>10} {'hit rate':>10}"
    )

    def pct(x):
        return f"{x:.2f}%" if x is not None else "n/a"

    for r in rows:
        print(
            f"{r['policy']:<10} {r['writes']:13,} {pct(r['writes_saved_pct']):>10} "
            f"{r['prefill']:17,} {pct(r['prefill_delta_pct']):>10} {pct(r['hit_pct']):>10}"
        )


if __name__ == "__main__":
    main()
