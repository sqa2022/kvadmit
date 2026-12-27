"""Time the serial admission + D2H write path on synthetic pages, outside a model."""

from __future__ import annotations

import argparse
import csv
import ctypes as ct
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path
from time import perf_counter

from kvadmit import PrefixCache
from kvadmit.trace import read_jsonl


@contextmanager
def cuda_buffer(size: int):
    """Use the CUDA driver without pulling in a second inference runtime."""
    if not 1 <= size <= 256 * 1024**2 or ct.sizeof(ct.c_void_p) != 8:
        raise ValueError("requires 64-bit Python and a scratch buffer <= 256 MiB")
    lib = ct.WinDLL("nvcuda.dll", winmode=0x800) if sys.platform == "win32" else ct.CDLL("libcuda.so.1")

    def call(name, *args):
        code = getattr(lib, name)(*args)
        if code:
            raise RuntimeError(f"{name}: CUDA driver error {code}")

    dev, driver = ct.c_int(), ct.c_int()
    ctx, dst, src = ct.c_void_p(), ct.c_void_p(), ct.c_uint64()
    device = ct.create_string_buffer(128)
    call("cuInit", 0)
    call("cuDriverGetVersion", ct.byref(driver))
    call("cuDeviceGet", ct.byref(dev), 0)
    call("cuDeviceGetName", device, len(device), dev)
    with ExitStack() as cleanup:
        call("cuDevicePrimaryCtxRetain", ct.byref(ctx), dev)
        cleanup.callback(call, "cuDevicePrimaryCtxRelease_v2", dev)
        call("cuCtxPushCurrent_v2", ctx)
        cleanup.callback(call, "cuCtxPopCurrent_v2", ct.byref(ctx))
        call("cuMemAlloc_v2", ct.byref(src), ct.c_size_t(size))
        cleanup.callback(call, "cuMemFree_v2", src)
        call("cuMemAllocHost_v2", ct.byref(dst), ct.c_size_t(size))
        cleanup.callback(call, "cuMemFreeHost", dst)
        call("cuMemsetD8_v2", src, 0x5A, ct.c_size_t(size))
        call("cuCtxSynchronize")

        def transfer(n):
            if not 0 < n <= size:
                raise ValueError("invalid copy size")
            call("cuMemcpyDtoH_v2", dst, src, ct.c_size_t(n))

        transfer(size)
        if ct.string_at(dst.value, 1) != b"Z" or ct.string_at(dst.value + size - 1, 1) != b"Z":
            raise ValueError("device-to-host sanity check failed")
        yield transfer, device.value.decode(), driver.value


def no_page(i):
    return None


def measure(requests, cap, policy, kib, copy):
    cache = PrefixCache(cap, policy)
    blocks = calls = hits = 0
    start = perf_counter()
    for keys, _ in requests:
        d = cache.commit(keys, no_page)
        hits += d.hits
        blocks += d.stored
        if kib and d.stored:
            # Coalesce a request's new suffix. Scratch pages are overwritten.
            copy(d.stored * kib * 1024)
            calls += 1
    elapsed = perf_counter() - start
    return dict(
        capacity=cap,
        policy=policy,
        kib=kib,
        hit_blocks=hits,
        writes=blocks,
        copies=calls,
        bytes_copied=blocks * kib * 1024,
        seconds=round(elapsed, 6),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("trace", type=Path, help="Mooncake JSONL")
    ap.add_argument("--capacity", nargs="+", type=int, default=[4096, 16384])
    ap.add_argument("--kib", type=int, default=64)
    ap.add_argument("--runs", type=int, default=4)
    ap.add_argument("--out", type=Path, default=Path("copies.csv"))
    args = ap.parse_args()
    if args.runs < 1 or args.kib <= 0:
        ap.error("runs and kib must be positive")
    requests = list(read_jsonl(args.trace))
    largest = max(len(r.keys) for r in requests)
    rows = []
    with cuda_buffer(largest * args.kib * 1024) as (transfer, gpu, driver):
        print(gpu, "CUDA driver API", driver, flush=True)
        for cap in args.capacity:
            for kib in (0, args.kib):
                for policy in ("always", "adaptive"):
                    measure(requests[:1000], cap, policy, kib, transfer)
                for i in range(args.runs):
                    order = ("always", "adaptive") if i % 2 == 0 else ("adaptive", "always")
                    for policy in order:
                        row = measure(requests, cap, policy, kib, transfer)
                        rows.append(dict(gpu=gpu, driver=driver, trace=args.trace.name, run=i + 1, **row))
                        print(cap, kib, i + 1, policy, row["seconds"], flush=True)
    with args.out.open("w", encoding="utf8", newline="") as dst:
        writer = csv.DictWriter(dst, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
