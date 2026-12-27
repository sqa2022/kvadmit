# Single-tier admission, copies and model checks

For the GPU + CPU + bounded storage study in v0.2, see [the multi-tier experiment](TIERS.md). The measurements below describe the original v0.1 single-tier implementation. After optimizing shadow-LRU updates, all 64 replay rows were reproduced byte for byte with v0.2. The hardware timing files retain their original measurements.

The deployment question here is whether to copy a *new* suffix into a slower tier after computing the prompt. Three experiments separate the number of blocks worth writing, the cost of those copies, and whether cached inference returns the same next token.

## Reproduce

Run from the project root. Python 3.10.11 on Windows was used for the checked-in results. The core and Mooncake readers use only the standard library. The FreeInference reader needs the `zstd` executable or the Python `zstandard` package.

```sh
python -m unittest discover -s tests
python audit.py
python -m pip install "zstandard==0.25.0"
python benchmark.py --download --jobs 4 --out replay.csv
python audit.py --data data
```

The default is one worker. With four workers the four capacities run in parallel. Each reads the same compressed stream and keeps its own caches. No expanded LCP file is written. [benchmark.py](benchmark.py) pins the file digests and checks downloads before use. A pre-existing file with an unexpected digest stops the run. The [independent check](audit.py) reads the published results in `results/`, verifies that each key always has the same parent, and implements the full-write LRU separately. The optional chart command is `python plot.py` with Pillow and Arial or DejaVu Sans installed.

## Request replay

| Source | Requests | Input tokens | Distinct complete 512-token blocks |
| --- | ---: | ---: | ---: |
| Mooncake ToolAgent | 23,608 | 202,940,084 | 159,983 |
| Mooncake Conversation | 12,031 | 144,793,823 | 170,899 |
| Mooncake Synthetic | 3,993 | 61,194,628 | 40,148 |
| FreeInference | 327,548 | 10,497,303,061 | 1,209,554 |

* [Mooncake FAST'25](https://github.com/kvcache-ai/Mooncake/tree/d40ad176ab385d2885c186d243719ee4e1d7ed96/FAST25-release) provides 512-token block IDs. The reader preserves arrival order, including the input order of ties. ToolAgent and Conversation informed development. Their timestamps and lengths overlap, so they should not be treated as independent replications.
* [FreeInference](https://huggingface.co/datasets/harvardMadsys/2026_prefixcache) was evaluated after the controller was implemented. All 327,548 records are processed in completion order. We take the last chained ID in each group of 32 complete 16-token blocks. The [LCP reader](kvadmit/trace.py) skips both future-access fields in the [binary format](https://github.com/cacheMon/PrefixSim/blob/main/doc/lcp_format.md). Reblocking changes the granularity, so these numbers should not be compared directly with native 16-token results.

Each replay starts empty and processes one request to completion before the next lookup. A request can reuse only a contiguous prefix. Within a request the root is touched last, so a child is evicted before its parent. For a prompt longer than the capacity, only the first capacity-sized prefix can be admitted. An incomplete trailing block always counts toward prefill.

We count one write per newly stored full block and estimate prefill as input tokens minus 512 times the number of physical hits. Hit rate divides reused tokens by all input tokens. This is an input-only model of a single tier. It omits concurrency, active GPU residency, generated tokens, the last logit, host-to-device load cost, queueing and transfer overlap. A prefill token near the end of a long prompt can cost more than one near the beginning. The table counts tokens without assigning a latency to them.

### Four policies

All policies get the same number of payload slots and the same LRU eviction order. Selective policies additionally keep up to one slot ID per payload slot in a metadata-only LRU. No policy uses future requests. These are local implementations, not results from running vLLM or SGLang.

| Policy | Admission decision |
| --- | --- |
| `always` | Store every missing block that fits. |
| `second` | Store through the end of the prefix found in the metadata LRU. A previously bypassed block still needs to be computed on this visit. |
| `fixed` | Also admit the new suffix when its estimated first-reuse probability is at least 0.10. |
| `adaptive` | Use the same estimator, adjusting the threshold after each lookup to account for excess misses. |

Let `C` be capacity, `N` the full prompt length in blocks, `n = min(C, N)`, `a` the actual hits, and `h` the hits a full-write LRU would get. The metadata LRU simulates the latter exactly using IDs alone. No KV can be read from it.

A bucket is identified by the fraction `h/n` (zero, below one half, below nine tenths, or the remainder) and the bit length of `n-h`. Each new shadow block pending in that bucket supplies one label on its first reuse or eviction. The reuse estimate is `(positive + 2) / (resolved + 10)`. At 2,048 resolved observations the counters are halved before adding the next label. This gives a new workload room to change the estimate. Pending observations at the end of a run stay unresolved.

The price starts at 0.10. At each nonempty lookup, before learning new labels, the adaptive policy updates it as follows.

```text
price = clamp(price + (tolerance * (N - h) - (h - a)) / C, 0, 0.95)
end   = n if estimated_reuse >= price else max(a, h)
write blocks [a, end)
```

The default tolerance is 0.01. The feedback compares extra missed full blocks to the reference miss count. The table also counts partial tails. A short trace or a sudden change in reuse may exceed the target. The policy takes expected O(n) time per request with constant-time ID operations, O(C) shadow entries and O(log C) counters. A full hit in the real cache still updates the shadow.

### Results

Each delta uses the full-write LRU at the same capacity. Negative prefill changes mean less work. [Raw counts including the fixed and second-use baselines](results/replay.csv).

| Workload | Slots | Fewer writes | Prefill change | Adaptive hit rate |
| --- | ---: | ---: | ---: | ---: |
| ToolAgent | 1,024 | 99.13% | -1.14% | 35.99% |
| ToolAgent | 4,096 | 93.30% | -2.21% | 40.64% |
| ToolAgent | 16,384 | 23.40% | +0.18% | 52.27% |
| ToolAgent | 65,536 | 3.58% | +0.46% | 56.77% |
| Conversation | 1,024 | 99.25% | -1.09% | 5.65% |
| Conversation | 4,096 | 94.40% | -2.33% | 11.47% |
| Conversation | 16,384 | 32.06% | +0.47% | 27.29% |
| Conversation | 65,536 | 4.55% | +0.96% | 36.09% |
| Synthetic | 1,024 | 86.83% | +0.78% | 8.08% |
| Synthetic | 4,096 | 72.37% | +0.39% | 25.64% |
| Synthetic | 16,384 | 3.60% | +0.03% | 55.07% |
| Synthetic | 65,536 | 0.00% | 0.00% | 65.04% |
| FreeInference | 1,024 | 31.83% | -3.36% | 84.04% |
| FreeInference | 4,096 | 25.38% | +0.75% | 92.66% |
| FreeInference | 16,384 | 18.20% | +0.90% | 93.12% |
| FreeInference | 65,536 | 10.41% | +0.91% | 93.27% |

On FreeInference with 4,096 slots, always storing needed 1,349,730 writes. Second-use reduced this to 627,866, but raised prefill from 765 million to 1.058 billion tokens. The fixed estimator needed 1,102,086 writes and 760 million prefill tokens. The adaptive version spent another 10.4 million prefill tokens to avoid 94,935 more writes than fixed. If compute is expensive relative to transfer, fixed can be the better choice.

## Copy cost

On an NVIDIA GeForce RTX 5060 Laptop GPU, the [driver benchmark](copy_bench.py) replayed all 23,608 ToolAgent requests. Each admitted suffix triggers one synchronous `cuMemcpyDtoH` from a prefilled device buffer into pinned host scratch memory. The payload is synthetic. An initial copy checks both ends of the buffer. Scratch memory is reused, so residency is tracked by ID. The timed region includes Python admission, LRU maintenance and transfers. It excludes allocation, file parsing, model execution, reads back to the GPU and serving overhead.

```sh
python copy_bench.py data/toolagent_trace.jsonl --out copies.csv
python copy_bench.py data/toolagent_trace.jsonl --kib 256 --out copies256.csv
```

Median seconds per replay over four runs, alternating policy order after a 1,000-request warm-up per policy. The zero-byte controls exercise only the policy path. [64 KiB timings](results/copies.csv) · [256 KiB timings](results/copies256.csv).

| Slots | Synthetic block | Always | Adaptive | Adaptive faster |
| ---: | ---: | ---: | ---: | ---: |
| 4,096 | 64 KiB | 1.293 s | 0.358 s | 4/4 |
| 4,096 | 256 KiB | 3.003 s | 0.427 s | 4/4 |
| 16,384 | 64 KiB | 1.778 s | 1.834 s | 1/4 |
| 16,384 | 256 KiB | 2.619 s | 2.411 s | 3/4 |

At 16,384 slots, writing 23.4% fewer blocks did not consistently save time. The shadow LRU adds CPU work. In the 64 KiB experiment at this capacity, the median zero-byte control rose from 138.7 to 365.5 ms. The four repetitions describe this machine and workload. A production engine with batched transfers and overlap needs its own timing.

## Model check

```sh
python -m pip install -r requirements-check.txt
python check_model.py --download --out model.json
```

[SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2) ran on CPU in float32 with eager attention. The test uses 78 deterministic token sequences to cover a cold scan, a repeated skipped prompt, forks, exact block boundaries and eviction. It checks final-position logits against a fresh forward with caching disabled. The adapter leaves one prompt token available for scoring even at a block boundary.

Both policies matched the uncached top token on 78/78 prompts. The largest absolute logit difference was 0.00002861. The adaptive adapter copied 185 tensor pages, skipped 64, and reused 103. This test checks KV correctness on a small model. See [the recorded model run](results/model.json) and [the adapter](kvadmit/hf.py).

## Related work

[When Fancy Eviction Fails](https://arxiv.org/abs/2609.28870) studies why recency is a strong baseline for LLM prefix reuse. [KV Revisit](https://arxiv.org/abs/2612.36911) uses session pauses for write admission. [SARIA](https://arxiv.org/abs/2610.31169) considers persistence and reload across DRAM and SSD. KVAdmit asks how far a store can get with chained block IDs and a resident prefix length alone. The comparisons above test the four implemented policies and make no ranking claim against these systems.
