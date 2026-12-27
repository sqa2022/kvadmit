# When does a second lookup become too late?

On Mooncake ToolAgent, storing a block only on its second appearance wins by **4.00 percentage points** of prompt hit rate with CPU offload alone. With enough backing storage the same rule loses by **8.85 points**. What happens between those extremes?

This experiment varies the size of one finite LRU behind CPU. It follows the question in [vLLM #76227](https://github.com/vllm-project/vllm/issues/76227) and the endpoints in [vLLM #78174](https://github.com/vllm-project/vllm/pull/78174). The simulator here is independent Python code. It does not run the vLLM manager.

## Reproduce

In a checkout of this repository, run the following commands with Python 3.10 or newer. The two public JSONL files total about 7 MB. [The downloader](benchmark.py) verifies their SHA-256 digests.

```sh
python sweep.py --download --jobs 4
python -m kvadmit plan data/toolagent_trace.jsonl --gpu 625 --cpu 2500 --storage 0 5000 5500 10000 --tracker 200000 --warmup 1200 --max-prompt 32768
```

The first command writes `tiers.csv`. [Recorded output](results/tiers.csv) contains 160 rows covering two traces, 16 capacities and five policies.

| Storage blocks | ToolAgent always | ToolAgent second | Conversation always | Conversation second |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 47.221% | 51.224% | 11.137% | 17.543% |
| 2,500 | 47.498% | 51.784% | 11.534% | 18.298% |
| 5,000 | 53.159% | 53.692% | 20.645% | 22.016% |
| 5,250 | 53.527% | 53.841% | 21.508% | 22.207% |
| 5,500 | 53.970% | 53.930% | 21.988% | 22.468% |
| 5,750 | 54.360% | 54.091% | 22.700% | 22.683% |
| 6,000 | 54.666% | 54.206% | 23.232% | 22.834% |
| 10,000 | 59.000% | 54.632% | 30.350% | 24.293% |
| 20,000 | 62.684% | 54.716% | 37.642% | 24.724% |
| 200,000 | 63.589% | 54.735% | 40.816% | 24.760% |

The first sampled sign change is between 5,250 and 5,500 slots on ToolAgent and between 5,500 and 5,750 on Conversation. The margin at 5,750 on Conversation is just 0.016 percentage points. These are intervals on this grid. They do not establish a universal cutoff. Both endpoint pairs on each workload agree with the upstream table to one decimal place.

## What changes the decision?

A full write can evict a prefix that will be needed sooner. When space is tight, skipping first appearances leaves more room for those prefixes. A larger backing store can keep the first copy long enough to serve a second request. The second-use rule misses that read by construction.

**Writes still matter.** With 10,000 backing slots on ToolAgent, always storing needs 81,557 GPU-to-host block writes. Second-use needs 19,460, but prefill rises from 45.33M to 50.16M tokens. Adaptive admission uses 60,921 writes and 45.51M prefill tokens. The CPU-to-storage counts for these three rows are 81,544, 19,422 and 60,887 respectively.

## Accounting

- Each slot holds 512 tokens. GPU capacity is 625 slots, CPU capacity 2,500. Storage capacities are additional slots. Zero means disabled. The second-use tracker has 200,000 IDs, more than the distinct full blocks in either filtered trace.
- Only inputs of at most 32,768 tokens are replayed. Records before 1,200 seconds warm every tier and controller. The measured segments have 15,864 ToolAgent requests and 7,849 Conversation requests. The public [Mooncake FAST'25 traces](https://github.com/kvcache-ai/Mooncake/tree/d40ad176ab385d2885c186d243719ee4e1d7ed96/FAST25-release) have relative timestamps in milliseconds.
- A GPU lookup comes first. CPU and then storage may extend its matched prefix until the first gap. At least one token must be computed for logits. At an exact block boundary, the last complete block can be stored but cannot be credited as a full hit on that request.
- When the external tier supplies any blocks, only the remaining suffix is offered for storage. Otherwise the whole prompt is offered. Deeper pages are older on ties. GPU residency follows the complete prompt regardless of admission. Storage reads promote pages to CPU. The model updates the CPU LRU with loads, admitted blocks and existing CPU pages in the offer.
- New CPU writes also go to storage if enabled. Storage LRU recency updates on storage reads and offers from new CPU writes. A storage-resident duplicate is refreshed without charging a second write. Promotions count as loads. CPU and backing tiers can contain overlapping pages.
- `second` tracks offered IDs in a bounded LRU. `fixed` and `adaptive` use the [online estimator](EXPERIMENTS.md#four-policies) with a metadata budget of the larger of CPU and storage capacities. Feedback compares that single shadow prefix with the observed multi-tier hit length clipped to its capacity. In the tiered simulator this is a proxy for full writes, not an exact counterfactual. The tiered comparison measures `always` directly in a separate state.
- `--budget 1` selects the fewest CPU plus storage block writes among configurations whose observed prefill is at most 1% above `always` **at that capacity**. GPU-only can win. Check storage reads separately, especially if storage is slow. Each configuration is a serial, input-only replay with instantaneous transfers, no batching, no pinned pages and no queueing. Use it to shortlist configurations for a serving test.

## Your own data

Choose either chained `hash_ids` or `token_ids` for the whole file. One line represents one request. A hash ID identifies the whole causal prefix through the end of that block. For token input, supply exact IDs after tokenization and chat templating, without padding. KVAdmit derives in-memory prefix IDs with a fresh random key each run. No network requests are made by the planner. The original files can still contain sensitive data.

```json
{"timestamp":0,"token_ids":[41,42,43,44,45]}
{"timestamp":1000,"token_ids":[41,42,43,44,46]}
```

Save those lines as `local.jsonl` and try `python -m kvadmit plan local.jsonl --block 2 --gpu 1 --cpu 2`. For this example, GPU-only reuses two tokens on the second prompt. Always storing reuses four. A two-token block size is only for this example.

Use one file per deployment, model revision, adapter, KV layout and tenant isolation domain. Do not mix workers unless they share the cache being studied. Set `--block` to your actual chunk size. For the hash format supply `input_length` and the matching block list. Leave `--warmup` at zero if timestamps are unavailable. Use `--csv` for aggregate counts.
