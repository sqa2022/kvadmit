# KVAdmit

[中文](README.zh-CN.md) · [Finite-storage experiment](TIERS.md) · [Model and CUDA checks](EXPERIMENTS.md) · [License](LICENSE)

**Which KV blocks should leave the GPU?** Replay your own requests against GPU-only, CPU offload and a finite backing store. See how many tokens you would recompute for each write you skip. Python 3.10+, no GPU or dependencies needed for JSONL replay.

On [Mooncake ToolAgent](https://github.com/kvcache-ai/Mooncake/tree/d40ad176ab385d2885c186d243719ee4e1d7ed96/FAST25-release) the answer flipped when we changed only the backing store. With 5,000 slots, waiting for a second appearance gave more hits. With 10,000 slots, storing every new block won.

| Storage slots | Store all · hit rate | Store on second use · hit rate |
| ---: | ---: | ---: |
| 0 | 47.22% | **51.22%** |
| 5,000 | 53.16% | **53.69%** |
| 10,000 | **59.00%** | 54.63% |

Fixed GPU and CPU capacities of 625 and 2,500 blocks, 512 tokens each. [Reproduce the crossover](TIERS.md) · [Download all 160 rows](results/tiers.csv)

## Try it locally

```sh
git clone https://github.com/sqa2022/kvadmit.git
cd kvadmit
python -m kvadmit
python sweep.py --download --jobs 4
python -m kvadmit plan data/toolagent_trace.jsonl --storage 0 5000 10000 --tracker 200000 --warmup 1200 --max-prompt 32768
```

The first command after `cd` runs a synthetic demo. The sweep downloads about 7 MB of public traces. The planner reports writes to CPU and storage, reads from storage, hit rate and prefill tokens. It picks the fewest combined writes within your prefill budget. This is a shortlist for a serving test. The replay does not predict wall time.

For your own traffic, save one array of token IDs per line after chat templating. The planner runs locally and only prints aggregate counts. Keep the source file private.

```json
{"token_ids":[41,42,43,44,45]}
{"token_ids":[41,42,43,44,46]}
```

```sh
python -m kvadmit plan local.jsonl --block 2 --gpu 1 --cpu 2
```

That example uses two-token blocks to make it easy to check by hand. Use your deployment's actual block size, one file per cache and isolation domain. [Formats and assumptions](TIERS.md#your-own-data)

## Try a per-request cap

The optional helper builds the experimental [vLLM offload parameter](https://github.com/vllm-project/vllm/blob/main/docs/features/kv_offloading_usage.md#per-request-selective-offload) for a compatible completions endpoint. It estimates residency locally from the serial requests you send through it. It cannot see server-side eviction, other clients or replica changes.

```python
from kvadmit import OffloadHints

hints = OffloadHints(capacity=2500, block_tokens=512)  # one instance per replica
# client, model_name and ids come from your application.
with hints.request(ids) as body:
    result = client.completions.create(model=model_name, prompt=ids, extra_body=body)
```

Match the server's tokenizer, chunk size and CPU capacity. Keep one request in flight. Call `hints.reset()` after a restart or routing change. Check that your server accepts and honors this field on a test deployment before using it. Tests cover the request payload and error recovery. There is no live vLLM speedup claim.

## The cost of skipping the first write

On a separate single-tier replay of 327,548 [FreeInference requests](https://huggingface.co/datasets/harvardMadsys/2026_prefixcache) at 4,096 slots, second-use admission cut writes by 53.48% but required 38.36% more prefill tokens. Adaptive admission cut writes by **25.38%** with **0.75% more prefill tokens**. Both comparisons use a full-write LRU.

![Writes avoided and prefill change on FreeInference](results/freeinference.png)

[All single-tier results](results/replay.csv) · [When fewer writes took longer on a GPU](EXPERIMENTS.md#copy-cost)

## Plug in a store

```sh
python -m pip install .
```

```python
from kvadmit import PrefixCache

cache = PrefixCache(capacity=4096)
keys = [91, 92, 107]
pages = [b"page-0", b"page-1", b"page-2"]
print(cache.lookup(keys))                    # ()
decision = cache.commit(keys, pages.__getitem__)
print(decision)                             # Decision(hits=0, stored=3, skipped=0)
print(cache.lookup([91, 92, 204]))           # (b'page-0', b'page-1')
```

In an inference loop, replace `pages.__getitem__` with a function that copies just one page. It runs only for admitted pages. Call `commit` once per request, including full hits. [The Llama adapter](kvadmit/hf.py) shows this with real tensors.

Already have a cache? Keep one controller per store and feed it the length of the prefix that was actually present at lookup.

```python
from kvadmit import Admission

gate = Admission(capacity=4096)
resident = 2
end = gate.cutoff([91, 92, 107], resident)
# Transfer the contiguous slice [resident:end] after prefill.
```

Use stable, chained IDs. A different earlier token must give every later block a different ID. Keep independent state for each tenant, model revision, adapter and KV layout. The reference implementation processes one request at a time. It assumes a contiguous prefix and no sliding window.

## How it learns from skipped writes

A second LRU tracks only IDs. It accepts every block, including the ones the real cache skipped. This lets the policy observe whether a skipped block would have been reused before eviction.

The first reuse counts as a success. Eviction before reuse counts as a miss. Pending blocks have no label. The policy groups these observations by matched fraction and suffix length. It lowers the admission threshold when the real cache falls behind the full-write LRU. It raises the threshold when there is room to skip more writes. The default 1% target is a feedback setting, with no hard guarantee.

A shadow hit never supplies data. The model still has to compute a missed block.

[Policy](kvadmit/policy.py) · [Reference store](kvadmit/cache.py) · [How to reproduce](EXPERIMENTS.md) · [Tests](tests)

## License

[MIT + NO CLAUDE, MITNC-1.0](LICENSE) · [License template](https://github.com/the-shop/mitnc/blob/v1.1/versions/MITNC-1.0/LICENSE). Source available with an explicit Anthropic exclusion. External data and model weights remain under their original terms.
