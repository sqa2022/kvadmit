# KVAdmit

[English](README.md) · [分层缓存实验](TIERS.md) · [模型和 CUDA 实测](EXPERIMENTS.md) · [许可证](LICENSE)

**哪些 KV 值得搬出显存？** 用自己的请求记录试一遍，看看少写多少缓存，要多算多少输入。回放只需要 Python 3.10 或以上版本。

在 Mooncake ToolAgent 这份流量上，只改后端存储容量，答案就反了。GPU 能放 625 块，内存能放 2,500 块，每块 512 个 token。

| 后端容量 | 新块全存的命中率 | 第二次才存的命中率 |
| ---: | ---: | ---: |
| 0 块 | 47.22% | **51.22%** |
| 5,000 块 | 53.16% | **53.69%** |
| 10,000 块 | **59.00%** | 54.63% |

## 先跑一遍

```sh
git clone https://github.com/sqa2022/kvadmit.git
cd kvadmit
python -m kvadmit
python sweep.py --download --jobs 4
python -m kvadmit plan data/toolagent_trace.jsonl --storage 0 5000 10000 --tracker 200000 --warmup 1200 --max-prompt 32768
```

第一条 Python 命令跑内置示例。第二条下载约 7 MB 的公开数据，复现 [160 行结果](results/tiers.csv)。最后一条比较五种方案，包括只用显存。默认选出相对全写策略多算不超过 1% 输入时、内存和后端合计写入块数最少的方案。存储读得慢时，还要看最后一列的读取量。

## 换自己的请求

把套用聊天模板后的 token ID 按请求顺序存成 `local.jsonl`。每个模型版本、缓存实例和租户隔离域单独一份。原文件可能包含敏感信息，留在本地。回放过程只输出汇总数字。

```json
{"token_ids":[41,42,43,44,45]}
{"token_ids":[41,42,43,44,46]}
```

```sh
python -m kvadmit plan local.jsonl --block 2 --gpu 1 --cpu 2
```

这里特地用两枚 token 一块，方便手算。第二个请求只靠 GPU 能复用两个 token，打开内存缓存并且全存就能复用四个。换成实际数据时，按部署配置填写每块 token 数和各层块数。

如果已经在用支持 `max_offload_tokens` 的 vLLM，可以在测试环境试一下[逐请求设置写入上限](README.md#try-a-per-request-cap)。它用串行请求估算缓存状态，看不到服务器上的其他流量。已测请求参数和失败恢复，尚未在运行中的 vLLM 上验证收益。

## 为什么不一律等到第二次再写

在另一份单层缓存实验里，FreeInference 的 327,548 条请求、4,096 个槽位下，第二次才存少写了 53.48%，但多算了 38.36% 的输入。自适应策略少写了 **25.38%**，多算了 **0.75%**。两者都和全写 LRU 比较。

![FreeInference 上的写入和重算](results/freeinference.png)

## 接到现有缓存

```python
from kvadmit import Admission

gate = Admission(capacity=4096)
keys = [91, 92, 107]
resident = 2  # 查真实缓存，前两块已经在里面
end = gate.cutoff(keys, resident)
# 只搬 keys[resident:end] 对应的 KV
```

每个请求完成时调用一次，同一个缓存一直用同一个 gate。策略另记一份只存 ID 的 LRU。一个块第一次被复用，记一次成功。直到淘汰都没再用，记一次失败。还在等结果的块先不算。策略按已命中的比例和新增长度分组估计复用率，再根据实际多算了多少输入来调门槛。默认目标是把额外的重算控制在 1% 左右，遇到流量突变也可能超过。

[参考缓存](kvadmit/cache.py) 和 [Llama 适配器](kvadmit/hf.py) 都按单请求串行工作。不同用户隔离域、模型版本、适配器和 KV 布局要各自维护缓存。适配器只支持标准全注意力、固定 RoPE 和无填充的单条输入。

本地可以用 `python -m unittest discover -s tests` 跑测试，用 `python audit.py` 核对随仓库提供的结果。完整数据、模型和传输测试的复现步骤见 [实验记录](EXPERIMENTS.md)。

本项目使用 [MITNC-1.0](LICENSE)，明确排除 Anthropic 等许可证列出的主体。外部数据和模型权重沿用各自的许可条款。
