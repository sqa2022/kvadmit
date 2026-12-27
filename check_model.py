"""Check real prefills against a fresh forward for every prompt."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM

from benchmark import MODEL, fetch
from kvadmit.hf import LlamaPrefixCache


def prompts():
    """One shared prefix, scans, repeated branches and a block boundary."""
    rng = random.Random(117)
    common = [1, 83, 64, 85, 13, 9, 26, 702]
    # Scan unrelated prompts first so that rejection and re-admission
    # are both executed, even for a tiny model and a short correctness test.
    for _ in range(12):
        cold = [rng.randrange(16, 24000) for _ in range(64)]
        yield cold + [17]
    yield cold + [29]
    yield cold + [31]
    for i in range(48):
        branch = [rng.randrange(16, 24000) for _ in range(24)]
        prompt = (common if i % 4 else []) + branch
        yield prompt + [123]
        if i % 3 == 0:
            yield prompt + [517, 16, 42, 13, 97, 781, 3, 2]


def check(model, device):
    runners = [LlamaPrefixCache(model, capacity=24, block_size=8, policy=p) for p in ("always", "adaptive")]
    stats = {
        r.pages.admission.policy: {
            "hits": 0,
            "writes": 0,
            "skipped": 0,
            "top1_matches": 0,
            "max_abs_error": 0.0,
        }
        for r in runners
    }
    n = 0
    with torch.inference_mode():
        for ids in prompts():
            x = torch.tensor([ids], device=device)
            expected = model(input_ids=x, use_cache=False, logits_to_keep=1).logits[:, -1, :]
            for r in runners:
                scores, d = r.prefill(ids)
                s = stats[r.pages.admission.policy]
                s["hits"] += d.hits
                s["writes"] += d.stored
                s["skipped"] += d.skipped
                s["bytes_written"] = r.bytes_written
                s["max_abs_error"] = max(s["max_abs_error"], (scores - expected).abs().max().item())
                s["top1_matches"] += int(scores.argmax().item() == expected.argmax().item())
                torch.testing.assert_close(scores, expected, rtol=1e-4, atol=5e-4)
            n += 1
    for s in stats.values():
        if s["hits"] == 0 or s["top1_matches"] != n:
            raise AssertionError(s)
    if not stats["adaptive"]["skipped"]:
        raise AssertionError("test did not exercise bypass")
    return {
        "requests": n,
        "model": "SmolLM2-135M",
        "device": device,
        "dtype": "float32",
        "block_tokens": 8,
        "capacity": 24,
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "policies": stats,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("data/smollm"))
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    fetch(args.model, MODEL, args.download)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    model = (
        AutoModelForCausalLM.from_pretrained(
            args.model,
            dtype=torch.float32,
            attn_implementation="eager",
            local_files_only=True,
            use_safetensors=True,
        )
        .eval()
        .to(args.device)
    )
    report = json.dumps(check(model, args.device), indent=2)
    print(report)
    if args.out:
        args.out.write_text(report + "\n", encoding="utf-8")
