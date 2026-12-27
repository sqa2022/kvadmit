from __future__ import annotations

import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from kvadmit.hints import OffloadHints
from kvadmit.plan import Layout, Prompt, choose, compare, main, prompts, token_keys


class PlanTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.f = Path(root.name) / "log.jsonl"

    def write(self, *rows):
        self.f.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf8")

    def test_tiered_reads_and_promotions(self):
        # A -> B -> A: GPU/CPU evict A, storage retains A. A is
        # promoted on return, without another device write.
        a = Prompt((1,), 5)
        b = Prompt((2,), 5)
        rows = compare([a, b, a], Layout(1, 1, 2, 4))
        self.assertEqual(rows[1]["storage_loads"], 1)
        self.assertEqual(rows[1]["prefill"], 11)
        self.assertEqual(rows[1]["cpu_writes"], 2)
        self.assertEqual(rows[1]["storage_writes"], 2)
        self.assertEqual(rows[0]["prefill"], 15)
        small = compare([a, b, a], Layout(1, 1, 1, 4))
        self.assertEqual(small[1]["storage_loads"], 0)
        self.assertEqual(small[1]["cpu_writes"], 3)

    def test_missing_parent_terminates_lookup(self):
        # A re-read of an isolated child cannot count as a hit.
        from kvadmit.plan import _Tier

        t = _Tier(Layout(0, 2, 2, 4), "always")
        t.storage[2] = None
        t.step(Prompt((1, 2), 9), 0, 2)
        self.assertEqual(t.stats.storage_loads, 0)
        self.assertEqual(t.stats.prefill, 9)

    def test_gpu_first_and_next_logit(self):
        req = Prompt((1, 2), 8)
        r = compare([req, req], Layout(2, 2, 0, 4))
        self.assertTrue(all(row["prefill"] == 12 for row in r))
        self.assertTrue(all(row["gpu_hits"] == 1 and row["cpu_loads"] == 0 for row in r))

    def test_warmup(self):
        self.write(
            {"timestamp": 0, "input_length": 5, "hash_ids": [3]},
            {"timestamp": 1200, "input_length": 5, "hash_ids": [3]},
            {"timestamp": 1201, "input_length": 11, "hash_ids": [4, 5]},
        )
        r = compare(prompts(self.f, 4, warmup=1, limit=9), Layout(0, 1, 0, 4))
        self.assertEqual((r[1]["requests"], r[1]["cpu_loads"], r[1]["prefill"]), (1, 1, 1))
        with self.assertRaises(ValueError):
            compare(prompts(self.f, 4, warmup=10), Layout(1, 1, 0, 4))

    def test_second_needs_second_store_then_third_read(self):
        p = Prompt((9,), 5)
        second = compare([p] * 3, Layout(0, 4, 0, 4))[2]
        self.assertEqual((second["cpu_loads"], second["cpu_writes"], second["prefill"]), (1, 1, 11))

    def test_choice_respects_budget_and_includes_gpu_only(self):
        p = Prompt((7,), 5)
        r = compare([p] * 2, Layout(0, 1, 0, 4))
        self.assertEqual(choose(r, 0)["policy"], "always")
        self.assertEqual(choose(r, 100)["policy"], "gpu-only")
        with self.assertRaises(ValueError):
            choose(r, float("nan"))

    def test_token_input_matches_ids(self):
        self.write({"token_ids": [101, 2, 3, 4, 5]}, {"token_ids": [101, 2, 3, 4, 6]})
        rows = compare(prompts(self.f, 4), Layout(0, 2, 0, 4))
        self.assertEqual(rows, compare([Prompt((10,), 5)] * 2, Layout(0, 2, 0, 4)))
        self.assertNotEqual(token_keys([1, 2, 3, 4], 2, b"s")[1], token_keys([2, 2, 3, 4], 2, b"s")[1])

    def test_invalid_input_does_not_echo_values(self):
        for case in (
            {"token_ids": [-1020304]},
            {"token_ids": [1020304, True]},
            {"input_length": 1020304, "hash_ids": []},
            {},
        ):
            self.write(case)
            with self.assertRaises(ValueError) as cm:
                list(prompts(self.f, 4))
            self.assertNotIn("1020304", str(cm.exception))

    def test_csv_does_not_contain_tokens(self):
        self.write({"token_ids": [235712984, 1, 2, 3, 5]})
        buf = io.StringIO()
        with redirect_stdout(buf):
            main([str(self.f), "--block", "4", "--storage", "0", "3", "--csv"])
        self.assertNotIn("235712984", buf.getvalue())
        self.assertEqual(len(list(csv.DictReader(io.StringIO(buf.getvalue())))), 10)

    def test_hint_rounds_down_and_handles_failures(self):
        gate = OffloadHints(4, 2, policy="second")
        prompt = [1, 2, 3, 4, 5]
        with gate.request(prompt) as extra:
            self.assertEqual(extra, {"kv_transfer_params": {"max_offload_tokens": 0}})
        with self.assertRaises(TimeoutError):
            with gate.request(prompt) as extra:
                self.assertEqual(extra["kv_transfer_params"]["max_offload_tokens"], 4)
                raise TimeoutError
        with gate.request(prompt) as extra:
            self.assertEqual(extra["kv_transfer_params"]["max_offload_tokens"], 0)
            with self.assertRaises(RuntimeError):
                with gate.request(prompt):
                    self.fail()
        with gate.request(prompt) as extra:
            self.assertEqual(extra["kv_transfer_params"]["max_offload_tokens"], 4)

    def test_published_ledger_conservation(self):
        with (Path(__file__).resolve().parents[1] / "results/tiers.csv").open(encoding="utf8") as f:
            data = list(csv.DictReader(f))
        self.assertEqual(len(data), 160)
        for row in data:
            n = sum(int(row[k]) for k in ("gpu_hits", "cpu_loads", "storage_loads"))
            self.assertEqual(int(row["tokens"]), int(row["prefill"]) + n * int(row["block"]))
            self.assertLessEqual(int(row["storage_writes"]), int(row["cpu_writes"]))
