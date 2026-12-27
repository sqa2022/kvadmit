import io
import json
import struct
import tempfile
import unittest
from pathlib import Path

from kvadmit.replay import replay
from kvadmit.trace import Request, read_jsonl, read_lcp


def lcp(future=0):
    header = bytearray(8192)
    magic = 0x6C63700000000001
    struct.pack_into("<12Q", header, 0, magic, 1, 1, 1, 65, 65, 1, 1, 65, 1, 3, 16)
    struct.pack_into("<Q", header, 8184, magic)
    row = struct.pack("<5q3I4i", 1, 3, 42, -1, future, 1, 1, 65, 1029, 9, 0, 0)
    return bytes(header) + row + b"".join(struct.pack("<Qq", i + 1, future) for i in range(65))


class TraceTests(unittest.TestCase):
    def test_lcp_ignores_oracle_and_partial_tail(self):
        for future in (-1, 12345):
            self.assertEqual(list(read_lcp(io.BytesIO(lcp(future)))), [Request((32, 64), 1029)])

    def test_reject_corruption(self):
        for data in (b"", b"x" + lcp()[1:], lcp()[:-1], lcp() + b"x"):
            with self.assertRaises(ValueError):
                list(read_lcp(io.BytesIO(data)))

    def test_jsonl(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "in.jsonl"
            row = dict(input_length=1025, timestamp=4, hash_ids=[7, 8, 9])
            path.write_text(json.dumps(row))
            self.assertEqual(list(read_jsonl(path)), [Request((7, 8), 1025)])
            for bad in (dict(timestamp=2), dict(hash_ids=[]), dict(hash_ids=[4, 4]), dict(input_length=-9)):
                path.write_text(json.dumps(row) + "\n" + json.dumps(row | bad))
                with self.assertRaises(ValueError):
                    list(read_jsonl(path))

    def test_report_includes_uncacheable_tokens(self):
        rows = replay([Request((1,), 520), Request((1,), 513)], "demo", 1)
        self.assertEqual(rows[0]["writes"], 1)
        self.assertEqual(rows[0]["prefill"], 521)
        self.assertEqual(rows[1]["prefill"], 1033)
        self.assertIsNone(replay([Request((), 5)], "demo", 1)[0]["writes_saved_pct"])

    def test_reject_empty(self):
        with self.assertRaises(ValueError):
            replay([], "demo", 4)
