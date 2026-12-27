import random
import unittest
from collections import OrderedDict

from kvadmit import POLICIES, Admission, Decision, PrefixCache


class AdmissionTests(unittest.TestCase):
    def test_invalid(self):
        for cap in (True, -1, 0, 2.5):
            with self.assertRaises(ValueError):
                Admission(cap)
        for invalid in (-1, 2, float("nan")):
            with self.assertRaises(ValueError):
                Admission(1, tolerance=invalid)
        with self.assertRaises(ValueError):
            Admission(1, "nope")
        for hits in (-1, 2, 0.5):
            with self.assertRaises(ValueError):
                Admission(1).cutoff([1], hits)

    def test_second_sighting_is_not_a_hit(self):
        c = PrefixCache(4, "second")
        keys = [1, 2, 3]
        self.assertEqual(c.commit(keys, self.fail), Decision(0, 0, 3))
        self.assertEqual(c.lookup(keys), ())
        self.assertEqual(c.commit(keys, lambda i: i), Decision(0, 3, 0))
        self.assertEqual(c.lookup(keys), (0, 1, 2))
        self.assertEqual(c.commit(keys, self.fail), Decision(3, 0, 0))

    def test_fork(self):
        c = PrefixCache(4, "always")
        for keys in ([1, 2, 3], [1, 4, 5]):
            c.commit(keys, lambda i: keys[i])
        self.assertEqual(c.lookup([1, 2, 3]), (1, 2))
        self.assertEqual(c.lookup([1, 4, 5]), (1, 4, 5))
        self.assertEqual(c.lookup([1, 7, 8]), (1,))

    def test_long_prompt_keeps_first_blocks(self):
        c = PrefixCache(2, "always")
        self.assertEqual(c.commit([], self.fail), Decision(0, 0, 0))
        self.assertEqual(c.commit([1, 2, 3, 4], lambda i: i), Decision(0, 2, 2))
        self.assertEqual(c.lookup([1, 2, 3, 4]), (0, 1))

    def test_first_reuse_counted_only_once(self):
        a = Admission(2, "fixed")
        a.cutoff([1, 2], 0)
        b = a._buckets[(0, 2)]
        self.assertEqual(b.resolved, 0)
        a.cutoff([1], 1)
        a.cutoff([1], 1)
        a.cutoff([3], 0)
        self.assertEqual((b.reused, b.resolved), (1, 2))

    def test_survives_failed_page_copy(self):
        c = PrefixCache(3, "always")
        c.commit([1, 2, 3], lambda i: i)

        def fail_tail(i):
            if i == 2:
                raise OSError("copy failed")
            return i

        with self.assertRaises(OSError):
            c.commit([1, 4, 5], fail_tail)
        self.assertEqual(c.lookup([1, 4, 5]), (0, 1))
        self.assertEqual(c.commit([1, 4, 5], lambda i: i), Decision(2, 1, 0))

    def test_bypass_can_recover(self):
        c = PrefixCache(8)
        for i in range(80):
            c.commit([i], lambda _: i)
        self.assertEqual(c.lookup([79]), ())
        self.assertEqual(c.commit([79], lambda _: 79), Decision(0, 1, 0))
        self.assertEqual(c.lookup([79]), (79,))

    def test_causal_future_cannot_change_cutoffs(self):
        common = [[i] for i in range(100)]

        def run(seq):
            c = PrefixCache(5)
            return [c.commit(keys, lambda _: None) for keys in seq]

        self.assertEqual(run(common + [[99]] * 10)[:100], run(common + [[9]] * 10)[:100])

    def test_random_paths_against_independent_lru(self):
        rng = random.Random(3455)
        for cap in (1, 5, 19):
            full = OrderedDict()
            stores = {p: PrefixCache(cap, p) for p in POLICIES}
            for _ in range(800):
                branch = tuple(rng.randrange(3) for _ in range(rng.randrange(13)))
                keys = [branch[: j + 1] for j in range(len(branch))]
                # Independent LRU: dictionary membership before any touches,
                # then a tail-to-root refresh and truncation after the request.
                expected = sum(k in full for k in keys)
                for k in reversed(keys):
                    full.pop(k, None)
                    full[k] = True
                while len(full) > cap:
                    full.popitem(last=False)
                for name, c in stores.items():
                    prev = c.lookup(keys)
                    called = []

                    def page(i):
                        called.append(i)
                        return keys[i]

                    d = c.commit(keys, page)
                    self.assertEqual(called, list(range(d.hits, d.hits + d.stored)))
                    self.assertEqual(prev, tuple(keys[: d.hits]))
                    self.assertEqual(c.lookup(keys), tuple(keys[: d.hits + d.stored]))
                    self.assertEqual(d.hits + d.stored + d.skipped, len(keys))
                    self.assertLessEqual(len(c), cap)
                    for k in c._data:
                        if len(k) > 1:
                            self.assertIn(k[:-1], c._data)
                    if name == "always":
                        self.assertEqual(d.hits, expected)
                        self.assertEqual(list(c._data), list(full))
                    else:
                        self.assertEqual(list(c.admission._shadow), list(full))
                        self.assertLessEqual(c.admission.tracked_blocks, cap)
