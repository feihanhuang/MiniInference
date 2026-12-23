import unittest

import torch

from benchmark import verify
from minillm.cache import KVCache
from minillm.generate import generate
from minillm.model import Config, Transformer


class Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(7)
        self.m = Transformer(Config(64, 32, 4, 2, 64, 64)).eval()
        self.ids = torch.randint(64, (2, 25))

    def test_all_logits_across_growth(self):
        verify(self.m, self.ids, 13)

    def test_future_invariance(self):
        x = self.ids.clone()
        x[:, 10:] = 0
        torch.testing.assert_close(self.m(x)[:, :10], self.m(self.ids)[:, :10])

    @torch.inference_mode()
    def test_chunked_prefill(self):
        for mode in ["dynamic", "static", "growing"]:
            cache = self.m.new_cache(mode)
            self.m(self.ids[:, :7], cache)
            torch.testing.assert_close(
                self.m(self.ids[:, 7:], cache, 7), self.m(self.ids)[:, 7:]
            )

    def test_greedy(self):
        for mode in ["dynamic", "static", "growing"]:
            torch.testing.assert_close(
                generate(self.m, self.ids, 5, mode),
                generate(self.m, self.ids, 5, "none"),
            )

    def test_capacity_and_reset(self):
        x = torch.ones(1, 2, 1, 4)
        for name, count in [("dynamic", 10), ("static", 0), ("growing", 6)]:
            cache = KVCache(name, 5, 2)
            for i in range(5):
                cache.append(x, x, i)
            self.assertEqual(cache.stats().historical_copy_bytes, count * 64)
            with self.assertRaises(ValueError):
                cache.append(x, x, 5)
            cache.reset()
            self.assertEqual(cache.stats().allocated_bytes, 0)
            with self.assertRaises(ValueError):
                cache.append(x, x, 1)
