import unittest

import torch

from benchmark import MODES, verify
from minillm.cache import KVCache
from minillm.model import Config, RMSNorm, SwiGLU, Transformer, apply_rope, rope_tables


class ResearchTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        self.cfg = Config(96, 32, 4, 2, 64, 80)

    def test_components(self):
        x = torch.randn(2, 3, 32)
        torch.testing.assert_close(
            RMSNorm(32, 1e-5)(x), x / (x.square().mean(-1, keepdim=True) + 1e-5).sqrt()
        )
        f = SwiGLU(self.cfg)
        gate = f.gate(x)
        torch.testing.assert_close(f(x), f.down(gate * gate.sigmoid() * f.up(x)))
        cos, sin = rope_tables(self.cfg)
        q = torch.randn(1, 4, 3, 8)
        phase = torch.arange(17, 20)[:, None] / (10000 ** (torch.arange(4) / 4))
        ref = torch.view_as_complex(q.reshape(1, 4, 3, 4, 2)) * torch.exp(1j * phase)
        torch.testing.assert_close(
            apply_rope(q, cos[17:20], sin[17:20]), torch.view_as_real(ref).flatten(-2)
        )

    @torch.inference_mode()
    def check_device(self, device):
        model = Transformer(self.cfg).eval().to(device)
        for b in (1, 2, 4, 8):
            ids = torch.randint(96, (b, 68)).to(device)
            ref = model(ids)
            verify(model, ids, 30)
            changed = ids.clone()
            changed[:, 17:] = (changed[:, 17:] + 1) % 96
            torch.testing.assert_close(model(changed)[:, :17], ref[:, :17])
            for mode in MODES:
                cache = model.new_cache(mode)
                for start, end in ((0, 15), (15, 17), (17, 33), (33, 65), (65, 68)):
                    pos = start if cache else 0
                    y = model(ids[:, pos:end], cache, pos)
                    torch.testing.assert_close(y, ref[:, pos:end], atol=1e-4, rtol=1e-4)
                for layer in cache or []:
                    if mode == "growing":
                        self.assertEqual(layer.capacity, 80)
                        self.assertEqual(layer.reallocations, 4)
                    layer.reset()
                    self.assertIsNone(layer.value)
                    self.assertIsNone(layer.key)
                    self.assertEqual(layer.historical_copy_bytes, 0)
                for end in range(64, 69):
                    pos = end - 1 if cache and end > 64 else 0
                    y = model(changed[:, pos:end], cache, pos, last_only=True)
                    torch.testing.assert_close(
                        y, model(changed)[:, end - 1 : end], atol=1e-4, rtol=1e-4
                    )

    def test_cpu(self):
        self.check_device("cpu")

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS unavailable")
    def test_mps(self):
        self.check_device("mps")

    def test_invalid(self):
        m = Transformer(self.cfg)
        ids = torch.ones(1, 2, dtype=torch.long)
        for args in [
            (ids, []),
            (ids, None, 1),
            (ids[:, :0],),
            (ids[:0],),
            (ids, m.new_cache("static", 1)),
            (ids, m.new_cache("dynamic"), 1),
        ]:
            with self.assertRaises(ValueError):
                m(*args)
        for mode in MODES[1:]:
            c = KVCache(mode, 4)
            k = torch.randn(2, 4, 2, 8)
            c.append(k, k, 0)
            before = c.stats()
            for bad in (k[:1], k.double(), k[:, :, :0], k[:, :, :, :4], k[0]):
                with self.assertRaises(ValueError):
                    c.append(bad, bad, 2)
                self.assertEqual(before, c.stats())

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS unavailable")
    @torch.inference_mode()
    def test_backend_parity(self):
        model = Transformer(Config()).eval()
        ids = torch.randint(4096, (2, 130))
        ref = model(ids)
        model.to("mps")
        x = ids.to("mps")
        for mode in MODES:
            cache = model.new_cache(mode)
            pieces = [model(x[:, :127], cache)]
            for i in range(127, 130):
                pos = i if cache else 0
                pieces.append(model(x[:, pos : i + 1], cache, pos, last_only=True))
            torch.testing.assert_close(
                torch.cat(pieces, 1).cpu(), ref, atol=1e-4, rtol=1e-4
            )

    def test_ownership_and_reuse(self):
        for mode in MODES[1:]:
            cache = KVCache(mode, 65)
            x = torch.randn(2, 3, 16, 8)
            saved = x.clone()
            cache.append(x, -x, 0)
            x.zero_()
            torch.testing.assert_close(cache.key[:, :, :16], saved)
            torch.testing.assert_close(cache.value[:, :, :16], -saved)
            cache.reset()
            cache.append(x, x, 0)
            self.assertEqual(cache.stats().length, 16)
            torch.testing.assert_close(cache.key[:, :, :16], x)
