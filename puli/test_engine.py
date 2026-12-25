"""CPU-only cache/dispatch checks and an opt-in packed Metal regression test."""

import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import mlx.core as mx
from mlx_lm.models.cache import KVCache, RotatingKVCache

sys.path.insert(0, str(Path(__file__).resolve().parent))
from engine import generate, supports_prefill


class PrefillTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("LOCAL_AI_TEST_METAL") == "1", "opt-in M5 test")
    def test_packed_matches_dense(self):
        if not supports_prefill():
            self.skipTest("requires the supported M5 and MLX version")
        from types import SimpleNamespace
        import numpy as np
        from prefill import SHAPES, project

        # Synthetic weights: no downloaded model, and a dense reference that
        # does not depend on the Metal decoder. Use a prime period larger
        # than the number of 64-row tiles so each 64/128-row tile is distinct.
        period = 313
        rng = np.random.default_rng(71)
        shift = np.r_[14:-1:-2, 30:15:-2].astype(np.uint32)
        gains = np.array([0.62, 0.86, 1.12, 1.48], np.float32)
        for (m, k), limit in SHAPES.items():
            def rows(x):
                return mx.tile(mx.array(x), ((m + period - 1) // period, 1))[:m]

            t = rng.integers(-1, 2, (period, k), dtype=np.int8)
            bits = (t.reshape(period, -1, 16) & 3).astype(np.uint32) << shift
            g = rng.integers(0, 256, (period, k // 64), dtype=np.uint8)
            s = rng.uniform(0.1, 1, (period, k // 128)).astype(np.float16)
            r = rng.uniform(0.1, 1, (period, 1)).astype(np.float32)
            layer = SimpleNamespace(M=m, K=k, q=rows(np.bitwise_or.reduce(bits, axis=-1)),
                                    g=rows(g), s=rows(s), r=rows(r).flatten())
            gi = ((g[:, :, None] >> np.arange(0, 8, 2)) & 3).reshape(period, -1)
            scale = (gains[gi] * s.repeat(8, axis=1) * r).astype(np.float16)
            dense = rows(t * scale.repeat(16, axis=1))
            for width in (16, 32, 33, 64, 65, limit, *([256, 257] if limit > 256 else [])):
                z = mx.array(rng.standard_normal((1, width, k), dtype=np.float32), mx.float16)
                expected = (z @ dense.T).astype(mx.float32)
                got = project(layer, z)
                self.assertTrue(mx.array_equal(expected.view(mx.uint32), got.view(mx.uint32)).item(),
                                (m, k, width))

    def test_uncached_suffix_and_projection_boundaries(self):
        from prefill import can_project

        for m, k, last in [(6656, 19968, 1024), (19968, 6656, 192), (4096, 6656, 192), (6656, 4096, 192)]:
            for n in (1, 8, 9, 15, 16, 64, 65, 192, 193, 1024, 1025):
                self.assertEqual(can_project(m, k, (1, n, k)), 16 <= n <= last, (m, k, n))
            for shape in [(2, 16, k), (16, k), (1, 16, k + 1), (1, 16, 1, k)]:
                self.assertFalse(can_project(m, k, shape))
        self.assertFalse(can_project(8192, 6656, (1, 32, 6656)))

    @patch.dict(os.environ, {}, clear=True)
    @patch("engine.mx")
    def test_only_on_the_verified_device_and_mlx(self, mlx):
        mlx.__version__ = "0.33.0"
        mlx.default_device.return_value.type = mlx.gpu
        info = mlx.device_info.return_value = {"architecture": "applegpu_g17g"}
        self.assertTrue(supports_prefill())
        with patch.dict(os.environ, MLX_METAL_GPU_ARCH="applegpu_g17g"):
            self.assertFalse(supports_prefill())
        with patch.dict(info, architecture="unknown"):
            self.assertFalse(supports_prefill())
        mlx.__version__ = "0.34.0"
        self.assertFalse(supports_prefill())
        mlx.__version__ = "0.33.0"
        mlx.default_device.return_value.type = mlx.cpu
        self.assertFalse(supports_prefill())


class Model:
    saved = None
    c = {"output_multiplier": 1, "final_logit_softcapping": 30}

    def cache(self):
        return [KVCache(), RotatingKVCache(8)]

    def __call__(self, ids, cache):
        x = ids.reshape(1, 1, -1, 1)
        full, local = (layer.update_and_fetch(x, x)[0] for layer in cache)
        target = (mx.sum(full) + mx.sum(local[..., -8:, :])) % 64
        return (-mx.abs(mx.arange(64) - target)).reshape(1, 1, 64).astype(mx.float32)


def reply(model, ids, temperature=0):
    return list(generate(model, ids, 3, temperature=temperature, top_p=0.95, check_client=lambda: None))


class CacheTests(unittest.TestCase):
    def test_replay_extend_fork_shorten_rotate(self):
        with mx.stream(mx.cpu):
            model = Model()
            for ids, reused in [
                ([1, 2, 3], 0),
                ([1, 2, 3], 3),
                ([1, 2, 3, 4, 5], 3),
                ([1, 2, 3, 6, 1], 3),
                ([1, 2, 3], 2),
                ([1, 2, 3, 4, 5, 6, 7, 8, 9], 3),
                ([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 9),
                ([1, 2, 3, 4, 5, 6, 7, 8, 9, 11], 0),
                ([7] * 2050, 0),
            ]:
                with self.subTest(length=len(ids), reused=reused):
                    self.assertEqual(reply(model, ids), reply(Model(), ids))
                    self.assertEqual(model.reuse, reused)

    def test_sampling(self):
        with mx.stream(mx.cpu):
            result = reply(Model(), [1, 2, 3], temperature=1)
            self.assertEqual(len(result), 3)
            self.assertTrue(all(0 <= token < 64 for [token] in result))


if __name__ == "__main__":
    unittest.main()
