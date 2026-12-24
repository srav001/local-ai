"""Check prompt reuse with real MLX cache classes and a tiny CPU-only model."""

from pathlib import Path
import sys
import unittest

import mlx.core as mx
from mlx_lm.models.cache import KVCache, RotatingKVCache

sys.path.insert(0, str(Path(__file__).resolve().parent))
from engine import generate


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
