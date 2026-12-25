"""Run the pinned upstream Puli implementation with file-backed 2-bit weights."""

import copy
from importlib.util import module_from_spec, spec_from_file_location
import os
from os.path import commonprefix
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm.models.cache import trim_prompt_cache


def supports_prefill():
    return (
        mx.__version__ == "0.33.0"
        and mx.default_device().type == mx.gpu
        and not any(key.startswith("MLX_METAL_") for key in os.environ)
        and mx.device_info().get("architecture") == "applegpu_g17g"
    )


def load(path, *, m5_prefill=False):
    # Load only the verified runner, without putting downloaded files on
    # sys.path or replacing a class in a shared, imported module.
    spec = spec_from_file_location("puli_mlx", path / "puli_mlx.py")
    native = module_from_spec(spec)
    spec.loader.exec_module(native)

    # MLX allocation guidance, not a process-wide memory cap.
    mx.set_memory_limit(14 << 30)
    mx.set_cache_limit(128 << 20)
    # Keep the 6.25 GB Metal layout reclaimable instead of allocating a
    # second private copy on every load. The original checkpoint is unchanged.
    weights = Path(__file__).resolve().parents[1] / f".local/profiles/{path.name}-metal.u32"
    words = np.memmap(weights, dtype=np.uint32, mode="r")
    offset = 0
    fused = m5_prefill and supports_prefill()
    if fused:
        from prefill import can_project, project

    class MappedTern(native.Tern):
        def __init__(self, q, s, g, r, d):
            nonlocal offset
            self.M, self.K = s.shape[0], s.shape[1] * 128
            end = offset + self.M * self.K // 16
            self.q = mx.asarray(words[offset:end].reshape(self.M, -1), copy=False)
            offset = end
            self.s = mx.power(2.0, (s.astype(mx.float32) - 128) / 24).astype(mx.float16)
            self.g = g
            self.r, self.d = (a.flatten().astype(mx.float32) for a in (r, d))
            mx.eval(*self.arrays())

        if fused:
            def __call__(self, x):
                if can_project(self.M, self.K, x.shape):
                    return project(self, native.spin(x, self.d))
                return super().__call__(x)

    native.Tern = MappedTern
    model = native.Puli(path)
    model.saved = None
    model.reuse = 0
    if offset != words.size:
        raise ValueError("Puli layout mismatch. Verify the pinned model and packed cache.")
    return model


def generate(model, ids, limit, *, temperature, top_p, check_client):
    # Keep the upstream top-64 sampling rules while reusing prompt state.
    def pick(y):
        if not temperature or not top_p:
            return y.argmax(-1)
        c = model.c
        cap = c["final_logit_softcapping"]
        scores = mx.tanh(y.astype(mx.float32) * c["output_multiplier"] / cap) * (cap / temperature)
        indices = mx.argpartition(-scores, 63, axis=-1)[..., :64]
        top = mx.take_along_axis(scores, indices, axis=-1)
        order = mx.argsort(-top, axis=-1)
        top = mx.take_along_axis(top, order, axis=-1)
        probs = mx.softmax(top, axis=-1)
        top = mx.where(mx.cumsum(probs, axis=-1) - probs < top_p, top, -mx.inf)
        choice = mx.random.categorical(top)[..., None]
        position = mx.take_along_axis(order, choice, axis=-1)
        return mx.take_along_axis(indices, position, axis=-1).squeeze(-1)

    # Preserve the last prompt, not generated text. Reuse shared instructions
    # and tool schemas, even for a new chat. After the sliding window rotates
    # only an exact match or extension can safely reuse that checkpoint.
    prefix, cache, logits = model.saved or ([], [], None)
    model.saved = None
    model.reuse = len(prefix)
    if ids[: model.reuse] != prefix:
        # If the new prompt is shorter, re-run its final token for logits.
        shared = min(len(commonprefix([ids, prefix])), len(ids) - 1)
        drop = len(prefix) - shared
        model.reuse = shared if shared and trim_prompt_cache(cache, drop) == drop else 0
    if not model.reuse:
        cache = model.cache()
    for i in range(model.reuse, len(ids), 1024):
        check_client()
        logits = model(mx.array([ids[i : i + 1024]]), cache)
        mx.eval(logits)
    model.saved = ids, copy.deepcopy(cache), logits
    current = pick(logits)
    for i in range(limit):
        check_client()
        if i + 1 < limit:
            following = pick(model(current, cache))
            mx.async_eval(following)
        token = current.item()
        yield [token]
        if token in (200001, 200008) or i + 1 == limit:
            return
        current = following
