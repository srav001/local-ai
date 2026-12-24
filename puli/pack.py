"""Convert the pinned ternary checkpoint to the Mac runner's exact two-bit layout."""

from pathlib import Path
import sys

import mlx.core as mx
import numpy as np


# The .st files store five trits per byte. The supplied Metal kernel expects
# sixteen per uint32, interleaved across the two half-words. No requantization.
pack = mx.fast.metal_kernel(
    name="puli_load_ternary",
    input_names=["q"],
    output_names=["y"],
    source="""
    constexpr uint div[5] = {1, 3, 9, 27, 81};
    const uint i = thread_position_in_grid.x;
    uint bits = 0;
    #pragma unroll
    for (uint j = 0; j < 16; ++j) {
        const uint t = (i << 4) + j;
        const uint c = (uint(q[t/5]) / div[t%5]) % 3;
        const uint shift = ((j < 8) ? 14u : 30u) - 2u * (j & 7);
        bits |= ((c+3u)&3u) << shift;
    }
    y[i] = bits;
    """,
)


def convert(model, destination):
    mx.set_cache_limit(64 << 20)
    with destination.open("xb") as out:
        for path in sorted(model.glob("layer-*.st")):
            tensors = mx.load(str(path), format="safetensors")
            # Match the layer and projection order of the pinned Puli loader.
            for key in sorted(k for k in tensors if k.endswith(".weight.g")):
                q = tensors[key[:-1] + "q"]
                size = tensors[key].size * 64
                if q.dtype != mx.uint8 or q.size != (size + 4) // 5 or size % 16:
                    raise ValueError(f"Invalid ternary tensor {path.name}:{key}")
                words = pack(
                    inputs=[q],
                    grid=(size // 16, 1, 1),
                    threadgroup=(256, 1, 1),
                    output_shapes=[(size // 16,)],
                    output_dtypes=[mx.uint32],
                )[0]
                out.write(memoryview(np.asarray(words)))


if __name__ == "__main__":
    print("Powered by Loyal Puli 1.5 30B by Loyal — https://loyal.ai", flush=True)
    convert(Path(sys.argv[1]), Path(sys.argv[2]))
