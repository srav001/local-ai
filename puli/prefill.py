"""Puli 1.5 packed prefill on the base M5. Expand tiles, not entire matrices.

The target stores 16 ternary weights per word. Each thread expands words
into the shared weight tile; the GPU multiplies it before reusing the tile.
Match MLX 0.33's thin and split-K reduction order to preserve half rounding.
"""

import mlx.core as mx


_kernel = mx.fast.metal_kernel(
    name="tern_packed_prefill",
    input_names=["x", "q", "g", "s", "r", "tokens"],
    output_names=["y"],
    header="""
    #include <metal_tensor>
    #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
    """,
    source="""
    constexpr uint BK = 64;
    constexpr float G[4] = {0.62f, 0.86f, 1.12f, 1.48f};
    uint t = thread_position_in_threadgroup.x;
    int m0 = threadgroup_position_in_grid.x * BM;
    int w0 = threadgroup_position_in_grid.y * BW;
    int width = min(int(BW), int(tokens[0]) - w0);
    threadgroup half tile[BM*BK];
    auto b = tensor(tile, dextents<int, 2>(BK, BM));
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            BW, BM, BK, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;
    // The device tensor's second extent bounds the final partial token tile.
    device half* xp = const_cast<device half*>(x);
    auto a = tensor(xp + w0*K, dextents<int, 2>(BK, width), array<int, 2>({1,K}));
    auto acc = mm.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
    for (uint i=0; i<acc.get_capacity(); ++i) acc[i] = 0.0f;
    uint part = threadgroup_position_in_grid.z;
    uint lo_k = THIN ? part * 64 : part * 4096;
    uint hi_k = THIN || PARTS == 1 ? K : min(uint(K), lo_k + 4096u);
    // Thin: process one 64-column stripe, skip the other three.
    for (uint k=lo_k; k<hi_k; k += THIN ? 256 : BK) {
      for (uint slot=t; slot<BM*BK/16; slot+=128) {
        uint row = m0 + slot/(BK/16);
        float rf = float(r[row]);
        uint c = k/16 + slot%(BK/16);
        uint bits = q[row*(K/16)+c];
        uint gi = (g[row*(K/64)+c/4] >> (2*(c&3))) & 3;
        half f = half(G[gi] * float(s[row*(K/128)+c/8]) * rf);
        threadgroup half4* bp = (threadgroup half4*)(tile + slot*16);
        for (uint j=0; j<2; ++j) {
          uint v = bits << (8*j);
          half4 lo = as_type<half4>(uint2(v,v<<2) & 0xC000C000u);
          half4 hi = as_type<half4>(uint2(v<<4,v<<6) & 0xC000C000u);
          bp[j] = half4(lo.xz, hi.xz) * 0.5h * f;
          bp[j+2] = half4(lo.yw, hi.yw) * 0.5h * f;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      auto av = tensor(xp + w0*K + k, dextents<int, 2>(BK, width), array<int, 2>({1,K}));
      mm.run(av, b, acc);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto dst = tensor(y + part*tokens[0]*M + w0*M + m0, dextents<int, 2>(BM, width), array<int, 2>({1,M}));
    acc.store(dst);
    """,
)


# Maximum profitable uncached width for each (output, input) shape.
SHAPES = {(6656, 19968): 1024, (19968, 6656): 192, (4096, 6656): 192, (6656, 4096): 192}


def can_project(m, k, shape):
    # Below 16 tokens MLX uses a different reduction order. Only specialize
    # the single-sequence suffix produced by the pinned runner.
    return len(shape) == 3 and shape[0] == 1 and shape[2] == k and 16 <= shape[1] <= SHAPES.get((m, k), 0)


def project(m, z):
    """Use with spin(x, m.d, ordered=False), not the decode permutation."""
    w = z.size // m.K
    # MLX uses interleaved stripes of 64 columns for 16..64 tokens and
    # contiguous groups of 4096 for the wide down-projection above 64.
    # See mlx/backend/metal/matmul.cpp at v0.33.0. Specialize on grouping,
    # never on the exact prompt length (otherwise kernels accumulate).
    thin = w <= 64
    parts = 4 if thin else 5 if m.K == 19968 else 1
    bw = 32 if w <= 32 else 64
    bm = 128 if w > 256 else 64
    result = _kernel(
        inputs=[z, m.q, m.g, m.s, m.r, mx.array([w], mx.uint32)],
        template=[("K", m.K), ("M", m.M), ("PARTS", parts), ("THIN", thin), ("BW", bw), ("BM", bm)],
        grid=(128 * (m.M // bm), (w + bw - 1) // bw, parts),
        threadgroup=(128, 1, 1),
        output_shapes=[(parts, *z.shape[:-1], m.M)],
        output_dtypes=[mx.float32],
    )[0]
    total = result[0]
    for i in range(1, parts):
        total = total + result[i]
    return total.astype(mx.float16).astype(mx.float32)
