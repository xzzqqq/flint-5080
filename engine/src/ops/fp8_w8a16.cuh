#pragma once

#include <cuda_bf16.h>

#include "fp8_matrix.h"

namespace flint::fp8 {
using B = __nv_bfloat16;
using Acc = float[4];

template <bool FetchLine>
__device__ inline uint4 Stream(const uint8_t* ptr) {
  uint4 v;
  // A vocabulary warp consumes both 64-byte halves of each 128-byte line.
  if constexpr (FetchLine)
    asm("ld.global.cs.L2::128B.v4.u32 {%0,%1,%2,%3},[%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr));
  else
    asm("ld.global.cs.v4.u32 {%0,%1,%2,%3},[%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr));
  return v;
}

// CUDA 13.0 has a native packed E4M3FN-to-half conversion. Every finite
// E4M3FN value is exact in both half and BF16. Only weights take this path.
__device__ inline unsigned Pair(unsigned bytes) {
  unsigned pair;
  asm("{ .reg .b32 h; .reg .b16 lo, hi; .reg .f32 x, y;"
      "cvt.rn.f16x2.e4m3x2 h, %1; mov.b32 {lo,hi}, h;"
      "cvt.f32.f16 x, lo; cvt.f32.f16 y, hi; cvt.rn.bf16x2.f32 %0, y, x; }"
      : "=r"(pair)
      : "h"(static_cast<unsigned short>(bytes)));
  return pair;
}

__device__ inline void Step(Acc& d, unsigned lo, unsigned hi, unsigned x, unsigned y) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(Pair(lo)), "r"(Pair(hi)), "r"(Pair(lo >> 16)), "r"(Pair(hi >> 16)), "r"(x), "r"(y));
}

struct WeightPanel {
  uint4 lo, hi;
};
template <int Width, bool FetchLine = false>
__device__ inline WeightPanel LoadPanel(const uint8_t* row) {
  return {Stream<FetchLine>(row), Stream<FetchLine>(row + 8 * Width)};
}

__device__ inline void Panel(Acc& blk, WeightPanel w, const B* activations) {
  const auto* x = reinterpret_cast<const uint4*>(activations);
  uint4 a = x[0], b = x[1];
  Step(blk, w.lo.x, w.hi.x, a.x, a.y);
  Step(blk, w.lo.y, w.hi.y, a.z, a.w);
  Step(blk, w.lo.z, w.hi.z, b.x, b.y);
  Step(blk, w.lo.w, w.hi.w, b.z, b.w);
}

__device__ inline void StepPair(Acc& d0, Acc& d1, unsigned lo, unsigned hi, unsigned x0,
                                unsigned y0, unsigned x1, unsigned y1) {
  unsigned w0 = Pair(lo), w1 = Pair(hi), w2 = Pair(lo >> 16), w3 = Pair(hi >> 16);
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
      : "+f"(d0[0]), "+f"(d0[1]), "+f"(d0[2]), "+f"(d0[3])
      : "r"(w0), "r"(w1), "r"(w2), "r"(w3), "r"(x0), "r"(y0));
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
      : "+f"(d1[0]), "+f"(d1[1]), "+f"(d1[2]), "+f"(d1[3])
      : "r"(w0), "r"(w1), "r"(w2), "r"(w3), "r"(x1), "r"(y1));
}

__device__ inline void PanelPair(Acc& blk0, Acc& blk1, WeightPanel w, const B* act0,
                                 const B* act1) {
  const auto* x0 = reinterpret_cast<const uint4*>(act0);
  const auto* x1 = reinterpret_cast<const uint4*>(act1);
  uint4 a0 = x0[0], b0 = x0[1];
  uint4 a1 = x1[0], b1 = x1[1];
  StepPair(blk0, blk1, w.lo.x, w.hi.x, a0.x, a0.y, a1.x, a1.y);
  StepPair(blk0, blk1, w.lo.y, w.hi.y, a0.z, a0.w, a1.z, a1.w);
  StepPair(blk0, blk1, w.lo.z, w.hi.z, b0.x, b0.y, b1.x, b1.y);
  StepPair(blk0, blk1, w.lo.w, w.hi.w, b0.z, b0.w, b1.z, b1.w);
}

template <int Width, int Warps, int Block>
__device__ inline void Blocks(const B* x, Fp8MatrixView w, int tile, Acc& acc, int tokens) {
  static_assert((Block == 64 || Block == 128) && Width % Block == 0);
  int lane = threadIdx.x % 32, group = lane / 4;
  int row = tile * 16 + group;
  auto* weights = w.data + row * Width + 16 * (lane % 4);
  auto* scales = w.scale + row * (Width / Block);
  x += min(group, tokens - 1) * Width + 16 * (lane % 4);
  for (int i = threadIdx.x / 32 % Warps; i < Width / Block; i += Warps) {
    Acc blk{};
#pragma unroll
    for (int k = 0; k < Block; k += 64)
      Panel(blk, LoadPanel<Width>(weights + i * Block + k), x + i * Block + k);
    float s0 = scales[i], s1 = scales[8 * (Width / Block) + i];
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = fmaf(blk[j], j < 2 ? s0 : s1, acc[j]);
  }
}

template <int Width, int Warps>
__device__ inline void Project(const B* x, Fp8MatrixView w, int tile, Acc& acc, int tokens = 8) {
  if (w.block_k == 128)
    Blocks<Width, Warps, 128>(x, w, tile, acc, tokens);
  else
    Blocks<Width, Warps, 64>(x, w, tile, acc, tokens);
}
}  // namespace flint::fp8
