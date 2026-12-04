#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "attention_ops.h"
#include "exl3_fragment.cuh"

namespace flint::dense {
using B = __nv_bfloat16;
// Four adjacent elements per lane keep WHT input, scale and output vectorized.
__device__ inline void PanelWht(float (&v)[4]) {
  // Round normalization before the first butterfly, as in canonical WHT.
#pragma unroll
  for (float& x : v) x = __fmul_rn(x, 0.0883883461356163f);
#pragma unroll
  for (int stride = 1; stride <= 2; stride *= 2) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (j & stride) continue;
      float a = v[j], b = v[j + stride];
      v[j] = a + b;
      v[j + stride] = a - b;
    }
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
#pragma unroll
    for (int d = 1; d < 32; d *= 2) {
      float peer = __shfl_xor_sync(0xffffffff, v[j], d);
      v[j] = threadIdx.x & d ? peer - v[j] : v[j] + peer;
    }
  }
}

struct alignas(8) BfQuad {
  B v[4];
};
struct alignas(8) HalfQuad {
  __half v[4];
};

__device__ inline B Gate(B x, B gate) {
  return __float2bfloat16_rn(float(x) * (1.f / (1.f + expf(-float(gate)))));
}
__device__ inline void StoreCompensated(__half* dst, int width, float a, float b) {
  __half2 hi = __floats2half2_rn(a, b);
  float2 rounded = __half22float2(hi);
  *reinterpret_cast<__half2*>(dst) = hi;
  *reinterpret_cast<__half2*>(dst + width) =
      __floats2half2_rn((a - rounded.x) * 4096.f, (b - rounded.y) * 4096.f);
}

__device__ inline void PrepareCombined(DenseAttentionInput dst, const B* head, int query) {
  int lane = threadIdx.x;
  int col = (query % 24) * 128 + 4 * lane;
  auto gate = static_cast<const BfQuad*>(dst.gate)[query * 32 + lane];
  auto scale = static_cast<const HalfQuad*>(dst.suh)[col / 4];
  float values[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    B gated = Gate(head[4 * lane + j], gate.v[j]);
    values[j] = float(gated) * __half2float(scale.v[j]);
  }
  PanelWht(values);
#pragma unroll
  for (int j = 0; j < 4; j += 2) {
    auto* ptr =
        static_cast<__half*>(dst.fragments) + exl3::FragmentOffset(query / 24, 3072, col + j, 0);
    StoreCompensated(ptr, 3072, values[j], values[j + 1]);
  }
}
}  // namespace flint::dense
