#pragma once

#include <cuda_bf16.h>

#include "sconv_ops.h"

namespace flint::sconv {
template <typename V>
struct History {
  V a, b, d;
  __device__ void Advance(V x) {
    a = b;
    b = d;
    d = x;
  }
};
__device__ inline __nv_bfloat16 Convolve(History<float> h, float x, const float (&w)[4],
                                         bool dynamic) {
  float window[] = {h.a, h.b, h.d, x};
  float sum = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) sum = __fadd_rn(sum, __fmul_rn(w[j], window[dynamic ? 3 - j : j]));
  return __float2bfloat16_rn((sum + x) * (dynamic ? 1.f / 3.f : 1.f / 2.2360679775f));
}
__device__ inline float SumSquares(const float (&x)[4]) {
  float sum = 0;
#pragma unroll
  for (float v : x) sum = __fadd_rn(sum, __fmul_rn(v, v));
  for (int d = 16; d; d /= 2) sum += __shfl_down_sync(0xffffffff, sum, d);
  return __shfl_sync(0xffffffff, sum, 0);
}
__device__ inline float ClipScale(float ss) {
  return fminf(1.f, 22.627416997969522f * __frcp_rn(sqrtf(ss) + 1e-6f));
}
__device__ inline float Delta(const FusedQkvPrepParams& p, int kv, int t, int head, int j) {
  int idx = (t * 8 + head) * 4 + j;
  if (!p.delta_parts) return float(static_cast<const __nv_bfloat16*>(p.kv[kv].delta)[idx]);
  float sum = 0;
  int stride = p.kv[kv].tokens * 32;
  for (int split = 0; split < p.delta_splits; ++split)
    sum += p.delta_parts[(kv * p.delta_splits + split) * stride + idx];
  return float(__float2bfloat16_rn(sum));
}
}  // namespace flint::sconv
