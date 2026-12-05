#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "loop_res_ops.h"

namespace flint::loop_res_detail {
inline constexpr int kStates = 8;
inline constexpr int kWarps = 8;

// One squared norm per state, followed by one dot-product row per query.
inline constexpr int kMaxStats = 5 * kStates;
inline constexpr int kChannels = 2304;
inline constexpr int kStripeQuads = kWarps * 32 / 4;
inline constexpr int kStripes = kChannels / (kWarps * 32);

__device__ inline float4 UnpackB4(uint2 v) {
  auto lo =
      __bfloat1622float2(__nv_bfloat162_raw{(unsigned short)v.x, (unsigned short)(v.x >> 16)});
  auto hi =
      __bfloat1622float2(__nv_bfloat162_raw{(unsigned short)v.y, (unsigned short)(v.y >> 16)});
  return {lo.x, lo.y, hi.x, hi.y};
}

__device__ inline float4 LoadB4(const void* ptr, int i) {
  return UnpackB4(static_cast<const uint2*>(ptr)[i]);
}

__device__ inline float4 State4(const ResidualParams& r, int b, int row, int i) {
  int offset = row * (r.width / 4) + i;
  if (b < r.num_blocks) return LoadB4(r.blocks, b * r.tokens * (r.width / 4) + offset);
  if (r.partial_type == FLINT_F32) return static_cast<const float4*>(r.partial)[offset];
  return LoadB4(r.partial, offset);
}

__device__ inline const float4* Query4(const FastResidualParams& p, int q) {
  if (p.base.query) return reinterpret_cast<const float4*>(p.base.query + q * p.base.width);
  const float* src = q == 1 || q == 2 ? p.kv : p.qm;
  return reinterpret_cast<const float4*>(src + (2 * p.cross_pass_layer + (q >= 2)) * p.base.width);
}

// Preserve the 512-lane RMS tree while each thread processes several float4 groups.
template <int threads>
__device__ inline float PrefillInvRms(const float4 (&values)[512 / threads + 1], float* sums) {
  constexpr int groups = 512 / threads;
  int i0 = threadIdx.x;
  float roots[groups];
#pragma unroll
  for (int g = 0; g < groups; ++g) {
    auto a = values[g];
    float4 v{__fmul_rn(a.x, a.x), __fmul_rn(a.y, a.y), __fmul_rn(a.z, a.z), __fmul_rn(a.w, a.w)};
    if (!g && i0 < 64) {
      auto b = values[groups];
      v = {__fadd_rn(v.x, __fmul_rn(b.x, b.x)), __fadd_rn(v.y, __fmul_rn(b.y, b.y)),
           __fadd_rn(v.z, __fmul_rn(b.z, b.z)), __fadd_rn(v.w, __fmul_rn(b.w, b.w))};
    }
    roots[g] = (((0.f + v.x) + v.y) + v.z) + v.w;
  }
#pragma unroll
  for (int d = groups / 2; d; d /= 2)
#pragma unroll
    for (int g = 0; g < d; ++g) roots[g] += roots[g + d];
  sums[i0] = roots[0];
  __syncthreads();
#pragma unroll
  for (int d = threads / 2; d >= 32; d /= 2) {
    if (i0 < d) sums[i0] += sums[i0 + d];
    __syncthreads();
  }
  if (i0 < 32) {
    float sum = sums[i0];
#pragma unroll
    for (int d = 16; d; d /= 2) sum += __shfl_down_sync(~0u, sum, d);
    if (!i0) sums[0] = rsqrtf(__fadd_rn(__fmul_rn(sum, 1.f / kChannels), 1e-6f));
  }
  __syncthreads();
  return sums[0];
}

int LaunchBlockResidualPrefill(FastResidualParams p, cudaStream_t stream);
}  // namespace flint::loop_res_detail
