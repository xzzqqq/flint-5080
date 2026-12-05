#include <math_constants.h>

#include "loop_res_common.cuh"

using namespace flint::loop_res_detail;

namespace {
template <int Queries>
__global__ void BlockResidualPrefill(FastResidualParams p) {
  __shared__ float warp_stats[8 * kMaxStats], stats[kMaxStats], weights[Queries][8], sums[512];
  const auto& r = p.base;
  const int t = blockIdx.x, nb = r.num_blocks + 1;
  const int task = threadIdx.x / 8, lane = threadIdx.x % 8;
  if (task < 8 * nb) {
    const int warp = task / nb, a = task % nb;
    float4 v[Queries + 1]{};
#pragma unroll
    for (int i = 0; i < kStripes; ++i) {
      const int c = i * kStripeQuads + warp * 8 + lane;
      const float4 x = State4(r, a, t, c);
      v[0] = {fmaf(x.x, x.x, v[0].x), fmaf(x.y, x.y, v[0].y), fmaf(x.z, x.z, v[0].z),
              fmaf(x.w, x.w, v[0].w)};
#pragma unroll
      for (int q = 0; q < Queries; ++q) {
        const float4 y = Query4(p, q)[c];
        v[q + 1] = {fmaf(x.x, y.x, v[q + 1].x), fmaf(x.y, y.y, v[q + 1].y),
                    fmaf(x.z, y.z, v[q + 1].z), fmaf(x.w, y.w, v[q + 1].w)};
      }
    }
    const unsigned mask = 0xffu << ((threadIdx.x % 32) - lane);
#pragma unroll
    for (int row = 0; row <= Queries; ++row) {
#pragma unroll
      for (int d = 4; d; d /= 2) {
        v[row].x += __shfl_down_sync(mask, v[row].x, d, 8);
        v[row].y += __shfl_down_sync(mask, v[row].y, d, 8);
        v[row].z += __shfl_down_sync(mask, v[row].z, d, 8);
        v[row].w += __shfl_down_sync(mask, v[row].w, d, 8);
      }
      if (!lane)
        warp_stats[warp * kMaxStats + row * nb + a] = (v[row].x + v[row].z) + (v[row].y + v[row].w);
    }
  }
  __syncthreads();
  if (threadIdx.x < nb * (Queries + 1)) {
    float sum = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) sum += warp_stats[w * kMaxStats + threadIdx.x];
    stats[threadIdx.x] = sum;
  }
  __syncthreads();
  {
    const int q = threadIdx.x / 8, b = threadIdx.x % 8;
    if (q < Queries) {
      const unsigned mask = 0xffu << ((q % 4) * 8);
      float inv = 0, score = -CUDART_INF_F;
      if (b < nb) {
        inv = rsqrtf(stats[b] / r.width + 1e-6f);
        score = stats[(q + 1) * nb + b] * inv * rsqrtf(float(r.width));
      }
      float peak = score;
      for (int d = 4; d; d /= 2) peak = fmaxf(peak, __shfl_xor_sync(mask, peak, d, 8));
      float e = expf(score - peak), total = e;
      for (int d = 4; d; d /= 2) total += __shfl_xor_sync(mask, total, d, 8);
      weights[q][b] = (e / total) * inv;
    }
  }
  __syncthreads();
  const int i0 = threadIdx.x;
  const bool has1 = i0 < (kChannels / 4 - 512);
  float4 y0[Queries]{}, y1[Queries]{};
  for (int a = 0; a < nb; ++a) {
    const float4 x0 = State4(r, a, t, i0);
    const float4 x1 = has1 ? State4(r, a, t, i0 + 512) : float4{};
#pragma unroll
    for (int j = 0; j < Queries; ++j) {
      const float w = weights[j][a];
      y0[j] = {fmaf(w, x0.x, y0[j].x), fmaf(w, x0.y, y0[j].y), fmaf(w, x0.z, y0[j].z),
               fmaf(w, x0.w, y0[j].w)};
      if (has1)
        y1[j] = {fmaf(w, x1.x, y1[j].x), fmaf(w, x1.y, y1[j].y), fmaf(w, x1.z, y1[j].z),
                 fmaf(w, x1.w, y1[j].w)};
    }
  }
  auto store = [&](int j, int i, float4 y, float inv) {
    const int dst = (j * r.tokens + t) * (kChannels / 4) + i;
    if (p.normalized) {
      const float4 w = LoadB4(p.norm_weights[j], i);
      auto* out = static_cast<__nv_bfloat162*>(p.normalized) + 2 * dst;
      out[0] = __floats2bfloat162_rn(y.x * inv * w.x, y.y * inv * w.y);
      out[1] = __floats2bfloat162_rn(y.z * inv * w.z, y.w * inv * w.w);
    } else
      reinterpret_cast<float4*>(r.y)[dst] = y;
  };
#pragma unroll
  for (int j = 0; j < Queries; ++j) {
    float c0 = __fadd_rn(0.f, __fmul_rn(y0[j].x, y0[j].x));
    float c1 = __fadd_rn(0.f, __fmul_rn(y0[j].y, y0[j].y));
    float c2 = __fadd_rn(0.f, __fmul_rn(y0[j].z, y0[j].z));
    float c3 = __fadd_rn(0.f, __fmul_rn(y0[j].w, y0[j].w));
    if (has1) {
      c0 = __fadd_rn(c0, __fmul_rn(y1[j].x, y1[j].x));
      c1 = __fadd_rn(c1, __fmul_rn(y1[j].y, y1[j].y));
      c2 = __fadd_rn(c2, __fmul_rn(y1[j].z, y1[j].z));
      c3 = __fadd_rn(c3, __fmul_rn(y1[j].w, y1[j].w));
    }
    sums[i0] = (((0.f + c0) + c1) + c2) + c3;
    __syncthreads();
    for (int d = 256; d; d /= 2) {
      if (i0 < d) sums[i0] += sums[i0 + d];
      __syncthreads();
    }
    const float inv = rsqrtf(__fadd_rn(__fmul_rn(sums[0], 1.f / kChannels), 1e-6f));
    if (!i0 && p.inv_rms_out) p.inv_rms_out[j * r.tokens + t] = inv;
    store(j, i0, y0[j], inv);
    if (has1) store(j, i0 + 512, y1[j], inv);
    __syncthreads();
  }
}

struct alignas(8) Bf16Quad {
  __nv_bfloat162 lo, hi;
};
__device__ Bf16Quad PackB4(float4 v, float inv) {
  return {__floats2bfloat162_rn(v.x * inv, v.y * inv), __floats2bfloat162_rn(v.z * inv, v.w * inv)};
}
template <int Queries, bool Emit = false>
__global__ void ResidualRows(FastResidualParams p, GatePrepOutput gate = {}) {
  __shared__ float warp_stats[8 * kMaxStats], stats[kMaxStats], weights[Queries][8],
      sums[Queries][256];
  const auto& r = p.base;
  const int t = blockIdx.x, nb = (Emit && Queries == 4) ? 2 : r.num_blocks + 1;
  // Keep both passes in source precision. An FP32 partial uses two BF16 row slots.
  extern __shared__ uint4 states[];
  constexpr int vecs = kChannels * 2 / sizeof(uint4);
  for (int b = 0; b < nb; ++b) {
    bool partial = b == nb - 1;
    int count = partial && r.partial_type == FLINT_F32 ? 2 * vecs : vecs;
    const auto* src = partial ? static_cast<const uint4*>(r.partial) + t * count
                              : static_cast<const uint4*>(r.blocks) + (b * r.tokens + t) * vecs;
    for (int i = threadIdx.x; i < count; i += blockDim.x) {
      auto dst = static_cast<unsigned>(__cvta_generic_to_shared(states + b * vecs + i));
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src + i) : "memory");
    }
  }
  asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;" ::: "memory");
  __syncthreads();
  int w = threadIdx.x / 32, ch = threadIdx.x;
  float query[Queries][kStripes];
#pragma unroll
  for (int q = 0; q < Queries; ++q) {
    const auto* src = reinterpret_cast<const float*>(Query4(p, q));
#pragma unroll
    for (int stripe = 0; stripe < kStripes; ++stripe) query[q][stripe] = src[256 * stripe + ch];
  }
  for (int block = 0; block < nb; ++block) {
    float v[Queries + 1]{};
    auto accum = [&](auto* src) {
#pragma unroll
      for (int stripe = 0; stripe < 9; ++stripe) {
        int c = 256 * stripe + ch;
        float x = float(src[c]);
        v[0] = fmaf(x, x, v[0]);
#pragma unroll
        for (int q = 0; q < Queries; ++q) {
          v[q + 1] = fmaf(x, query[q][stripe], v[q + 1]);
        }
      }
    };
    auto* row = states + block * vecs;
    if (block < nb - 1 || r.partial_type == FLINT_BF16)
      accum(reinterpret_cast<const __nv_bfloat16*>(row));
    else
      accum(reinterpret_cast<const float*>(row));
#pragma unroll
    for (int j = 0; j <= Queries; ++j) {
#pragma unroll
      for (int d = 16; d; d /= 2) v[j] += __shfl_down_sync(~0u, v[j], d);
      if (!(threadIdx.x % 32)) warp_stats[w * kMaxStats + j * nb + block] = v[j];
    }
  }
  __syncthreads();
  if (threadIdx.x < nb * (Queries + 1)) {
    float sum = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) sum += warp_stats[w * kMaxStats + threadIdx.x];
    stats[threadIdx.x] = sum;
  }
  __syncthreads();
  {
    const int q = threadIdx.x / 8, b = threadIdx.x % 8;
    if (q < Queries) {
      const unsigned mask = 0xffu << ((q % 4) * 8);
      float inv = 0, score = -CUDART_INF_F;
      if (b < nb) {
        inv = rsqrtf(stats[b] / r.width + 1e-6f);
        score = stats[(q + 1) * nb + b] * inv * rsqrtf(float(r.width));
      }
      float peak = score;
      for (int d = 4; d; d /= 2) peak = fmaxf(peak, __shfl_xor_sync(mask, peak, d, 8));
      float e = expf(score - peak), total = e;
      for (int d = 4; d; d /= 2) total += __shfl_xor_sync(mask, total, d, 8);
      weights[q][b] = (e / total) * inv;
    }
  }
  __syncthreads();
  constexpr int threads = 256, groups = 512 / threads;
  int i0 = threadIdx.x;
  float4 y[Queries][groups + 1]{};
  for (int a = 0; a < nb; ++a) {
#pragma unroll
    for (int g = 0; g <= groups; ++g) {
      int i = i0 + g * threads;
      if (i >= kChannels / 4) continue;
      const auto* row = states + a * vecs;
      auto x = a < nb - 1 || r.partial_type == FLINT_BF16 ? LoadB4(row, i)
                                                          : reinterpret_cast<const float4*>(row)[i];
#pragma unroll
      for (int j = 0; j < Queries; ++j) {
        auto& v = y[j][g];
        float w = weights[j][a];
        v = {fmaf(w, x.x, v.x), fmaf(w, x.y, v.y), fmaf(w, x.z, v.z), fmaf(w, x.w, v.w)};
      }
    }
  }
  auto store = [&](int j, int i, float4 y, float inv) {
    const int dst = (j * r.tokens + t) * (kChannels / 4) + i;
    if constexpr (Emit) {
      constexpr bool msg = Queries == 4;
      auto value = PackB4(y, inv);
      auto* out = static_cast<Bf16Quad*>(gate.rows) +
                  ((size_t(j) * r.tokens + t) * 2 + msg) * (kChannels / 4) + i;
      *out = value;
      if constexpr (Queries == 1) {
        if (gate.copies == 3) {
          out[2 * size_t(r.tokens) * (kChannels / 4)] = value;
          out[4 * size_t(r.tokens) * (kChannels / 4)] = value;
        }
      }
      if constexpr (msg) {
        if (!i) {
          gate.weights[(j * r.tokens + t) * 2] = weights[j][0];
          gate.weights[(j * r.tokens + t) * 2 + 1] = weights[j][1];
        }
      } else
        reinterpret_cast<float4*>(r.y)[dst] = y;
      return;
    }
    if (p.normalized) {
      const float4 w = LoadB4(p.norm_weights[j], i);
      static_cast<Bf16Quad*>(p.normalized)[dst] = {
          __floats2bfloat162_rn(y.x * inv * w.x, y.y * inv * w.y),
          __floats2bfloat162_rn(y.z * inv * w.z, y.w * inv * w.w)};
    } else
      reinterpret_cast<float4*>(r.y)[dst] = y;
  };
#pragma unroll
  for (int j = 0; j < Queries; ++j) {
    auto squares = [](float a, float b) { return __fmul_rn(a, a) + __fmul_rn(b, b); };
    auto root = [&](float4 a, float4 b) {
      return (((0.f + squares(a.x, b.x)) + squares(a.y, b.y)) + squares(a.z, b.z)) +
             squares(a.w, b.w);
    };
    sums[j][i0] = root(y[j][0], i0 < 64 ? y[j][2] : float4{}) + root(y[j][1], {});
  }
  __syncthreads();
  int qwarp = i0 / 32, lane = i0 % 32;
  if (qwarp < Queries) {
    const auto* v = sums[qwarp] + lane;
    float ss = ((v[0] + v[128]) + (v[64] + v[192])) + ((v[32] + v[160]) + (v[96] + v[224]));
#pragma unroll
    for (int d = 16; d; d /= 2) ss += __shfl_down_sync(~0u, ss, d);
    if (!lane) sums[qwarp][0] = rsqrtf(__fadd_rn(__fmul_rn(ss, 1.f / kChannels), 1e-6f));
  }
  __syncthreads();
#pragma unroll
  for (int j = 0; j < Queries; ++j) {
    float inv = sums[j][0];
    if (!i0 && p.inv_rms_out) p.inv_rms_out[j * r.tokens + t] = inv;
#pragma unroll
    for (int g = 0; g <= groups; ++g)
      if (i0 + g * threads < kChannels / 4) store(j, i0 + g * threads, y[j][g], inv);
  }
}

// Cross-pass rows always mix two BF16 states with four distinct queries.
__global__ void ResidualRowsCross(FastResidualParams p, GatePrepOutput gate) {
  constexpr int threads = 64, span = kChannels / 4;
  int i0 = threadIdx.x, t = blockIdx.x, lane = i0 % 8;
  uint2 state[2][9];
  __shared__ float stats[5][2][8], weights[4][2], sums[threads];
#pragma unroll
  for (int a = 0; a < 2; ++a) {
    float4 dots[5]{};
#pragma unroll
    for (int s = 0; s < 9; ++s) {
      int i = s * threads + i0;
      auto packed = static_cast<const uint2*>(a ? p.base.partial : p.base.blocks)[t * span + i];
      state[a][s] = packed;
      float4 x = UnpackB4(packed);
#pragma unroll
      for (int j = 0; j < 5; ++j) {
        auto q = j ? Query4(p, j - 1)[i] : x;
        auto& d = dots[j];
        d = {fmaf(x.x, q.x, d.x), fmaf(x.y, q.y, d.y), fmaf(x.z, q.z, d.z), fmaf(x.w, q.w, d.w)};
      }
    }
#pragma unroll
    for (int j = 0; j < 5; ++j) {
      auto d = dots[j];
#pragma unroll
      for (int k = 4; k; k /= 2) {
        d.x += __shfl_down_sync(~0u, d.x, k, 8);
        d.y += __shfl_down_sync(~0u, d.y, k, 8);
        d.z += __shfl_down_sync(~0u, d.z, k, 8);
        d.w += __shfl_down_sync(~0u, d.w, k, 8);
      }
      if (!lane) stats[j][a][i0 / 8] = (d.x + d.z) + (d.y + d.w);
    }
  }
  __syncthreads();
  if (i0 < 8) {
    int a = i0 % 2, q = i0 / 2;
    float ss = 0, dot = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      ss += stats[0][a][w];
      dot += stats[1 + q][a][w];
    }
    // Match the runtime-width division and reciprocal square root of ResidualRows.
    float inv = rsqrtf(ss / p.base.width + 1e-6f);
    float score = dot * inv * rsqrtf(float(p.base.width));
    float e = expf(score - fmaxf(score, __shfl_xor_sync(0xffu, score, 1, 2)));
    float weight = (e / (e + __shfl_xor_sync(0xffu, e, 1, 2))) * inv;
    weights[q][a] = weight;
    gate.weights[(q * p.base.tokens + t) * 2 + a] = weight;
  }
  __syncthreads();
#pragma unroll 1
  for (int q = 0; q < 4; ++q) {
    float4 y[9];
#pragma unroll
    for (int s = 0; s < 9; ++s) {
      float4 a = UnpackB4(state[0][s]), b = UnpackB4(state[1][s]);
      float wa = weights[q][0], wb = weights[q][1];
      y[s] = {fmaf(wb, b.x, fmaf(wa, a.x, 0.f)), fmaf(wb, b.y, fmaf(wa, a.y, 0.f)),
              fmaf(wb, b.z, fmaf(wa, a.z, 0.f)), fmaf(wb, b.w, fmaf(wa, a.w, 0.f))};
    }
    float inv = PrefillInvRms<threads>(y, sums);
    auto* out = static_cast<Bf16Quad*>(gate.rows) + ((q * p.base.tokens + t) * 2 + 1) * span;
#pragma unroll
    for (int s = 0; s < 9; ++s) out[s * threads + i0] = PackB4(y[s], inv);
    __syncthreads();
  }
}
template <bool Emit>
int LaunchResidualRows(FastResidualParams p, GatePrepOutput gate, cudaStream_t s) {
  int bytes = kChannels * (2 * p.base.num_blocks + (p.base.partial_type == FLINT_F32 ? 4 : 2));
  switch (p.base.queries) {
    case 1:
      ResidualRows<1, Emit><<<p.base.tokens, 256, bytes, s>>>(p, gate);
      break;
    case 2:
      ResidualRows<2, Emit><<<p.base.tokens, 256, bytes, s>>>(p, gate);
      break;
    case 3:
      ResidualRows<3, Emit><<<p.base.tokens, 256, bytes, s>>>(p, gate);
      break;
    case 4:
      if constexpr (Emit)
        ResidualRowsCross<<<p.base.tokens, 64, 0, s>>>(p, gate);
      else
        ResidualRows<4, Emit><<<p.base.tokens, 256, bytes, s>>>(p, gate);
      break;
    default:
      return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}
}  // namespace

namespace flint::loop_res_detail {
int LaunchBlockResidualPrefill(FastResidualParams p, cudaStream_t stream) {
  const auto& r = p.base;
  if (r.tokens > 32) return LaunchResidualRows<false>(p, {}, stream);
  switch (r.queries) {
    case 1:
      BlockResidualPrefill<1><<<r.tokens, 512, 0, stream>>>(p);
      break;
    case 2:
      BlockResidualPrefill<2><<<r.tokens, 512, 0, stream>>>(p);
      break;
    case 3:
      BlockResidualPrefill<3><<<r.tokens, 512, 0, stream>>>(p);
      break;
    case 4:
      BlockResidualPrefill<4><<<r.tokens, 512, 0, stream>>>(p);
      break;
    default:
      return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}
}  // namespace flint::loop_res_detail

int flint_residual_gate_prefill(FastResidualParams p, GatePrepOutput gate, void* stream) {
  const auto& r = p.base;
  if (!gate.rows || r.tokens <= 32 || r.width != kChannels || r.block_type != FLINT_BF16 ||
      !r.partial || r.num_blocks < 0 || r.num_blocks >= kStates || (r.num_blocks && !r.blocks) ||
      (r.partial_type != FLINT_F32 && r.partial_type != FLINT_BF16))
    return cudaErrorInvalidValue;
  if (gate.weights) {
    if (r.queries != 4 || r.num_blocks != 1 || r.partial_type != FLINT_BF16 || gate.copies != 1 ||
        !p.qm || !p.kv || p.cross_pass_layer < 0 || p.cross_pass_layer >= 12)
      return cudaErrorInvalidValue;
  } else if (!r.y || !r.query || (r.queries != 1 && r.queries != 3) ||
             (gate.copies != 1 && !(gate.copies == 3 && r.queries == 1)))
    return cudaErrorInvalidValue;
  return LaunchResidualRows<true>(p, gate, static_cast<cudaStream_t>(stream));
}
