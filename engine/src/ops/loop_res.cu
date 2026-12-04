#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include "loop_res_ops.h"
#include "row_reduction.cuh"

namespace {
__device__ float Read(const void* x, int i, FlintType type) {
  if (type == FLINT_F32) return static_cast<const float*>(x)[i];
  if (type == FLINT_F16) return __half2float(static_cast<const __half*>(x)[i]);
  return __bfloat162float(static_cast<const __nv_bfloat16*>(x)[i]);
}
__device__ void Write(void* y, int i, float v, FlintType type) {
  if (type == FLINT_F32)
    static_cast<float*>(y)[i] = v;
  else if (type == FLINT_F16)
    static_cast<__half*>(y)[i] = __float2half_rn(v);
  else
    static_cast<__nv_bfloat16*>(y)[i] = __float2bfloat16_rn(v);
}

__device__ float State(ResidualParams p, int b, int t, int i) {
  if (b == p.num_blocks) return Read(p.partial, t * p.width + i, p.partial_type);
  return Read(p.blocks, (b * p.tokens + t) * p.width + i, p.block_type);
}
constexpr int kStates = 8;
constexpr int kWarps = 8;

template <int Queries>
__global__ void BlockResidual(ResidualParams p, int query_major) {
  const int t = blockIdx.x, lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const int nb = p.num_blocks + 1;
  // Row zero accumulates squared norms. Each subsequent row holds one query's dots.
  float sums[Queries + 1][kStates] = {};
  for (int c = threadIdx.x; c < p.width; c += blockDim.x) {
    float query[Queries];
#pragma unroll
    for (int q = 0; q < Queries; ++q) query[q] = p.query[q * p.width + c];
#pragma unroll
    for (int b = 0; b < kStates; ++b) {
      if (b < nb) {
        float x = State(p, b, t, c);
        sums[0][b] = fmaf(x, x, sums[0][b]);
#pragma unroll
        for (int q = 0; q < Queries; ++q) sums[q + 1][b] = fmaf(x, query[q], sums[q + 1][b]);
      }
    }
  }

  __shared__ float partials[Queries + 1][kWarps][kStates];
#pragma unroll
  for (int b = 0; b < kStates; ++b) {
    if (b < nb) {
#pragma unroll
      for (int r = 0; r <= Queries; ++r) {
        float v = sums[r][b];
#pragma unroll
        for (int d = 16; d; d /= 2) v += __shfl_down_sync(0xffffffff, v, d);
        if (lane == 0) partials[r][warp][b] = v;
      }
    }
  }
  __syncthreads();

  __shared__ float weights[Queries][kStates];
  // Each eight-lane group forms a complete softmax, including masked states.
  if (threadIdx.x < Queries * kStates) {
    int q = threadIdx.x / kStates, b = lane % kStates;
    unsigned mask = 0xffu << (lane - b);
    float inv = 0.f, score = -CUDART_INF_F;
    if (b < nb) {
      float ss = 0.f, dot = 0.f;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) {
        ss += partials[0][w][b];
        dot += partials[q + 1][w][b];
      }
      inv = rsqrtf(ss / p.width + 1e-6f);
      score = dot * inv * rsqrtf(float(p.width));
    }
    float peak = score;
    for (int d = kStates / 2; d; d /= 2)
      peak = fmaxf(peak, __shfl_xor_sync(mask, peak, d, kStates));
    float e = expf(score - peak), total = e;
    for (int d = kStates / 2; d; d /= 2) total += __shfl_xor_sync(mask, total, d, kStates);
    weights[q][b] = (e / total) * inv;
  }
  __syncthreads();

  for (int c = threadIdx.x; c < p.width; c += blockDim.x) {
    float out[Queries] = {};
    for (int b = 0; b < nb; ++b) {
      float x = State(p, b, t, c);
#pragma unroll
      for (int q = 0; q < Queries; ++q) out[q] = fmaf(weights[q][b], x, out[q]);
    }
#pragma unroll
    for (int q = 0; q < Queries; ++q) {
      int row = query_major ? q * p.tokens + t : t * Queries + q;
      p.y[row * p.width + c] = out[q];
    }
  }
}

__global__ void NormStates(ResidualParams p, float* states) {
  __shared__ float buf[512];
  int b = blockIdx.x % (p.num_blocks + 1), t = blockIdx.x / (p.num_blocks + 1);
  auto value = [&](int i) { return State(p, b, t, i); };
  float inv = flint::row::InvRms(p.width, value, buf);
  for (int i = threadIdx.x; i < p.width; i += blockDim.x)
    states[blockIdx.x * p.width + i] = value(i) * inv;
}
__global__ void Softmax(float* scores, int states, float scale) {
  int lane = threadIdx.x;
  scores += blockIdx.x * states;
  float v = lane < states ? scores[lane] * scale : -CUDART_INF_F;
  float peak = v;
  for (int d = 4; d; d /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xff, peak, d, 8));
  float e = expf(v - peak), sum = e;
  for (int d = 4; d; d /= 2) sum += __shfl_xor_sync(0xff, sum, d, 8);
  if (lane < states) scores[lane] = e / sum;
}

__global__ void Prep(PrepParams p) {
  __shared__ float buf[512];
  int t = blockIdx.x / 2;
  const float* src = (blockIdx.x % 2 ? p.message : p.x) + t * p.width;
  float inv = flint::row::InvRms(p.width, [&](int i) { return src[i]; }, buf);
  for (int i = threadIdx.x; i < p.width; i += blockDim.x)
    Write(p.y, blockIdx.x * p.width + i, src[i] * inv, FLINT_BF16);
}
// BlockResidualApply has already reduced each FP32 mixture with the same RMS tree as Prep.
__global__ void PrepWithInv(PrepParams p, const float* x_inv, const float* msg_inv) {
  int t = blockIdx.x / 2;
  bool message = blockIdx.x % 2;
  float inv = (message ? msg_inv : x_inv)[t];
  auto* src = reinterpret_cast<const float4*>((message ? p.message : p.x) + t * p.width);
  auto* dst = static_cast<__nv_bfloat162*>(p.y) + blockIdx.x * (p.width / 2);
  for (int i = threadIdx.x; i < p.width / 4; i += blockDim.x) {
    float4 v = src[i];
    dst[i * 2] = __floats2bfloat162_rn(v.x * inv, v.y * inv);
    dst[i * 2 + 1] = __floats2bfloat162_rn(v.z * inv, v.w * inv);
  }
}
__global__ void Mix(MixParams p) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < p.count)
    p.y[i] = __fadd_rn(__fmul_rn(1.f - tanhf(p.forget[i]), p.x[i]),
                       __fmul_rn(tanhf(p.gain[i]), p.message[i]));
}
__global__ void Merge(MergeParams p) {
  int row = blockIdx.x;
  const float* src = (row == 1 || row == 2 ? p.kv : p.qm) + (2 * p.layer + (row >= 2)) * p.width;
  for (int i = threadIdx.x; i < p.width; i += blockDim.x) p.y[row * p.width + i] = src[i];
}
}  // namespace
int flint_message_gate_prep(PrepParams p, void* s) {
  Prep<<<p.tokens * 2, flint::row::Threads(p.width), 0, static_cast<cudaStream_t>(s)>>>(p);
  return cudaGetLastError();
}
int flint_message_gate_prep_with_inv(PrepParams p, const float* x_inv, const float* msg_inv,
                                     void* s) {
  PrepWithInv<<<p.tokens * 2, 256, 0, static_cast<cudaStream_t>(s)>>>(p, x_inv, msg_inv);
  return cudaGetLastError();
}
int flint_message_gate_mix(MixParams p, void* s) {
  Mix<<<(p.count + 255) / 256, 256, 0, static_cast<cudaStream_t>(s)>>>(p);
  return cudaGetLastError();
}
int flint_merge_cross_pass_queries(MergeParams p, void* s) {
  if (p.layer < 0 || p.layer >= 12) return cudaErrorInvalidValue;
  Merge<<<4, 256, 0, static_cast<cudaStream_t>(s)>>>(p);
  return cudaGetLastError();
}

int flint_block_residual_fused(ResidualParams p, int query_major, void* s) {
  if (p.num_blocks < 0 || p.num_blocks >= kStates || p.width <= 0 || p.tokens <= 0)
    return cudaErrorInvalidValue;
  auto stream = static_cast<cudaStream_t>(s);
  switch (p.queries) {
    case 1:
      BlockResidual<1><<<p.tokens, kWarps * 32, 0, stream>>>(p, query_major);
      break;
    case 2:
      BlockResidual<2><<<p.tokens, kWarps * 32, 0, stream>>>(p, query_major);
      break;
    case 3:
      BlockResidual<3><<<p.tokens, kWarps * 32, 0, stream>>>(p, query_major);
      break;
    case 4:
      BlockResidual<4><<<p.tokens, kWarps * 32, 0, stream>>>(p, query_major);
      break;
    default:
      return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}

int flint_residual_norm_states(ResidualParams p, float* states, void* s) {
  NormStates<<<p.tokens*(p.num_blocks + 1), flint::row::Threads(p.width), 0,
               static_cast<cudaStream_t>(s)>>>(p, states);
  return cudaGetLastError();
}
int flint_residual_softmax(float* scores, int rows, int states, float scale, void* s) {
  if (states > 8) return cudaErrorInvalidValue;
  Softmax<<<rows, 8, 0, static_cast<cudaStream_t>(s)>>>(scores, states, scale);
  return cudaGetLastError();
}

namespace {
// One squared norm per state, followed by one dot-product row per query.
constexpr int kMaxStats = 5 * kStates;
constexpr int kChannels = 2304;
constexpr int kStripeQuads = kWarps * 32 / 4;
constexpr int kStripes = kChannels / (kWarps * 32);
constexpr int kWarpQuads = kStripes * 8;
constexpr int ResidualSplits(int t) { return t > 16 ? 1 : t <= 3 ? 16 : 8; }
constexpr int kApplySplits = 8;
constexpr int kNormQuads = 64;

// Stats and mixed each occupy a multiple of 16 bytes for every token count.
constexpr int StatsCount(int tokens) { return tokens * 8 * kMaxStats; }
constexpr int MixedQuads(int tokens) { return 3 * tokens * (kChannels / 4); }
__device__ float4 UnpackB4(uint2 v) {
  auto lo =
      __bfloat1622float2(__nv_bfloat162_raw{(unsigned short)v.x, (unsigned short)(v.x >> 16)});
  auto hi =
      __bfloat1622float2(__nv_bfloat162_raw{(unsigned short)v.y, (unsigned short)(v.y >> 16)});
  return {lo.x, lo.y, hi.x, hi.y};
}
__device__ float4 LoadB4(const void* ptr, int i) {
  return UnpackB4(static_cast<const uint2*>(ptr)[i]);
}
__device__ float4 State4(const ResidualParams& r, int b, int row, int i) {
  int offset = row * (r.width / 4) + i;
  if (b < r.num_blocks) return LoadB4(r.blocks, b * r.tokens * (r.width / 4) + offset);
  if (r.partial_type == FLINT_F32) return static_cast<const float4*>(r.partial)[offset];
  return LoadB4(r.partial, offset);
}
__device__ const float4* Query4(const FastResidualParams& p, int q) {
  if (p.base.query) return reinterpret_cast<const float4*>(p.base.query + q * p.base.width);
  const float* src = q == 1 || q == 2 ? p.kv : p.qm;
  return reinterpret_cast<const float4*>(src + (2 * p.cross_pass_layer + (q >= 2)) * p.base.width);
}
// An eight-lane group owns one statistic for one of the original eight
// channel warps. Each lane accumulates four adjacent columns independently,
// preserving the old FMA chains and warp tree for the scores and diagonal.
template <bool Prefill>
__device__ void ResidualStats(const FastResidualParams& p, int t, float* stats) {
  const int nb = p.base.num_blocks + 1, count = nb * (1 + p.base.queries);
  int lane = threadIdx.x % 8;
  int first = Prefill ? 0 : blockIdx.x % 8;
  int partitions = Prefill ? 1 : gridDim.x / 8;
  int partition = Prefill ? 0 : blockIdx.x / 8;
  __shared__ float4 tile[Prefill ? 1 : (kStates + 4) * kWarpQuads];
  if constexpr (!Prefill) {
    for (int i = threadIdx.x; i < (nb + p.base.queries) * kWarpQuads; i += blockDim.x) {
      int col = i % kWarpQuads, row = i / kWarpQuads,
          c = (col / 8) * kStripeQuads + first * 8 + col % 8;
      tile[i] = row < nb ? State4(p.base, row, t, c) : Query4(p, row - nb)[c];
    }
    __syncthreads();
  }
  for (int task = threadIdx.x / 8; task < (Prefill ? 8 : 1) * count; task += blockDim.x / 8) {
    int warp = first + task / count, stat = task % count;
    if (stat % partitions != partition) continue;
    const int a = stat % nb, row = stat / nb;
    float4 v{};
#pragma unroll
    for (int i = 0; i < kStripes; ++i) {
      int c = i * kStripeQuads + warp * 8 + lane;
      float4 x, y;
      if constexpr (Prefill) {
        x = State4(p.base, a, t, c);
        y = row ? Query4(p, row - 1)[c] : x;
      } else {
        x = tile[a * kWarpQuads + i * 8 + lane];
        y = row ? tile[(nb + row - 1) * kWarpQuads + i * 8 + lane] : x;
      }
      v = {fmaf(x.x, y.x, v.x), fmaf(x.y, y.y, v.y), fmaf(x.z, y.z, v.z), fmaf(x.w, y.w, v.w)};
    }
    unsigned mask = 0xffu << ((threadIdx.x % 32) - lane);
    for (int d = 4; d; d /= 2) {
      v.x += __shfl_down_sync(mask, v.x, d, 8);
      v.y += __shfl_down_sync(mask, v.y, d, 8);
      v.z += __shfl_down_sync(mask, v.z, d, 8);
      v.w += __shfl_down_sync(mask, v.w, d, 8);
    }
    if (!lane) stats[warp * kMaxStats + stat] = (v.x + v.z) + (v.y + v.w);
  }
}
__global__ void BlockResidualStats(FastResidualParams p, float* stats, int* done) {
  if (done && blockIdx.x == 0 && threadIdx.x < p.base.queries)
    done[threadIdx.x * p.base.tokens + blockIdx.y] = 0;
  ResidualStats<false>(p, blockIdx.y, stats + blockIdx.y * 8 * kMaxStats);
}
template <bool Prefill>
__global__ void BlockResidualApply(FastResidualParams p, const float* partials) {
  __shared__ float stats[kMaxStats], weights[4][8];
  const auto& r = p.base;
  int t = Prefill ? blockIdx.x : blockIdx.y;
  int span = r.width / 4, nb = r.num_blocks + 1;
  if constexpr (Prefill) {
    __shared__ float warp_stats[8 * kMaxStats];
    ResidualStats<true>(p, t, warp_stats);
    __syncthreads();
    partials = warp_stats;
  } else
    partials += t * 8 * kMaxStats;
  if (threadIdx.x < nb * (r.queries + 1)) {
    float sum = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) sum += partials[w * kMaxStats + threadIdx.x];
    stats[threadIdx.x] = sum;
  }
  __syncthreads();
  int q = threadIdx.x / 8, b = threadIdx.x % 8;
  if (q < r.queries) {
    unsigned mask = 0xffu << ((q % 4) * 8);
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
  __syncthreads();
  // Each apply CTA owns an entire row. Keeping the FP32 mixture in shared
  // memory lets it use the reference RMS tree, including the rounded mixture.
  __shared__ float4 mixed[kChannels / 4];
  __shared__ float sums[512];
  int first_query = Prefill ? 0 : blockIdx.x;
  int end_query = Prefill ? r.queries : first_query + 1;
  for (int j = first_query; j < end_query; ++j) {
    auto store = [&](int i, float4 y, float inv) {
      int dst = (j * r.tokens + t) * (r.width / 4) + i;
      if (p.normalized) {
        float4 w = LoadB4(p.norm_weights[j], i);
        auto* out = static_cast<__nv_bfloat162*>(p.normalized) + 2 * dst;
        out[0] = __floats2bfloat162_rn(y.x * inv * w.x, y.y * inv * w.y);
        out[1] = __floats2bfloat162_rn(y.z * inv * w.z, y.w * inv * w.w);
      } else
        reinterpret_cast<float4*>(r.y)[dst] = y;
    };
    for (int i = threadIdx.x; i < span; i += blockDim.x) {
      float4 y{};
      for (int a = 0; a < nb; ++a) {
        float4 x = State4(r, a, t, i);
        float w = weights[j][a];
        y = {fmaf(w, x.x, y.x), fmaf(w, x.y, y.y), fmaf(w, x.z, y.z), fmaf(w, x.w, y.w)};
      }
      mixed[i] = y;
    }
    {
      __syncthreads();
      float inv = flint::row::InvRms(
          r.width, [&](int c) { return reinterpret_cast<const float*>(mixed)[c]; }, sums);
      if (!threadIdx.x && p.inv_rms_out) p.inv_rms_out[j * r.tokens + t] = inv;
      for (int i = threadIdx.x; i < span; i += blockDim.x) store(i, mixed[i], inv);
      __syncthreads();
    }
  }
}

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

__global__ void MixNorm(MixParams p, const void* norm_weight, void* norm_out) {
  __shared__ float sums[512];
  const int t = blockIdx.x, i0 = threadIdx.x;
  const bool has1 = i0 < (kChannels / 4 - 512);
  auto mix4 = [&](int idx) -> float4 {
    const float4 xv = reinterpret_cast<const float4*>(p.x)[idx];
    const float4 mv = reinterpret_cast<const float4*>(p.message)[idx];
    const float4 fv = reinterpret_cast<const float4*>(p.forget)[idx];
    const float4 gv = reinterpret_cast<const float4*>(p.gain)[idx];
    return {
        __fadd_rn(__fmul_rn(1.f - tanhf(fv.x), xv.x), __fmul_rn(tanhf(gv.x), mv.x)),
        __fadd_rn(__fmul_rn(1.f - tanhf(fv.y), xv.y), __fmul_rn(tanhf(gv.y), mv.y)),
        __fadd_rn(__fmul_rn(1.f - tanhf(fv.z), xv.z), __fmul_rn(tanhf(gv.z), mv.z)),
        __fadd_rn(__fmul_rn(1.f - tanhf(fv.w), xv.w), __fmul_rn(tanhf(gv.w), mv.w)),
    };
  };
  const int row = t * (kChannels / 4);
  const float4 y0 = mix4(row + i0);
  const float4 y1 = has1 ? mix4(row + i0 + 512) : float4{};
  float c0 = __fadd_rn(0.f, __fmul_rn(y0.x, y0.x));
  float c1 = __fadd_rn(0.f, __fmul_rn(y0.y, y0.y));
  float c2 = __fadd_rn(0.f, __fmul_rn(y0.z, y0.z));
  float c3 = __fadd_rn(0.f, __fmul_rn(y0.w, y0.w));
  if (has1) {
    c0 = __fadd_rn(c0, __fmul_rn(y1.x, y1.x));
    c1 = __fadd_rn(c1, __fmul_rn(y1.y, y1.y));
    c2 = __fadd_rn(c2, __fmul_rn(y1.z, y1.z));
    c3 = __fadd_rn(c3, __fmul_rn(y1.w, y1.w));
  }
  sums[i0] = (((0.f + c0) + c1) + c2) + c3;
  __syncthreads();
  for (int d = 256; d; d /= 2) {
    if (i0 < d) sums[i0] += sums[i0 + d];
    __syncthreads();
  }
  const float inv = rsqrtf(__fadd_rn(__fmul_rn(sums[0], 1.f / kChannels), 1e-6f));
  auto store = [&](int i, float4 y) {
    const float4 w = LoadB4(norm_weight, i);
    auto* out = static_cast<__nv_bfloat162*>(norm_out) + 2 * (row + i);
    out[0] = __floats2bfloat162_rn(y.x * inv * w.x, y.y * inv * w.y);
    out[1] = __floats2bfloat162_rn(y.z * inv * w.z, y.w * inv * w.w);
  };
  store(i0, y0);
  if (has1) store(i0 + 512, y1);
}

// Preserve the 512-lane RMS tree while each thread processes several float4 groups.
template <int threads>
__device__ float PrefillInvRms(const float4 (&values)[512 / threads + 1], float* sums) {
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
// A warp projects 16 tokens onto eight forget/gain channel pairs.
__device__ void CtlMma(float (&acc)[4], uint4 a, uint2 b) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
      : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
      : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
}
__device__ __forceinline__ float FastTanh(float x) {
  float y;
  asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__global__ void PrefillCtlUpMix(const unsigned* z, const unsigned* forget, const unsigned* gain,
                                const float4* x, const void* block, const void* hidden,
                                const float2* weights, float4* mix, int tokens) {
  __shared__ unsigned inputs[16][32];
  __shared__ float2 gates[16][64];
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const int panel = blockIdx.x * 64;
  const int offset = (panel + warp * 8 + lane / 4) * 32 + lane % 4;
  uint2 wf[4], wg[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    wf[k] = {forget[offset + 8 * k], forget[offset + 8 * k + 4]};
    wg[k] = {gain[offset + 8 * k], gain[offset + 8 * k + 4]};
  }
  for (int first = blockIdx.y * 64; first < min(int(blockIdx.y + 1) * 64, tokens); first += 16) {
#pragma unroll
    for (int h = 0; h < 16; h += 8)
      inputs[warp + h][lane] = z[min(first + warp + h, tokens - 1) * 32 + lane];
    __syncthreads();
    float f[4]{}, g[4]{};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      int r = lane / 4, c = lane % 4 + 8 * k;
      uint4 a{inputs[r][c], inputs[r + 8][c], inputs[r][c + 4], inputs[r + 8][c + 4]};
      CtlMma(f, a, wf[k]);
      CtlMma(g, a, wg[k]);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j)
      gates[lane / 4 + j / 2 * 8][warp * 8 + lane % 4 * 2 + j % 2] = {f[j], g[j]};
    __syncthreads();
    int r = threadIdx.x / 16, c = (threadIdx.x % 16) * 4, row = first + r;
    if (row < tokens) {
      int i = (row * kChannels + panel + c) / 4;
      float2 w = weights[row];
      float4 a = LoadB4(block, i), b = LoadB4(hidden, i), v = x[i];
      auto apply = [&](int j, float xv, float carry, float partial) {
        float m = fmaf(w.y, partial, fmaf(w.x, carry, 0.f));
        auto fg = gates[r][c + j];
        return __fadd_rn(__fmul_rn(1.f - FastTanh(fg.x), xv), __fmul_rn(FastTanh(fg.y), m));
      };
      mix[i] = {apply(0, v.x, a.x, b.x), apply(1, v.y, a.y, b.y), apply(2, v.z, a.z, b.z),
                apply(3, v.w, a.w, b.w)};
    }
    __syncthreads();
  }
}
__global__ void PrefillScaleNorm(const float4* input, const void* norm_weight, void* norm_out) {
  __shared__ float sums[128];
  const int t = blockIdx.x, i0 = threadIdx.x;
  constexpr int threads = 128, groups = 512 / threads;
  int row = t * kChannels / 4;
  float4 mix[groups + 1];
#pragma unroll
  for (int g = 0; g <= groups; ++g)
    if (i0 + g * threads < kChannels / 4) mix[g] = input[row + i0 + g * threads];
  float inv = PrefillInvRms<threads>(mix, sums);
  auto store = [&](int i, float4 y) {
    const float4 w = LoadB4(norm_weight, i);
    auto* out = static_cast<__nv_bfloat162*>(norm_out) + 2 * (row + i);
    out[0] = __floats2bfloat162_rn(y.x * inv * w.x, y.y * inv * w.y);
    out[1] = __floats2bfloat162_rn(y.z * inv * w.z, y.w * inv * w.w);
  };
#pragma unroll
  for (int g = 0; g <= groups; ++g)
    if (i0 + g * threads < kChannels / 4) store(i0 + g * threads, mix[g]);
}

__device__ float SplitInvRms(const volatile float* partial_ss) {
  float ss = partial_ss[threadIdx.x % 32];
  for (int d = 16; d; d /= 2) ss += __shfl_down_sync(0xffffffff, ss, d);
  ss = __shfl_sync(0xffffffff, ss, 0);
  return rsqrtf(__fadd_rn(__fmul_rn(ss, 1.f / kChannels), 1e-6f));
}

__device__ int ResidualQuad(int split, int lane) { return 4 * split + lane % 4 + 32 * (lane / 4); }

__device__ float MixSlice(const FastResidualParams& p, const float* stats, int q, int t, int i,
                          float4 (&y)[3]) {
  const auto& r = p.base;
  int nb = r.num_blocks + 1, lane = threadIdx.x % 32;
  float weight = 0;
  if (lane < 8) {
    float inv = 0, score = -CUDART_INF_F;
    if (lane < nb) {
      const float* src = stats + t * 8 * kMaxStats + lane;
      float ss = 0, dot = 0;
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        ss += src[w * kMaxStats];
        dot += src[w * kMaxStats + (q + 1) * nb];
      }
      inv = rsqrtf(ss / r.width + 1e-6f);
      score = dot * inv * rsqrtf(float(r.width));
    }
    float peak = score;
    for (int d = 4; d; d /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xff, peak, d, 8));
    float e = expf(score - peak), total = e;
    for (int d = 4; d; d /= 2) total += __shfl_xor_sync(0xff, total, d, 8);
    weight = (e / total) * inv;
  }
  bool tail = i < kChannels / 4 - 512;
  for (int a = 0; a < nb; ++a) {
    float w = __shfl_sync(0xffffffff, weight, a);
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      if (j == 2 && !tail) break;
      float4 x = State4(r, a, t, i + 256 * j);
      y[j] = {fmaf(w, x.x, y[j].x), fmaf(w, x.y, y[j].y), fmaf(w, x.z, y[j].z),
              fmaf(w, x.w, y[j].w)};
    }
  }
  auto squares = [](float a, float b) { return __fmul_rn(a, a) + __fmul_rn(b, b); };
  auto sum = [&](float4 x, float4 z) {
    return ((squares(x.x, z.x) + squares(x.y, z.y)) + squares(x.z, z.z)) + squares(x.w, z.w);
  };
  float ss = sum(y[0], y[2]) + sum(y[1], {});
  for (int d = 16; d >= 4; d /= 2) ss += __shfl_down_sync(0xffffffff, ss, d);
  return ss;
}

__device__ void StoreNormalized(const FastResidualParams& p, int q, int row, int i, float4 y,
                                float inv) {
  float4 w = LoadB4(p.norm_weights[q], i);
  struct alignas(8) B4 {
    __nv_bfloat162 lo, hi;
  };
  static_cast<B4*>(p.normalized)[row * (kChannels / 4) + i] = {
      __floats2bfloat162_rn(y.x * inv * w.x, y.y * inv * w.y),
      __floats2bfloat162_rn(y.z * inv * w.z, y.w * inv * w.w)};
}

// Partition the reference 512-thread RMS tree by four adjacent lanes of
// each warp. Each CTA reduces its columns to four of the final 32 roots.
__global__ void BlockResidualApplySplit(const __grid_constant__ FastResidualParams p,
                                        const float* stats, float* partial_ss, int* done,
                                        float4* mixed) {
  const auto& r = p.base;
  int s = blockIdx.x, q = blockIdx.y, t = blockIdx.z, lane = threadIdx.x;
  int row = q * r.tokens + t;
  int i = ResidualQuad(s, lane), col = 4 * s + lane % 4;
  float4 y[3]{};
  float ss = MixSlice(p, stats, q, t, i, y);
  auto* out = (p.normalized ? mixed : reinterpret_cast<float4*>(r.y)) + row * (kChannels / 4) + i;
  out[0] = y[0];
  out[256] = y[1];
  if (i < kChannels / 4 - 512) out[512] = y[2];
  volatile float* parts = partial_ss + row * 32;
  if (lane < 4) {
    parts[col] = ss;
    if (!p.normalized) __threadfence();
  }
  if (!p.normalized) {
    __syncwarp();
    int ticket = lane == 0 ? atomicAdd(done + row, 1) : 0;
    if (__shfl_sync(0xffffffff, ticket, 0) == kApplySplits - 1) {
      float inv = SplitInvRms(parts);
      if (lane == 0) p.inv_rms_out[row] = inv;
    }
  }
}

// The eight CTAs share statistics for one token. After the cluster barrier,
// one CTA per query owns the full mixture and its exact RMS tree.
__global__ void __cluster_dims__(8, 1, 1)
    BlockResidualCluster(const __grid_constant__ FastResidualParams p, float* stats) {
  int t = blockIdx.y, query = blockIdx.x, lane = threadIdx.x % 32;
  ResidualStats<false>(p, t, stats + t * 8 * kMaxStats);
  cooperative_groups::this_cluster().sync();
  if (query >= p.base.queries) return;

  int split = threadIdx.x / 32, i = ResidualQuad(split, lane), row = query * p.base.tokens + t;
  float4 y[3]{};
  float ss = MixSlice(p, stats, query, t, i, y);
  __shared__ float roots[32];
  if (lane < 4) roots[4 * split + lane] = ss;
  if (!p.normalized) {
    auto* out = reinterpret_cast<float4*>(p.base.y) + row * (kChannels / 4) + i;
    out[0] = y[0];
    out[256] = y[1];
    if (i < kChannels / 4 - 512) out[512] = y[2];
  }
  __syncthreads();
  float inv = SplitInvRms(roots);
  if (!threadIdx.x && p.inv_rms_out) p.inv_rms_out[row] = inv;
  if (p.normalized) {
#pragma unroll
    for (int j = 0; j < 3; ++j)
      if (i + 256 * j < kChannels / 4) StoreNormalized(p, query, row, i + 256 * j, y[j], inv);
  }
}
__global__ void BlockResidualNorm(const __grid_constant__ FastResidualParams p,
                                  const float* partial_ss, const float4* mixed) {
  int q = blockIdx.y, row = q * p.base.tokens + blockIdx.z;
  int i = blockIdx.x * kNormQuads + threadIdx.x;
  int dst = row * (kChannels / 4) + i;
  float inv = SplitInvRms(partial_ss + row * 32);
  if (!blockIdx.x && !threadIdx.x && p.inv_rms_out) p.inv_rms_out[row] = inv;
  StoreNormalized(p, q, row, i, mixed[dst], inv);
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
int flint_message_gate_mix_norm(MixParams p, const void* norm_weight, void* norm_out, int tokens,
                                int width, void* s) {
  if (width != kChannels || tokens <= 0 || !norm_weight || !norm_out) return cudaErrorInvalidValue;
  MixNorm<<<tokens, 512, 0, static_cast<cudaStream_t>(s)>>>(p, norm_weight, norm_out);
  return cudaGetLastError();
}

size_t flint_block_residual_scratch_bytes(int tokens) {
  if (tokens < 1 || tokens > 16) return 0;
  size_t bytes = StatsCount(tokens) * sizeof(float);
  if (tokens == 1 || tokens == 8) return bytes;
  return bytes + MixedQuads(tokens) * sizeof(float4) +
         4 * tokens * (32 * sizeof(float) + sizeof(int));
}
int flint_block_residual_fast(FastResidualParams p, void* scratch, void* s) {
  const auto& r = p.base;
  if (r.width != kChannels || r.tokens < 1 || r.num_blocks < 0 || r.num_blocks >= 8 ||
      r.queries < 1 || r.queries > (p.normalized ? 3 : 4) || r.block_type != FLINT_BF16 ||
      (r.partial_type != FLINT_F32 && r.partial_type != FLINT_BF16) ||
      (!r.query && (!p.qm || !p.kv || p.cross_pass_layer < 0 || p.cross_pass_layer >= 12)))
    return cudaErrorInvalidValue;
  if (!r.partial || (r.num_blocks && !r.blocks)) return cudaErrorInvalidValue;
  if (p.normalized) {
    for (int q = 0; q < r.queries; ++q)
      if (!p.norm_weights[q]) return cudaErrorInvalidValue;
  } else if (!r.y || !p.inv_rms_out)
    return cudaErrorInvalidValue;
  auto stream = static_cast<cudaStream_t>(s);
  if (r.tokens > 16) {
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
  } else {
    if (!scratch) return cudaErrorInvalidValue;
    dim3 grid(ResidualSplits(r.tokens), r.tokens);
    auto* parts = static_cast<float*>(scratch);
    if (r.tokens == 1) {
      BlockResidualStats<<<grid, 128, 0, stream>>>(p, parts, nullptr);
      if (auto err = cudaGetLastError()) return err;
      BlockResidualApply<false><<<dim3(r.queries, r.tokens), 512, 0, stream>>>(p, parts);
    } else if (r.tokens == 8) {
      BlockResidualCluster<<<dim3(8, r.tokens), 256, 0, stream>>>(p, parts);
    } else {
      auto* mixed = reinterpret_cast<float4*>(parts + StatsCount(r.tokens));
      auto* partial_ss = reinterpret_cast<float*>(mixed + MixedQuads(r.tokens));
      auto* done = reinterpret_cast<int*>(partial_ss + 4 * r.tokens * 32);
      BlockResidualStats<<<grid, 128, 0, stream>>>(p, parts, p.normalized ? nullptr : done);
      if (auto err = cudaGetLastError()) return err;
      dim3 splits(kApplySplits, r.queries, r.tokens);
      BlockResidualApplySplit<<<splits, 32, 0, stream>>>(p, parts, partial_ss, done, mixed);
      if (p.normalized) {
        if (auto err = cudaGetLastError()) return err;
        dim3 norm(kChannels / (4 * kNormQuads), r.queries, r.tokens);
        BlockResidualNorm<<<norm, kNormQuads, 0, stream>>>(p, partial_ss, mixed);
      }
    }
  }
  return cudaGetLastError();
}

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

int flint_prefill_ctl_up_mix(const void* z, const void* forget, const void* gain, const float* x,
                             const void* block, const void* hidden, const float* weights,
                             float* mix, const void* norm, void* out, int tokens, void* stream) {
  auto s = static_cast<cudaStream_t>(stream);
  PrefillCtlUpMix<<<dim3(kChannels / 64, (tokens + 63) / 64), 256, 0, s>>>(
      static_cast<const unsigned*>(z), static_cast<const unsigned*>(forget),
      static_cast<const unsigned*>(gain), reinterpret_cast<const float4*>(x), block, hidden,
      reinterpret_cast<const float2*>(weights), reinterpret_cast<float4*>(mix), tokens);
  if (auto err = cudaGetLastError()) return err;
  PrefillScaleNorm<<<tokens, 128, 0, s>>>(reinterpret_cast<const float4*>(mix), norm, out);
  return cudaGetLastError();
}
