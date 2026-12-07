#include <cuda_bf16.h>

#include "moe_group.cuh"

namespace {
using B = __nv_bfloat16;
// Descending bitonic sort within one warp; only the eighth score is needed.
__device__ float SortDescending(float x) {
  int lane = threadIdx.x % 32;
#pragma unroll
  for (int width = 2; width <= 32; width *= 2) {
#pragma unroll
    for (int step = width / 2; step; step /= 2) {
      float peer = __shfl_xor_sync(0xffffffff, x, step);
      bool take_max = bool(lane & width) == bool(lane & step);
      x = take_max ? fmaxf(x, peer) : fminf(x, peer);
    }
  }
  return x;
}

// Preserve the singleton GEMV reduction for closely spaced routing scores. Each lane
// accumulates every 32nd BF16 channel in FP32, then the warp reduces from high lanes down.
__device__ void RouterGemv(const B* x, const B* weights, float* logits) {
  const unsigned lane = threadIdx.x % 32, expert = blockIdx.x * 8 + threadIdx.x / 32;
  const auto* xv = reinterpret_cast<const uint4*>(x);
  const auto* wv = reinterpret_cast<const uint4*>(weights + expert * 2304);
  float sum = 0.f;
#pragma unroll
  for (int k = lane; k < 2304 / 8; k += 32) {
    uint4 a = xv[k], b = wv[k];
    const auto* ah = reinterpret_cast<const __nv_bfloat162*>(&a);
    const auto* bh = reinterpret_cast<const __nv_bfloat162*>(&b);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 fa = __bfloat1622float2(ah[j]), fb = __bfloat1622float2(bh[j]);
      sum = fmaf(fa.x, fb.x, sum);
      sum = fmaf(fa.y, fb.y, sum);
    }
  }
#pragma unroll
  for (int offset = 16; offset; offset /= 2) sum += __shfl_down_sync(0xffffffff, sum, offset);
  if (!lane) logits[expert] = sum;
}

__global__ void RouterDot(const __nv_bfloat16* x, const __nv_bfloat16* weights, float* logits,
                          int t) {
  if (t == 1) {
    RouterGemv(x, weights, logits);
    return;
  }
  // One CTA computes 16 experts by up to eight rows over 256 input channels.
  int lane = threadIdx.x % 32, warp = threadIdx.x / 32, group = lane / 4, kpair = lane % 4 * 2;
  int expert = blockIdx.x * 16, part = blockIdx.y, start = part * 256 + warp * 32;
  auto a0 = reinterpret_cast<const unsigned*>(weights + (expert + group) * 2304 + start + kpair);
  auto a1 =
      reinterpret_cast<const unsigned*>(weights + (expert + 8 + group) * 2304 + start + kpair);
  const int row_base = blockIdx.z * 8, rows = min(8, t - row_base);
  auto b = reinterpret_cast<const unsigned*>(x + size_t(row_base + min(group, rows - 1)) * 2304 +
                                             start + kpair);
  float c[4] = {};
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    int h = j * 8;
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0[h]), "r"(a1[h]), "r"(a0[h + 4]), "r"(a1[h + 4]), "r"(b[h]), "r"(b[h + 4]));
  }
  __shared__ float partial[8][8][16];
#pragma unroll
  for (int j = 0; j < 4; ++j) partial[warp][lane % 4 * 2 + j % 2][group + j / 2 * 8] = c[j];
  __syncthreads();
  if (threadIdx.x < rows * 16) {
    int row = threadIdx.x / 16, col = threadIdx.x % 16;
    float sum = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) sum += partial[w][row][col];
    logits[(size_t(part) * t + row_base + row) * 128 + expert + col] = sum;
  }
}
int LaunchRouterDot(const void* x, const void* w, float* logits, int t, void* s) {
  const dim3 grid = t == 1 ? dim3(16) : dim3(8, 9, (unsigned(t) + 7) / 8);
  RouterDot<<<grid, 256, 0, static_cast<cudaStream_t>(s)>>>(static_cast<const B*>(x),
                                                            static_cast<const B*>(w), logits, t);
  return cudaGetLastError();
}

template <bool Parts>
__global__ void Route(RouterParams p, float* output_logits = nullptr) {
  __shared__ float sigmoid[128], finalists[32];
  __shared__ int strict_count[4], tied_count[4];
  const size_t t = blockIdx.x;
  int i = threadIdx.x, lane = i % 32, warp = i / 32;
  float logit = p.logits[t * 128 + i];
  if constexpr (Parts) {
#pragma unroll
    for (int j = 1; j < 9; ++j) logit += p.logits[(size_t(j) * p.tokens + t) * 128 + i];
    if (output_logits) output_logits[t * 128 + i] = logit;
  }
  sigmoid[i] = 1.f / (1.f + expf(-logit));
  float key = sigmoid[i] + p.bias[i];
  float sorted = SortDescending(key);
  if (lane < 8) finalists[warp * 8 + lane] = sorted;
  __syncthreads();
  float cutoff = __shfl_sync(0xffffffff, SortDescending(finalists[lane]), 7);
  unsigned strict = __ballot_sync(0xffffffff, key > cutoff);
  unsigned tied = __ballot_sync(0xffffffff, key == cutoff);
  if (!lane) {
    strict_count[warp] = __popc(strict);
    tied_count[warp] = __popc(tied);
  }
  __syncthreads();
  int* ids = p.ids + t * 8;
  if (key >= cutoff) {
    unsigned lower = (1u << lane) - 1;
    int slot = __popc((key > cutoff ? strict : tied) & lower);
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      if (key == cutoff || w < warp) slot += strict_count[w];
      if (key == cutoff && w < warp) slot += tied_count[w];
    }
    if (slot < 8) ids[slot] = i;
  }
  __syncthreads();
  if (i < 8) {
    float pair[4];
    for (int j = 0; j < 4; ++j) pair[j] = sigmoid[ids[j]] + sigmoid[ids[j + 4]];
    float total = (pair[0] + pair[2]) + (pair[1] + pair[3]);
    p.weights[t * 8 + i] = sigmoid[ids[i]] / (total + 1e-20f) * 8.f;
  }
}
__global__ void GroupTokens(MoeGroupParams p) { flint::BuildMoeGroups<false>(p); }
__global__ void Swiglu(SwigluParams p) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= p.rows * p.width) return;
  int j = (i / p.width) * 2 * p.width + i % p.width;
  const B* x = static_cast<const B*>(p.gate_up);
  float g = __bfloat162float(x[j]), u = __bfloat162float(x[j + p.width]);
  static_cast<B*>(p.y)[i] = __float2bfloat16_rn((4.f * tanhf(g / 4.f)) * (1.f / (1.f + expf(-g))) *
                                                (25.f * tanhf(u * (1.f / 25.f))));
}
__global__ void Accum(AccumParams p) {
  __shared__ int slots[8];
  int t = blockIdx.x, lane = threadIdx.x;
  if (lane < 8) {
    int order = lane;
    if (p.ids) {
      const int* ids = p.ids + t * 8;
      order = 0;
      for (int j = 0; j < 8; ++j) order += ids[j] < ids[lane];
    }
    slots[order] = lane;
  }
  __syncthreads();
  for (int c = blockIdx.y * blockDim.x + lane; c < p.width; c += gridDim.y * blockDim.x) {
    float sum = 0;
    for (int order = 0; order < 8; ++order) {
      int slot = t * 8 + slots[order];
      int row = p.row_map ? p.row_map[slot] : slot;
      float x =
          __bfloat162float(static_cast<const B*>(p.expert_outputs)[size_t(row) * p.width + c]);
      sum = __fadd_rn(sum, __fmul_rn(x, p.weights[slot]));
    }
    static_cast<B*>(p.y)[size_t(t) * p.width + c] = __float2bfloat16_rn(sum);
  }
}
}  // namespace
int flint_moe_group_tokens(MoeGroupParams p, void* s) {
  if (p.tokens <= 0 || p.tile_rows <= 0) return cudaErrorInvalidValue;
  GroupTokens<<<1, 128, 0, static_cast<cudaStream_t>(s)>>>(p);
  return cudaGetLastError();
}
int flint_moe_router_top8(RouterParams p, void* s) {
  Route<false><<<p.tokens, 128, 0, static_cast<cudaStream_t>(s)>>>(p);
  return cudaGetLastError();
}
int flint_softcapped_swiglu(SwigluParams p, void* s) {
  Swiglu<<<(p.rows * p.width + 255) / 256, 256, 0, static_cast<cudaStream_t>(s)>>>(p);
  return cudaGetLastError();
}
int flint_moe_weighted_accum(AccumParams p, void* s) {
  Accum<<<dim3(p.tokens, (p.width + 255) / 256), 256, 0, static_cast<cudaStream_t>(s)>>>(p);
  return cudaGetLastError();
}

int flint_moe_small_router(const void* x, const void* w, float* parts, RouterParams p,
                           float* output_logits, void* s) {
  if (p.tokens < 1) return cudaErrorInvalidValue;
  float* dot = p.tokens == 1 && output_logits ? output_logits : parts;
  if (auto error = LaunchRouterDot(x, w, dot, p.tokens, s); error != cudaSuccess) return error;
  p.logits = dot;
  if (p.tokens == 1) return flint_moe_router_top8(p, s);
  Route<true><<<p.tokens, 128, 0, static_cast<cudaStream_t>(s)>>>(p, output_logits);
  return cudaGetLastError();
}
