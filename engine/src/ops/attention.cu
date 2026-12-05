#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <math_constants.h>

#include <algorithm>
#include <type_traits>

#include "attention_ops.h"
#include "dense_prepare.cuh"
#include "row_reduction.cuh"

namespace {
using B = __nv_bfloat16;
__device__ float Get(const void* x, size_t i) {
  return __bfloat162float(static_cast<const B*>(x)[i]);
}
__device__ float Round(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ void Put(void* y, size_t i, float x) { static_cast<B*>(y)[i] = __float2bfloat16_rn(x); }
__device__ int Position(int pos, const int32_t* ptr, int offset) {
  return ptr ? *ptr + offset : pos;
}
__global__ void Clip(ClipParams p, int heads, int dim, float threshold) {
  __shared__ float buf[128];
  auto value = [&](int c) {
    int i = blockIdx.x * dim + c;
    return Get(p.x, i) * (p.scale ? Get(p.scale, i % (heads * dim)) : 1.f);
  };
  float norm = sqrtf(flint::row::Sum(
      dim,
      [&](int c) {
        float x = value(c);
        return __fmul_rn(x, x);
      },
      buf));
  for (int c = threadIdx.x; c < dim; c += blockDim.x) {
    // Scalar / tensor in the reference rounds the reciprocal before multiplying.
    float clipped = Round(value(c) * fminf(1.f, threshold * __frcp_rn(norm + 1e-6f)));
    if (p.log_scale)
      clipped *= 1.f + 0.1f * logf(fmaxf(1.f, (Position(p.position, p.d_pos, p.pos_offset) +
                                               blockIdx.x / heads + 1) /
                                                  8192.f));
    Put(p.y, blockIdx.x * dim + c, clipped);
  }
}
int LaunchClip(ClipParams p, void* s, int heads, int dim, float threshold) {
  Clip<<<p.tokens * heads, dim == 128 ? 32 : dim, 0, static_cast<cudaStream_t>(s)>>>(p, heads, dim,
                                                                                     threshold);
  return cudaGetLastError();
}
__global__ void Cache(CacheParams p) {
  int t = blockIdx.x + max(0, p.tokens - p.capacity),
      slot = (Position(p.position, p.d_pos, p.pos_offset) + t) % p.capacity;
  for (int c = threadIdx.x; c < 1024; c += blockDim.x) {
    size_t dest = (size_t)slot * 1024 + c, src = (size_t)t * 1024 + c;
    static_cast<B*>(p.cache_k)[dest] = static_cast<const B*>(p.k)[src];
    static_cast<B*>(p.cache_v)[dest] = static_cast<const B*>(p.v)[src];
  }
}
// Eight lanes encode a block, one byte per lane. PTX packs its first operand high.
__device__ uint8_t PackPair(float even, float odd) {
  uint16_t result;
  asm("{ .reg .b8 b; cvt.rn.satfinite.e2m1x2.f32 b, %1, %2; mov.b16 %0, {b, 0}; }"
      : "=h"(result)
      : "f"(odd), "f"(even));
  return result;
}
__device__ __nv_bfloat162 DecodePair(uint8_t byte, float scale) {
  uint32_t pair;
  asm("{ .reg .b8 b, unused; mov.b16 {b, unused}, %1; cvt.rn.f16x2.e2m1x2 %0, b; }"
      : "=r"(pair)
      : "h"(uint16_t(byte)));
  float2 f = __half22float2(__half2_raw{uint16_t(pair), uint16_t(pair >> 16)});
  return __floats2bfloat162_rn(f.x * scale, f.y * scale);
}
__device__ float DecodeScale(uint8_t bits) {
  __nv_fp8_e4m3 s;
  s.__x = bits;
  return float(s);
}
// Physical row within a plane: [time block][KV head][token in block].
__device__ size_t PackedHead(int token, int head) {
  return (size_t(token / 64) * 8 + head) * 64 + (token % 64);
}
__global__ void CacheNvfp4(Nvfp4CacheParams p) {
  int token = blockIdx.x;
  int slot = Position(p.position, p.d_pos, p.pos_offset) + token;
  bool value = blockIdx.y;
  auto* input = static_cast<const __nv_bfloat162*>(value ? p.v : p.k);
  auto* cache = static_cast<uint8_t*>(value ? p.cache_v : p.cache_k);
  auto* scales = static_cast<uint8_t*>(value ? p.scale_v : p.scale_k);
  for (int i = threadIdx.x; i < 512; i += blockDim.x) {
    float2 x = __bfloat1622float2(input[size_t(token) * 512 + i]);
    float peak = fmaxf(fabsf(x.x), fabsf(x.y));
#pragma unroll
    for (int d = 4; d; d /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d, 8));
    __nv_fp8_e4m3 encoded((peak / 6.f) * 16.f);
    size_t row = PackedHead(slot, i / 64);
    int byte = i % 64;
    if ((i % 8) == 0) scales[row * 8 + byte / 8] = encoded.__x;
    if (encoded.__x) {
      float inv = 16.f / float(encoded);
      cache[row * 64 + byte] = PackPair(x.x * inv, x.y * inv);
    } else {
      cache[row * 64 + byte] = 0;  // Canonical positive zero for all-zero and underflowed blocks.
    }
  }
}
// A warp expands one 64-byte head, four adjacent channels per lane. Lanes in
// each group of eight share a vector load, and all lanes share the scale vector.
__device__ void LoadNvfp4Head(const void* cache, const void* scales, size_t head, int lane,
                              B* out) {
  uint4 bytes;
  // Keep the load 128 bits wide even though each lane consumes a single word.
  asm("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
      : "=r"(bytes.x), "=r"(bytes.y), "=r"(bytes.z), "=r"(bytes.w)
      : "l"(static_cast<const uint4*>(cache) + head * 4 + lane / 8));
  uint2 block_scales = static_cast<const uint2*>(scales)[head];
  unsigned word = lane & 4 ? (lane & 2 ? bytes.w : bytes.z) : (lane & 2 ? bytes.y : bytes.x);
  unsigned packed = word >> ((lane & 1) * 16);
  unsigned scale_word = lane < 16 ? block_scales.x : block_scales.y;
  float scale = DecodeScale(scale_word >> ((lane / 4 % 4) * 8)) * 0.0625f;
  auto* dst = reinterpret_cast<__nv_bfloat162*>(out) + lane * 2;
  dst[0] = DecodePair(packed, scale);
  dst[1] = DecodePair(packed >> 8, scale);
}
__global__ void DequantNvfp4(const void* cache, const void* scales, B* out) {
  size_t head = size_t(blockIdx.x) * 8 + threadIdx.x / 32;
  LoadNvfp4Head(cache, scales, PackedHead(blockIdx.x, threadIdx.x / 32), threadIdx.x % 32,
                out + head * 128);
}
// One warp owns (query token, Q head) and four consecutive output channels per lane.
// The CTA stages eight keys of one KV head for all its query warps.
constexpr int kMaxSplits = 32;
constexpr int kKeyTile = 8, kQueryTile = 8;
constexpr int kMaxExactPrefillTokens = 32;
struct alignas(8) Channels {
  B x[4];
};
enum class Mode { Target, Draft, Prewritten };

template <Mode mode, class Params>
__global__ void Flash(Params p, int first) {
  constexpr bool draft = mode == Mode::Draft;
  constexpr bool prewritten = mode == Mode::Prewritten;
  __shared__ __align__(16) B keys[kKeyTile][128], values[kKeyTile][128];
  int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  constexpr int group = draft ? 4 : 3;
  int tile = blockIdx.y * kQueryTile, row = tile + warp / group;
  int kv_head = blockIdx.x, head = kv_head * group + warp % group, query = row * (8 * group) + head;
  int base = Position(p.position, p.d_pos, p.pos_offset);
  int split = blockIdx.z, splits = gridDim.z;
  int tile_end = base + min(tile + kQueryTile, p.tokens);
  // The draft ring reserves an extra block so new keys cannot overwrite live history.
  int window = draft ? p.capacity - p.tokens : p.capacity;
  bool sliding = p.sliding;
  int tile_begin = sliding ? max(0, base + tile + 1 - window) : (draft ? first : 0);
  // Assign absolute key tiles to splits. Every causal row then reduces its
  // prefix in the same order, including partial and wrapped verify blocks.
  int first_tile = tile_begin / kKeyTile;
  int start = (first_tile + (split - first_tile % splits + splits) % splits) * kKeyTile;
  int end = tile_end;
  int pos = base + row;
  int begin = sliding ? max(0, pos + 1 - window) : tile_begin;

  bool active = row < p.tokens;
  float peak = !draft && split == 0 && active ? Get(p.sink, query) : -CUDART_INF_F;
  float denom = !draft && split == 0 ? 1.f : 0.f;
  float acc[4] = {}, q[4];
  if (active && start < end) {
    Channels pack = reinterpret_cast<const Channels*>(p.q)[query * 32 + lane];
#pragma unroll
    for (int i = 0; i < 4; ++i) q[i] = float(pack.x[i]);
  }

  // Cache-only clients historically round normalized probabilities to BF16.
  // Replay their logits after finding the denominator, without allocating scores.
  for (int pass = 0; pass < (prewritten ? 2 : 1); ++pass) {
    for (int key_tile = start; key_tile < end; key_tile += kKeyTile * splits) {
      int count = min(kKeyTile, end - key_tile);
      for (int i = threadIdx.x; i < count * 16; i += blockDim.x) {
        int j = i / 16, key = key_tile + j;
        bool fresh = mode == Mode::Target && key >= base;
        int slot = fresh ? key - base : key % p.capacity;
        size_t vec = (size_t(slot) * 8 + kv_head) * 16 + i % 16;
        reinterpret_cast<uint4*>(keys[j])[i % 16] =
            static_cast<const uint4*>(fresh ? p.k_new : p.cache_k)[vec];
        if (!prewritten || pass)
          reinterpret_cast<uint4*>(values[j])[i % 16] =
              static_cast<const uint4*>(fresh ? p.v_new : p.cache_v)[vec];
      }
      __syncthreads();
      if (active) {
        int lo = max(0, begin - key_tile);
        int hi = draft ? count : min(count, pos - key_tile + 1);
        for (int j = lo; j < hi; ++j) {
          Channels k = reinterpret_cast<const Channels*>(keys[j])[lane];
          float dot = 0.f;
#pragma unroll
          for (int i = 0; i < 4; ++i) dot += q[i] * float(k.x[i]);
#pragma unroll
          for (int d = 16; d; d /= 2) dot += __shfl_down_sync(0xffffffff, dot, d);
          float score = 0;
          if (lane == 0) {
            constexpr float scale = 0.08838834764831845f;
            if constexpr (draft) {
              score = dot * scale;
            } else {
              int dist = pos - (key_tile + j);
              float bias = dist < 1024 ? Get(p.rel, query * 1024 + dist) : 0.f;
              score = Round(Round(Round(dot) * scale) + bias);
            }
          }
          score = __shfl_sync(0xffffffff, score, 0);
          float old_scale = 1.f, weight;
          if (prewritten && pass) {
            weight = Round(expf(score - peak) / denom);
          } else {
            float next = fmaxf(peak, score);
            old_scale = expf(peak - next);
            weight = expf(score - next);
            denom = fmaf(denom, old_scale, weight);
            peak = next;
          }
          if (!prewritten || pass) {
            Channels v = reinterpret_cast<const Channels*>(values[j])[lane];
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[i] = fmaf(weight, float(v.x[i]), acc[i] * old_scale);
          }
        }
      }
      __syncthreads();
    }
  }
  if (!active) return;
  if (splits == 1) {
#pragma unroll
    for (int i = 0; i < 4; ++i)
      Put(p.y, query * 128 + lane * 4 + i, prewritten ? acc[i] : acc[i] / denom);
  } else {
    float* part =
        p.scores + (size_t(split) * p.tokens * (8 * group) + query) * FLINT_ATTENTION_PARTIAL;
    if (!lane) {
      part[0] = peak;
      part[1] = denom;
    }
    // Combine skips the numerator of empty splits.
    if (denom) {
#pragma unroll
      for (int i = 0; i < 4; ++i) part[2 + lane * 4 + i] = acc[i];
    }
  }
}

template <bool Prepare = false>
__global__ void Combine(const float* scores, void* y, int tokens, int splits,
                        DenseAttentionInput dst = {}) {
  __shared__ float scales[kMaxSplits], denominator;
  int c = threadIdx.x, query = blockIdx.y * gridDim.x + blockIdx.x;
  const float* part = scores + query * FLINT_ATTENTION_PARTIAL;
  size_t stride = size_t(tokens) * gridDim.x * FLINT_ATTENTION_PARTIAL;
  if (c < 32) {
    float peak = c < splits ? part[c * stride] : -CUDART_INF_F;
    float largest = peak;
#pragma unroll
    for (int d = 16; d; d /= 2) largest = fmaxf(largest, __shfl_xor_sync(0xffffffff, largest, d));
    float scale = expf(peak - largest);
    scales[c] = scale;
    float sum = c < splits ? part[c * stride + 1] * scale : 0.f;
#pragma unroll
    for (int d = 16; d; d /= 2) sum += __shfl_down_sync(0xffffffff, sum, d);
    if (!c) denominator = sum;
  }
  __syncthreads();
  float sum = 0.f;
  for (int s = 0; s < splits; ++s)
    if (scales[s]) sum = fmaf(scales[s], part[s * stride + 2 + c], sum);
  if constexpr (Prepare) {
    __shared__ B head[128];
    head[c] = __float2bfloat16_rn(sum / denominator);
    __syncthreads();
    if (c < 32) flint::dense::PrepareCombined(dst, head, query);
  } else {
    Put(y, query * 128 + c, sum / denominator);
  }
}

// Decode partials store a base-two log peak and an unshifted NVFP4 numerator.
constexpr int kVerifySplits = 42;
constexpr int kArSplits = 42;
constexpr int kPrefillSplits = 4;
constexpr float kNvfp4InvScaleShift = 0.0625f;
constexpr float kLog2e = 1.4426950408889634f;
constexpr float kDotScale = 0.08838834764831845f * kNvfp4InvScaleShift * kLog2e;

// Launch dimensions stay fixed during graph replay. Give each active split at least one tile.
__device__ int ActiveSplits(int length, int limit) { return min(limit, 1 + (length - 1) / 64); }

__host__ __device__ int PrefillLimit(int position, int limit) {
  return position < 4096 ? 1 : (position < 8192 && limit > 2 ? 2 : limit);
}
__device__ int LiveSplits(Nvfp4AttentionParams p, int pos, int limit) {
  return ActiveSplits(pos + p.tokens, p.tokens > 8 ? PrefillLimit(pos, limit) : limit);
}
__device__ unsigned HalfPair(float x, float y) {
  __half2_raw h = __floats2half2_rn(x, y);
  return unsigned(h.x) | (unsigned(h.y) << 16);
}
__device__ float2 UnpackHalf(unsigned p) {
  return __half22float2(__half2_raw{uint16_t(p), uint16_t(p >> 16)});
}
__device__ unsigned ScalePair(uint8_t scale) {
  unsigned h;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"(uint16_t(scale * 257u)));
  return h;
}
__device__ unsigned HalfDequant(uint8_t data, unsigned scale) {
  unsigned h;
  asm("{ .reg .b8 b, unused; mov.b16 {b, unused}, %1; cvt.rn.f16x2.e2m1x2 %0, b;"
      " mul.rn.f16x2 %0, %0, %2; }"
      : "=&r"(h)
      : "h"(uint16_t(data)), "r"(scale));
  return h;
}

__device__ void StoreDecode(Nvfp4AttentionParams p, int splits, int query, int channel, float peak,
                            float denom, float acc) {
  if (splits == 1) {
    Put(p.y, query * 128 + channel, acc * (kNvfp4InvScaleShift / denom));
  } else {
    float* dst = p.scores + (blockIdx.z * p.tokens * 24 + query) * FLINT_ATTENTION_PARTIAL;
    if (!channel) {
      dst[0] = peak;
      dst[1] = denom;
    }
    dst[2 + channel] = acc;
  }
}

__device__ void StorePair(Nvfp4AttentionParams p, int splits, int query, int channel, float peak,
                          float denom, float2 value) {
  if (splits == 1) {
    float scale = kNvfp4InvScaleShift / denom;
    static_cast<__nv_bfloat162*>(p.y)[query * 64 + channel / 2] =
        __floats2bfloat162_rn(value.x * scale, value.y * scale);
  } else {
    float* dst = p.scores + (blockIdx.z * p.tokens * 24 + query) * FLINT_ATTENTION_PARTIAL;
    if (!channel) {
      dst[0] = peak;
      dst[1] = denom;
    }
    *reinterpret_cast<float2*>(dst + 2 + channel) = value;
  }
}
template <bool Prepare = false>
__global__ void CombineNvfp4(Nvfp4AttentionParams p, int limit, DenseAttentionInput dst = {}) {
  int splits = LiveSplits(p, Position(p.position, p.d_pos, p.pos_offset), limit);
  if (splits == 1) {
    if constexpr (Prepare)
      if (threadIdx.x < 32)
        flint::dense::PrepareCombined(dst, static_cast<const B*>(p.y) + blockIdx.x * 128,
                                      blockIdx.x);
    return;
  }
  __shared__ float weight[64], factor;
  int c = threadIdx.x, query = blockIdx.x;
  const int stride = p.tokens * 24 * FLINT_ATTENTION_PARTIAL;
  const float* part = p.scores + query * FLINT_ATTENTION_PARTIAL;
  if (c < 32) {
    float peak = c < splits ? part[c * stride] : -CUDART_INF_F;
    float upper = c + 32 < splits ? part[(c + 32) * stride] : -CUDART_INF_F;
    float largest = fmaxf(peak, upper);
#pragma unroll
    for (int d = 16; d; d /= 2) largest = fmaxf(largest, __shfl_xor_sync(~0u, largest, d));
    weight[c] = exp2f(peak - largest);
    float sum = c < splits ? part[c * stride + 1] * weight[c] : 0.f;
    if (c + 32 < splits) {
      weight[c + 32] = exp2f(upper - largest);
      sum = fmaf(part[(c + 32) * stride + 1], weight[c + 32], sum);
    }
#pragma unroll
    for (int d = 16; d; d /= 2) sum += __shfl_down_sync(~0u, sum, d);
    if (!c) factor = kNvfp4InvScaleShift / sum;
  }
  __syncthreads();
  float sum = 0;
  for (int s = 0; s < splits; ++s) sum = fmaf(weight[s], part[s * stride + 2 + c], sum);
  if constexpr (Prepare) {
    __shared__ B head[128];
    head[c] = __float2bfloat16_rn(sum * factor);
    __syncthreads();
    if (c < 32) flint::dense::PrepareCombined(dst, head, query);
  } else {
    Put(p.y, query * 128 + c, sum * factor);
  }
}

// Permute 16-byte vectors within their original 64-byte row. This preserves
// the contiguous 128-byte copy transaction while eight MMA rows address
// distinct shared-memory bank quartets for the same channel block.
struct alignas(16) PackedRows {
  uint8_t data[64][64];
  __device__ static int column(int row, int byte) { return byte ^ ((row / 2 % 4) * 16); }
  __device__ uint8_t* at(int row, int byte) { return &data[row][column(row, byte)]; }
  __device__ const uint8_t* at(int row, int byte) const { return &data[row][column(row, byte)]; }
};
struct alignas(16) PackedTile {
  PackedRows k, v;
  uint8_t sk[64][8], sv[64][8];
};
__device__ void CopyAsync(void* dst, const void* src, int valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(
                   uint32_t(__cvta_generic_to_shared(dst))),
               "l"(src), "r"(valid)
               : "memory");
}
template <int threads>
__device__ void StageTile(PackedTile& tile, Nvfp4AttentionParams p, int start, int length) {
  int tid = threadIdx.x;
  size_t base = PackedHead(start, blockIdx.x);
#pragma unroll
  for (int i = tid; i < 256; i += threads) {
    int row = i / 4, byte = (i % 4) * 16;
    size_t src = (base + row) * 64 + byte;
    int valid = start + row < length ? 16 : 0;
    CopyAsync(tile.k.at(row, byte), static_cast<const uint8_t*>(p.cache_k) + src, valid);
    CopyAsync(tile.v.at(row, byte), static_cast<const uint8_t*>(p.cache_v) + src, valid);
  }
  if (tid < 64) {
    int row = (tid % 32) * 2;
    int valid = min(2, max(0, length - start - row)) * 8;
    auto* src = static_cast<const uint8_t*>(tid < 32 ? p.scale_k : p.scale_v);
    CopyAsync(tid < 32 ? tile.sk[row] : tile.sv[row], src + (base + row) * 8, valid);
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
}

// A warp reads four consecutive channels per lane and reuses each K/V pair for three heads.
__global__ void Nvfp4DecodeT1(Nvfp4AttentionParams p) {
  constexpr int warps = 8;
  __shared__ union {
    PackedTile tile[2];
    struct {
      float value[warps][3][128];
      float peak[warps][3], denom[warps][3];
    } part;
  } shared;
  auto& part = shared.part;
  int pos = Position(p.position, p.d_pos, p.pos_offset);
  int splits = ActiveSplits(pos + 1, gridDim.z), split = blockIdx.z;
  if (split >= splits) return;
  int warp = threadIdx.x / 32, lane = threadIdx.x % 32, head = blockIdx.x;
  float q[3][4], acc[3][4]{}, peak[3], denom[3];
#pragma unroll
  for (int h = 0; h < 3; ++h) {
    int query = head * 3 + h;
    peak[h] = !warp && !split ? Get(p.sink, query) * kLog2e : -CUDART_INF_F;
    denom[h] = !warp && !split ? 1.f : 0.f;
    // A lane owns four adjacent BF16 channels. One vector load fills the
    // sector instead of issuing four strided scalar loads for the same head.
    uint2 packed = *(static_cast<const uint2*>(p.q) + query * 32 + lane);
    q[h][0] = __uint_as_float(packed.x << 16);
    q[h][1] = __uint_as_float(packed.x & 0xffff0000u);
    q[h][2] = __uint_as_float(packed.y << 16);
    q[h][3] = __uint_as_float(packed.y & 0xffff0000u);
  }
  auto load = [&](const PackedRows& data, const uint8_t scales[64][8], int row, float (&out)[4]) {
    unsigned word = *reinterpret_cast<const uint16_t*>(data.at(row, lane * 2));
    unsigned scale = ScalePair(scales[row][lane / 4]);
    float2 a = UnpackHalf(HalfDequant(word, scale)), b = UnpackHalf(HalfDequant(word >> 8, scale));
    out[0] = a.x;
    out[1] = a.y;
    out[2] = b.x;
    out[3] = b.y;
  };
  int start = split * 64, stride = splits * 64, stage = 0;
  StageTile<256>(shared.tile[0], p, start, pos + 1);
  auto attend = [&](auto near, int stop) {
    for (; start < stop; start += stride, stage ^= 1) {
      if (start + stride <= pos)
        StageTile<256>(shared.tile[stage ^ 1], p, start + stride, pos + 1);
      else
        asm volatile("cp.async.commit_group;" ::: "memory");
      asm volatile("cp.async.wait_group 1;" ::: "memory");
      __syncthreads();
      const PackedTile& t = shared.tile[stage];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        int row = j * 8 + warp, key = start + row;
        if constexpr (decltype(near)::value) {
          if (key > pos) break;
        }
        float k[4], v[4];
        load(t.k, t.sk, row, k);
        load(t.v, t.sv, row, v);
#pragma unroll
        for (int h = 0; h < 3; ++h) {
          float dot = 0;
#pragma unroll
          for (int i = 0; i < 4; ++i) dot = fmaf(q[h][i], k[i], dot);
#pragma unroll
          for (int d = 16; d; d /= 2) dot += __shfl_xor_sync(~0u, dot, d);
          float score = dot * kDotScale;
          if constexpr (decltype(near)::value)
            if (pos - key < 1024) score += Get(p.rel, (head * 3 + h) * 1024 + pos - key) * kLog2e;
          float next = fmaxf(peak[h], score), old = exp2f(peak[h] - next), w = exp2f(score - next);
          denom[h] = fmaf(denom[h], old, w);
          peak[h] = next;
#pragma unroll
          for (int i = 0; i < 4; ++i) acc[h][i] = fmaf(w, v[i], acc[h][i] * old);
        }
      }
      __syncthreads();
    }
  };
  attend(std::false_type{}, pos - 1023 - 63);
  attend(std::true_type{}, pos + 1);
#pragma unroll
  for (int h = 0; h < 3; ++h) {
    if (!lane) {
      part.peak[warp][h] = peak[h];
      part.denom[warp][h] = denom[h];
    }
    reinterpret_cast<float4*>(part.value[warp][h])[lane] =
        make_float4(acc[h][0], acc[h][1], acc[h][2], acc[h][3]);
  }
  __syncthreads();
  for (int i = threadIdx.x; i < 3 * 128; i += blockDim.x) {
    int h = i / 128, c = i % 128;
    float largest = part.peak[0][h], sum = 0, value = 0;
#pragma unroll
    for (int w = 1; w < warps; ++w) largest = fmaxf(largest, part.peak[w][h]);
#pragma unroll
    for (int w = 0; w < warps; ++w) {
      float f = exp2f(part.peak[w][h] - largest);
      sum = fmaf(f, part.denom[w][h], sum);
      value = fmaf(f, part.value[w][h][c], value);
    }
    StoreDecode(p, splits, head * 3 + h, c, largest, sum, value);
  }
}

struct FragA {
  unsigned x[4];
};
struct FragB {
  unsigned x[2];
};
struct FragC {
  float x[4];
};

__device__ void Mma(FragC& c, FragA a, FragB b) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32"
      " {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
      : "+f"(c.x[0]), "+f"(c.x[1]), "+f"(c.x[2]), "+f"(c.x[3])
      : "r"(a.x[0]), "r"(a.x[1]), "r"(a.x[2]), "r"(a.x[3]), "r"(b.x[0]), "r"(b.x[1]));
}
__device__ void MmaHalf(unsigned (&c)[2], FragA a, FragB b) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16"
      " {%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};"
      : "+r"(c[0]), "+r"(c[1])
      : "r"(a.x[0]), "r"(a.x[1]), "r"(a.x[2]), "r"(a.x[3]), "r"(b.x[0]), "r"(b.x[1]));
}
__device__ int QueryIndex(int row) { return row / 3 * 24 + blockIdx.x * 3 + row % 3; }

__device__ FragB KeyFragment(const PackedTile& t, int row, int k, int pair) {
  uint2 packed = *reinterpret_cast<const uint2*>(t.k.at(row, k * 8));
  unsigned scale = ScalePair(t.sk[row][k]);
  return {{HalfDequant(packed.x >> (8 * pair), scale), HalfDequant(packed.y >> (8 * pair), scale)}};
}
struct ValuePanels {
  FragB low, high;
};
// Transpose a 2x2 patch of half values between adjacent column groups. Each
// lane contributes both decoded channels and takes its other key from its peer.
__device__ unsigned TransposeValues(unsigned h, int odd) {
  unsigned other = __shfl_xor_sync(~0u, h, 4);
  return odd ? __byte_perm(other, h, 0x7632) : __byte_perm(h, other, 0x5410);
}
__device__ ValuePanels LoadValuePanels(const PackedTile& tile, int key, int block, int group) {
  ValuePanels panels;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    int row = key + 8 * i + (group & 1), byte = 8 * block;
    unsigned scale = ScalePair(tile.sv[row][block]);
    unsigned lo = HalfDequant(*tile.v.at(row, byte + group / 2), scale);
    unsigned hi = HalfDequant(*tile.v.at(row, byte + group / 2 + 4), scale);
    panels.low.x[i] = TransposeValues(lo, group & 1);
    panels.high.x[i] = TransposeValues(hi, group & 1);
  }
  return panels;
}
template <int parts>
__device__ void AccumulatePV(FragC (&acc)[16], const FragA (&prob)[parts], const PackedTile& tile,
                             int first, int pair, int group, const float (&old)[2]) {
#pragma unroll
  for (int block = 0; block < 8; ++block) {
    unsigned low[2]{}, high[2]{};
#pragma unroll
    for (int k = 0; k < parts; ++k) {
      ValuePanels b = LoadValuePanels(tile, first + k * 16 + pair * 2, block, group);
      MmaHalf(low, prob[k], b.low);
      MmaHalf(high, prob[k], b.high);
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      float2 a = UnpackHalf(low[r]), b = UnpackHalf(high[r]);
      auto* l = acc[block * 2].x + 2 * r;
      auto* h = acc[block * 2 + 1].x + 2 * r;
      l[0] = fmaf(l[0], old[r], 4.f * a.x);
      l[1] = fmaf(l[1], old[r], 4.f * a.y);
      h[0] = fmaf(h[0], old[r], 4.f * b.x);
      h[1] = fmaf(h[1], old[r], 4.f * b.y);
    }
  }
}
__device__ FragA MakeQueryFragment(Nvfp4AttentionParams p, int row, int pair, int k) {
  FragA a;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    int r = row + (i % 2) * 8, c = k * 16 + (i / 2) * 8 + pair * 2, at = QueryIndex(r) * 128 + c;
    float2 values = r < p.tokens * 3
                        ? __bfloat1622float2(static_cast<const __nv_bfloat162*>(p.q)[at / 2])
                        : make_float2(0.f, 0.f);
    a.x[i] = HalfPair(values.x, values.y);
  }
  return a;
}
template <int lanes>
__device__ void StageQueries(uint4 (&dst)[8][lanes], Nvfp4AttentionParams p, int row, int pair,
                             int lane) {
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    FragA a = MakeQueryFragment(p, row, pair, k);
    dst[k][lane] = make_uint4(a.x[0], a.x[1], a.x[2], a.x[3]);
  }
}
__device__ FragA QueryFragment(const uint4& src) {
  FragA a;
  asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
               : "=r"(a.x[0]), "=r"(a.x[1]), "=r"(a.x[2]), "=r"(a.x[3])
               : "r"(uint32_t(__cvta_generic_to_shared(&src))));
  return a;
}
// Warp (q, k) owns 16 GQA rows and 32 keys. In an m16n8 accumulator each
// quad holds two rows eight apart, with a pair of adjacent columns per lane.
// These same score registers supply the A fragments of the two PV products.
__global__ __maxnreg__(112) void Nvfp4DecodeMma(Nvfp4AttentionParams p) {
  // Once both stages drain, reuse their storage to merge the second key half.
  __shared__ union {
    PackedTile stage[2];
    struct {
      float2 value[16][2][64];
      float peak[32], denom[32];
    } merge;
  } sm;
  int base = Position(p.position, p.d_pos, p.pos_offset), length = base + p.tokens;
  int splits = ActiveSplits(length, gridDim.z), split = blockIdx.z;
  if (split >= splits) return;
  int warp = threadIdx.x / 32, lane = threadIdx.x % 32, group = lane / 4, pair = lane % 4;
  int row = (warp % 2) * 16 + group, half = warp / 2;
  // Three 8-row panels hold the 24 real rows. The fourth panel of the MMA
  // shape never contributes to output; reusing panel one there costs no storage.
  __shared__ uint2 qpanel[8][3][32];
  if (warp < 3) {
    int qr = warp * 8 + group, query = QueryIndex(qr);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      uint2 q{};
      if (qr < p.tokens * 3) {
        const auto* input = static_cast<const __nv_bfloat162*>(p.q) + query * 64 + k * 8 + pair;
        float2 a = __bfloat1622float2(input[0]), b = __bfloat1622float2(input[4]);
        q = make_uint2(HalfPair(a.x, a.y), HalfPair(b.x, b.y));
      }
      qpanel[k][warp][lane] = q;
    }
  }
  float peak[2], denom[2];
  FragC acc[16]{};
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    bool sink = !split && !half && row + r * 8 < p.tokens * 3;
    peak[r] = sink ? Get(p.sink, QueryIndex(row + r * 8)) * kLog2e : -CUDART_INF_F;
    denom[r] = sink ? 1.f : 0.f;
  }
  int start = split * 64, stride = splits * 64, stage = 0;
  StageTile<128>(sm.stage[0], p, start, length);
  auto tiles = [&](auto near, int end) {
    for (; start < end; start += stride, stage ^= 1) {
      // An empty commit for the final iteration preserves the wait_group 1 invariant.
      if (start + stride < length)
        StageTile<128>(sm.stage[stage ^ 1], p, start + stride, length);
      else
        asm volatile("cp.async.commit_group;" ::: "memory");
      asm volatile("cp.async.wait_group 1;" ::: "memory");
      __syncthreads();
      auto& t = sm.stage[stage];
      FragC scores[4]{};
#pragma unroll 1
      for (int k = 0; k < 8; ++k) {
        uint2 a = qpanel[k][2 * (warp % 2)][lane], b = qpanel[k][1][lane];
        FragA q{{a.x, b.x, a.y, b.y}};
#pragma unroll
        for (int n = 0; n < 4; ++n) {
          int key = half * 32 + n * 8 + group;
          FragB b = KeyFragment(t, key, k, pair);
          Mma(scores[n], q, b);
        }
      }
      float old[2];
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        int qr = row + r * 8;
        float next = peak[r];
#pragma unroll
        for (int n = 0; n < 4; ++n) {
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            float& s = scores[n].x[2 * r + j];
            s *= kDotScale;
            if constexpr (decltype(near)::value) {
              int key = start + half * 32 + n * 8 + pair * 2 + j;
              int dist = base + qr / 3 - key;
              if (dist < 0 || qr >= p.tokens * 3)
                s = -CUDART_INF_F;
              else if (dist < 1024)
                s += Get(p.rel, QueryIndex(qr) * 1024 + dist) * kLog2e;
            }
            next = fmaxf(next, s);
          }
        }
        next = fmaxf(next, __shfl_xor_sync(~0u, next, 1));
        next = fmaxf(next, __shfl_xor_sync(~0u, next, 2));
        // An entirely masked half has zero mass, including in a partial final tile.
        float safe = next == -CUDART_INF_F ? 0.f : next;
        old[r] = exp2f(peak[r] - safe);
        peak[r] = next;
        float sum = 0;
#pragma unroll
        for (int n = 0; n < 4; ++n) {
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            float& w = scores[n].x[2 * r + j];
            w = exp2f(w - safe);
            sum += w;
          }
        }
        sum += __shfl_xor_sync(~0u, sum, 1);
        sum += __shfl_xor_sync(~0u, sum, 2);
        denom[r] = fmaf(denom[r], old[r], sum);
      }
      FragA prob[2];
#pragma unroll
      for (int k = 0; k < 2; ++k)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const auto* v = scores[k * 2 + i / 2].x + 2 * (i % 2);
          prob[k].x[i] = HalfPair(0.25f * v[0], 0.25f * v[1]);
        }
      AccumulatePV(acc, prob, t, half * 32, pair, group, old);
      __syncthreads();
    }
  };
  tiles(std::false_type{}, base - 1023 - 63);
  tiles(std::true_type{}, length);
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    int qr = row + r * 8;
    if (half) {
      if (!pair) {
        sm.merge.peak[qr] = peak[r];
        sm.merge.denom[qr] = denom[r];
      }
#pragma unroll
      for (int n = 0; n < 16; ++n)
        sm.merge.value[n][r][threadIdx.x % 64] = make_float2(acc[n].x[r * 2], acc[n].x[r * 2 + 1]);
    }
  }
  __syncthreads();
  if (half) return;
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    int qr = row + r * 8;
    if (qr >= p.tokens * 3) continue;
    float other_peak = sm.merge.peak[qr];
    float largest = fmaxf(peak[r], other_peak);
    float safe = largest == -CUDART_INF_F ? 0.f : largest;
    float a = exp2f(peak[r] - safe), b = exp2f(other_peak - safe);
    float sum = denom[r] * a + sm.merge.denom[qr] * b;
#pragma unroll
    for (int n = 0; n < 16; ++n) {
      float2 other = sm.merge.value[n][r][threadIdx.x];
      float2 value =
          make_float2(acc[n].x[2 * r] * a + other.x * b, acc[n].x[2 * r + 1] * a + other.y * b);
      StorePair(p, splits, QueryIndex(qr), n * 8 + pair * 2, largest, sum, value);
    }
  }
}

__device__ void MmaBf16(FragC& c, FragA a, FragB b) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
      : "+f"(c.x[0]), "+f"(c.x[1]), "+f"(c.x[2]), "+f"(c.x[3])
      : "r"(a.x[0]), "r"(a.x[1]), "r"(a.x[2]), "r"(a.x[3]), "r"(b.x[0]), "r"(b.x[1]));
}

// Each quad owns four pairs of a 16-channel relative query. Reduce the squared
// norm in the same 8, 4, 2, 1 channel order as the standalone clip.
template <bool Full>
__device__ FragA RelativeQuery(const void* rel, const void* scale, int row, int tokens, int base) {
  FragA q{};
  int pair = threadIdx.x % 4;
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    int qr = row + 8 * r, query = QueryIndex(qr);
    if (qr >= tokens * 3) continue;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int k = pair * 2 + j % 2 + j / 2 * 8;
      v[j] = Get(rel, query * 16 + k) * Get(scale, (query % 24) * 16 + k);
    }
    float a = __fadd_rn(__fmul_rn(v[0], v[0]), __fmul_rn(v[2], v[2]));
    float b = __fadd_rn(__fmul_rn(v[1], v[1]), __fmul_rn(v[3], v[3]));
    unsigned mask = 0xfu << ((threadIdx.x % 32) - pair);
#pragma unroll
    for (int d = 2; d; d /= 2) {
      a += __shfl_down_sync(mask, a, d, 4);
      b += __shfl_down_sync(mask, b, d, 4);
    }
    float norm = sqrtf(__shfl_sync(mask, a + b, 0, 4));
    float clip = fminf(1.f, 8.f * __frcp_rn(norm + 1e-6f));
    float logscale = Full ? 1.f + 0.1f * logf(fmaxf(1.f, (base + qr / 3 + 1) / 8192.f)) : 1.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = Round(v[j] * clip) * logscale;
    q.x[r] = __bfloat16_as_ushort(__float2bfloat16_rn(v[0])) |
             (unsigned(__bfloat16_as_ushort(__float2bfloat16_rn(v[1]))) << 16);
    q.x[2 + r] = __bfloat16_as_ushort(__float2bfloat16_rn(v[2])) |
                 (unsigned(__bfloat16_as_ushort(__float2bfloat16_rn(v[3]))) << 16);
  }
  return q;
}
template <int Keys>
__device__ B* WarpBias() {
  __shared__ B tile[4][16][Keys + 8];
  return &tile[threadIdx.x / 32][0][0];
}

// Sixteen consecutive GQA rows span at most six query positions. The extra
// eight distances let each row select its own causal diagonal from the MMA.
template <int Keys>
__device__ void RelativeTile(FragA q, const void* weights, int max_dist, B* tile) {
  int lane = threadIdx.x % 32, group = lane / 4, pair = lane % 4;
#pragma unroll
  for (int n = 0; n < Keys / 8 + 1; ++n) {
    int dist = max_dist - n * 8 - group;
    FragB b{};
    if (unsigned(dist) < 1024) {
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        auto p = static_cast<const B*>(weights) + (pair * 2 + i * 8) * 1024 + dist;
        b.x[i] = __bfloat16_as_ushort(p[0]) | (unsigned(__bfloat16_as_ushort(p[1024])) << 16);
      }
    }
    FragC c{};
    MmaBf16(c, q, b);
#pragma unroll
    for (int r = 0; r < 2; ++r)
      *reinterpret_cast<__nv_bfloat162*>(tile + (group + 8 * r) * (Keys + 8) + n * 8 + pair * 2) =
          __floats2bfloat162_rn(c.x[2 * r], c.x[2 * r + 1]);
  }
  __syncwarp();
}
// One warp owns sixteen GQA rows for the entire reduction. The CTA double-buffers packed
// K/V. Each lane owns four FP32 output channels per eight-channel panel.
template <bool Project, bool HalfAccum>
__global__ __maxnreg__(208) void Nvfp4PrefillMma(Nvfp4AttentionParams p,
                                                 const void* table = nullptr,
                                                 const void* rel_scale = nullptr) {
  __shared__ PackedTile tiles[2];
  int base = Position(p.position, p.d_pos, p.pos_offset);
  int splits = LiveSplits(p, base, gridDim.z), split = blockIdx.z;
  if (split >= splits) return;
  int first = (gridDim.y - 1 - blockIdx.y) * 64, lane = threadIdx.x % 32, group = lane / 4,
      pair = lane % 4;
  int row = first + (threadIdx.x / 32) * 16 + group;
  int end = base + min(p.tokens, (first + 63) / 3 + 1);
  __shared__ uint4 queries[8][128];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    FragA q = MakeQueryFragment(p, row, pair, k);
    if constexpr (HalfAccum) {
      // Scale Q by 1/8 before half accumulation. K retains its dequantized FP16 value.
#pragma unroll
      for (auto& x : q.x) asm("mul.rn.f16x2 %0,%0,%1;" : "+r"(x) : "r"(0x30003000u));
    }
    queries[k][threadIdx.x] = make_uint4(q.x[0], q.x[1], q.x[2], q.x[3]);
  }
  int query[2];
  // Keep the persistent peak and denominator per query row in shared memory.
  // Only the four lanes of that row use them; reductions stay within their warp.
  __shared__ volatile float state[2][64];
  auto peak = state[0] + (row - first);
  auto denom = state[1] + (row - first);
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    int qr = row + 8 * r;
    query[r] = qr < p.tokens * 3 ? QueryIndex(qr) : -1;
    bool sink = !split && query[r] >= 0;
    if (!pair) peak[8 * r] = sink ? Get(p.sink, query[r]) * kLog2e : -CUDART_INF_F;
    if (!pair) denom[8 * r] = sink ? 1.f : 0.f;
  }
  __syncwarp();
  constexpr int tile_keys = 64;
  B* bias_tile = nullptr;
  if constexpr (Project) bias_tile = WarpBias<tile_keys>();
  FragA rq{};
  if constexpr (Project) rq = RelativeQuery<true>(p.rel, rel_scale, row, p.tokens, base);
  const int last_pos = base + (first + threadIdx.x / 32 * 16 + 15) / 3;
  FragC acc[16]{};
  int start = 64 * split, stride = 64 * splits, stage = 0;
  if (start < end) StageTile<128>(tiles[0], p, start, end);
  enum class Bias { None, Interior, Boundary };
  auto attend = [&]<Bias bias>(int stop) {
    for (; start < stop; start += stride, stage ^= 1) {
      asm volatile("cp.async.wait_group 0;" ::: "memory");
      __syncthreads();
      if (start + stride < end) StageTile<128>(tiles[stage ^ 1], p, start + stride, end);
      const auto& t = tiles[stage];
      unsigned dots[8][2]{};
      FragC scores[8];
      if constexpr (!HalfAccum) {
#pragma unroll
        for (auto& score : scores) score = {};
      }
#pragma unroll 1
      for (int k = 0; k < 8; ++k) {
        FragA q = QueryFragment(queries[k][threadIdx.x]);
#pragma unroll
        for (int n = 0; n < 8; ++n) {
          int key = n * 8 + group;
          FragB b = KeyFragment(t, key, k, pair);
          if constexpr (HalfAccum)
            MmaHalf(dots[n], q, b);
          else
            Mma(scores[n], q, b);
        }
      }
      if constexpr (HalfAccum) {
#pragma unroll
        for (int n = 0; n < 8; ++n)
#pragma unroll
          for (int r = 0; r < 2; ++r) {
            auto v = UnpackHalf(dots[n][r]);
            scores[n].x[2 * r] = v.x;
            scores[n].x[2 * r + 1] = v.y;
          }
      }
      if constexpr (Project && bias != Bias::None)
        RelativeTile<tile_keys>(rq, table, last_pos - start, bias_tile);
      FragA prob[4];
      float old[2];
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        float next = peak[8 * r];
#pragma unroll
        for (int n = 0; n < 8; ++n) {
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            float& s = scores[n].x[2 * r + j];
            s *= HalfAccum ? 8.f * kDotScale : kDotScale;
            if constexpr (bias == Bias::Interior) {
              int dist = base + (row + 8 * r) / 3 - (start + n * 8 + pair * 2 + j);
              s += (Project ? float(bias_tile[(lane / 4 + 8 * r) * (tile_keys + 8) + last_pos -
                                              start - dist])
                            : Get(p.rel, query[r] * 1024 + dist)) *
                   kLog2e;
            } else if constexpr (bias == Bias::Boundary) {
              int dist = base + (row + 8 * r) / 3 - (start + n * 8 + pair * 2 + j);
              if (dist < 0 || query[r] < 0)
                s = -CUDART_INF_F;
              else if (dist < 1024)
                s += (Project ? float(bias_tile[(lane / 4 + 8 * r) * (tile_keys + 8) + last_pos -
                                                start - dist])
                              : Get(p.rel, query[r] * 1024 + dist)) *
                     kLog2e;
            }
            next = fmaxf(next, s);
          }
        }
        next = fmaxf(next, __shfl_xor_sync(~0u, next, 1));
        next = fmaxf(next, __shfl_xor_sync(~0u, next, 2));
        float safe = next == -CUDART_INF_F ? 0.f : next;
        old[r] = exp2f(peak[8 * r] - safe);
        __syncwarp();
        if (!pair) peak[8 * r] = next;
        float sum = 0.f;
#pragma unroll
        for (int n = 0; n < 8; ++n) {
          float a = exp2f(scores[n].x[2 * r] - safe), b = exp2f(scores[n].x[2 * r + 1] - safe);
          sum += a + b;
          // 64 * max(E2M1) * max(E4M3) exceeds FP16. A power-of-two
          // factor keeps even the worst-case inner-tile PV sum finite.
          prob[n / 2].x[2 * (n % 2) + r] = HalfPair(0.25f * a, 0.25f * b);
        }
        sum += __shfl_xor_sync(~0u, sum, 1);
        sum += __shfl_xor_sync(~0u, sum, 2);
        if (!pair) denom[8 * r] = fmaf(denom[8 * r], old[r], sum);
      }
      AccumulatePV(acc, prob, t, 0, pair, group, old);
    }
  };
  // Distant keys have no relative bias. Only edge tiles need per-score bounds checks.
  attend.template operator()<Bias::None>(base + first / 3 - 1023 - 63);
  attend.template operator()<Bias::Boundary>(
      min(end, base + min(p.tokens - 1, (first + 63) / 3) - 1023));
  if (first + 63 < p.tokens * 3)
    attend.template operator()<Bias::Interior>(base + first / 3 - 63 + 1);
  attend.template operator()<Bias::Boundary>(end);
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    if (query[r] < 0) continue;
#pragma unroll
    for (int n = 0; n < 16; ++n)
      StorePair(p, splits, query[r], n * 8 + pair * 2, peak[8 * r], denom[8 * r],
                make_float2(acc[n].x[2 * r], acc[n].x[2 * r + 1]));
  }
}

template <int Keys>
struct alignas(16) SwaTile {
  B k[Keys][136], v[Keys][136];  // Pad one vector per row for the warp matrix loads.
};

template <bool Draft = false, int Keys>
__device__ void StageSwaTile(SwaTile<Keys>& tile, AttentionParams p, int start, int base, int end) {
  if constexpr (Keys == 16) {
    int slot = start % p.capacity;
    if (slot + Keys <= p.capacity && start + Keys <= (Draft ? end : base)) {
      size_t first = (size_t(slot) * 8 + blockIdx.x) * 16;
      auto* keys = static_cast<const uint4*>(p.cache_k) + first;
      auto* values = static_cast<const uint4*>(p.cache_v) + first;
#pragma unroll
      for (int i = threadIdx.x; i < Keys * 16; i += 128) {
        int row = i / 16, col = i % 16;
        CopyAsync(&tile.k[row][8 * col], keys + row * 128 + col, 16);
        CopyAsync(&tile.v[row][8 * col], values + row * 128 + col, 16);
      }
      asm volatile("cp.async.commit_group;" ::: "memory");
      return;
    }
  }
#pragma unroll
  for (int i = threadIdx.x; i < Keys * 16; i += 128) {
    int row = i / 16, col = i % 16;
    int key = min(start + row, end - 1);  // Keep the source address valid even on zero-fill.
    bool fresh = !Draft && key >= base;
    int slot = fresh ? key - base : key % p.capacity;
    size_t src = (size_t(slot) * 8 + blockIdx.x) * 16 + col;
    int bytes = start + row < end ? 16 : 0;
    CopyAsync(&tile.k[row][8 * col], static_cast<const uint4*>(fresh ? p.k_new : p.cache_k) + src,
              bytes);
    CopyAsync(&tile.v[row][8 * col], static_cast<const uint4*>(fresh ? p.v_new : p.cache_v) + src,
              bytes);
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
}

// Warps 0/2 and 1/3 process the same query rows and disjoint 64-channel PV halves.
template <bool draft>
__global__ void SwaDecodeMma(AttentionParams p) {
  constexpr int Keys = 16, Columns = 8;
  constexpr int heads = draft ? 4 : 3;
  __shared__ SwaTile<Keys> stages[2];
  int lane = threadIdx.x % 32, group = lane / 4, pair = lane % 4;
  int row = threadIdx.x / 32 % 2 * 16 + group;
  int split = blockIdx.z, kv = blockIdx.x;
  int base = Position(p.position, p.d_pos, p.pos_offset);
  int rows = p.tokens * heads, end = base + p.tokens;
  int window = draft ? p.capacity - p.tokens : p.capacity;
  int first = max(0, base + 1 - window);
  if (split * 16 >= end) {
    // All live short-prefix tiles precede this split. Combine needs only the
    // two reduction scalars; it never reads an empty numerator.
    if (threadIdx.x < rows) {
      int qr = threadIdx.x;
      int idx = (qr / heads * 8 + kv) * heads + qr % heads;
      float* out = p.scores + (split * 8 * rows + idx) * FLINT_ATTENTION_PARTIAL;
      out[0] = -CUDART_INF_F;
      out[1] = 0.f;
    }
    return;
  }
  int query[2], pos[2];
  float peak[2], denom[2];
  FragA q[8]{};
  int column_base = (threadIdx.x / 64) * Columns;
  FragC acc[Columns]{};
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    int qr = row + r * 8;
    pos[r] = base + qr / heads;
    query[r] = (qr / heads * 8 + kv) * heads + qr % heads;
    bool valid = qr < rows;
    bool sink = !draft && valid && split == 0;
    peak[r] = sink ? Get(p.sink, query[r]) : -CUDART_INF_F;
    denom[r] = sink ? 1.f : 0.f;
    if (valid) {
      const unsigned* input = static_cast<const unsigned*>(p.q) + query[r] * 64 + pair;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        q[k].x[r] = input[k * 8];
        q[k].x[r + 2] = input[k * 8 + 4];
      }
    }
  }
  // Anchor the reduction to absolute key tiles even when successive verify blocks overlap.
  int first_tile = first / Keys, splits = gridDim.z;
  int tile = first_tile + (split - first_tile % splits + splits) % splits;
  const int stride = splits * Keys;
  int start = tile * Keys;
  if (start < end) StageSwaTile<draft>(stages[0], p, start, base, end);
  for (int stage = 0; start < end; start += stride, stage ^= 1) {
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    // Publish the new tile and retire every reader of the buffer we reuse next.
    __syncthreads();
    if (start + stride < end) StageSwaTile<draft>(stages[stage ^ 1], p, start + stride, base, end);
    const auto& keys = stages[stage].k;
    const auto& values = stages[stage].v;
    FragC scores[2]{};
#pragma unroll
    for (int n = 0; n < 2; ++n) {
      const auto* key = reinterpret_cast<const unsigned*>(keys[n * 8 + group]) + pair;
#pragma unroll
      for (int k = 0; k < 8; ++k) MmaBf16(scores[n], q[k], {{key[k * 8], key[k * 8 + 4]}});
    }
    float old[2];
    FragA prob;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      float next = peak[r];
#pragma unroll
      for (int n = 0; n < 2; ++n) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          int key = start + n * 8 + pair * 2 + j, dist = pos[r] - key;
          float& x = scores[n].x[2 * r + j];
          if (row + 8 * r >= rows || key >= end || dist >= window || (!draft && dist < 0))
            x = -CUDART_INF_F;
          else if constexpr (draft)
            x *= 0.08838834764831845f;
          else
            x = Round(Round(Round(x) * 0.08838834764831845f) +
                      (dist < 1024 ? Get(p.rel, query[r] * 1024 + dist) : 0.f));
          next = fmaxf(next, x);
        }
      }
      next = fmaxf(next, __shfl_xor_sync(~0u, next, 1));
      next = fmaxf(next, __shfl_xor_sync(~0u, next, 2));
      float safe = next == -CUDART_INF_F ? 0.f : next;
      old[r] = expf(peak[r] - safe);
      peak[r] = next;
      float sum = 0;
#pragma unroll
      for (int n = 0; n < 2; ++n) {
        float a = expf(scores[n].x[2 * r] - safe), b = expf(scores[n].x[2 * r + 1] - safe);
        sum += a + b;
        prob.x[n * 2 + r] = unsigned(__bfloat16_as_ushort(__float2bfloat16_rn(a))) |
                            (unsigned(__bfloat16_as_ushort(__float2bfloat16_rn(b))) << 16);
      }
      sum += __shfl_xor_sync(~0u, sum, 1);
      sum += __shfl_xor_sync(~0u, sum, 2);
      denom[r] = fmaf(denom[r], old[r], sum);
    }
#pragma unroll
    for (int c = 0; c < Columns; ++c) {
      FragB val;
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        int key = pair * 2 + k * 8, col = (column_base + c) * 8 + group;
        val.x[k] = __bfloat16_as_ushort(values[key][col]) |
                   (unsigned(__bfloat16_as_ushort(values[key + 1][col])) << 16);
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) acc[c].x[j] *= old[j / 2];
      MmaBf16(acc[c], prob, val);
    }
  }
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    if (row + r * 8 >= rows) continue;
    float* out = p.scores + (split * 8 * rows + query[r]) * FLINT_ATTENTION_PARTIAL;
    if (!pair && !column_base) {
      out[0] = peak[r];
      out[1] = denom[r];
    }
#pragma unroll
    for (int c = 0; c < Columns; ++c)
      if (denom[r]) {
        if (!(reinterpret_cast<uintptr_t>(p.scores) & 7)) {
          *reinterpret_cast<float2*>(out + 2 + (column_base + c) * 8 + pair * 2) =
              make_float2(acc[c].x[2 * r], acc[c].x[2 * r + 1]);
        } else {
          out[2 + (column_base + c) * 8 + pair * 2] = acc[c].x[2 * r];
          out[3 + (column_base + c) * 8 + pair * 2] = acc[c].x[2 * r + 1];
        }
      }
  }
}

__device__ unsigned Bf16Pair(float a, float b) {
  return __bfloat16_as_ushort(__float2bfloat16_rn(a)) |
         (unsigned(__bfloat16_as_ushort(__float2bfloat16_rn(b))) << 16);
}

__device__ unsigned SwaHalfPair(unsigned packed) {
  __nv_bfloat162_raw bits{uint16_t(packed), uint16_t(packed >> 16)};
  float2 x = __bfloat1622float2(__nv_bfloat162(bits));
  return HalfPair(x.x, x.y);
}

// XOR the vector column with the low row bits for conflict-free warp matrix loads.
template <int Keys>
struct alignas(16) PrefillKvTile {
  uint4 keys[Keys][16], values[Keys][16];
  __device__ static int Column(int r, int v) { return v ^ (r % 8); }
};

template <int Keys>
__device__ void LoadPrefillTile(PrefillKvTile<Keys>& tile, AttentionParams p, int start, int base,
                                int end) {
  auto copy = [&](int i, int slot, bool fresh, bool valid) {
    int r = i / 16, col = i % 16, dst = tile.Column(r, col);
    size_t ix = (size_t(slot) * 8 + blockIdx.x) * 16 + col;
    auto k = static_cast<const uint4*>(fresh ? p.k_new : p.cache_k);
    auto v = static_cast<const uint4*>(fresh ? p.v_new : p.cache_v);
    CopyAsync(&tile.keys[r][dst], k + ix, valid ? 16 : 0);
    CopyAsync(&tile.values[r][dst], v + ix, valid ? 16 : 0);
  };
  bool fresh = start >= base;
  int slot = fresh ? start - base : start % p.capacity;
  if (start + Keys <= end && (fresh || (start + Keys <= base && slot + Keys <= p.capacity))) {
#pragma unroll
    for (int i = threadIdx.x; i < Keys * 16; i += 128) copy(i, slot + i / 16, fresh, true);
    asm volatile("cp.async.commit_group;" ::: "memory");
    return;
  }

#pragma unroll
  for (int i = threadIdx.x; i < Keys * 16; i += 128) {
    int key = min(start + i / 16, end - 1);
    bool from_chunk = key >= base;
    copy(i, from_chunk ? key - base : key % p.capacity, from_chunk, start + i / 16 < end);
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ float PrefillExp2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

// Each group of eight lanes supplies one 8x8 matrix address. Two adjacent
// m16n8 instructions consume the four registers returned by a matrix load.
template <bool Transpose>
__device__ FragA LoadWideMatrix(const uint4* ptr) {
  FragA x;
  unsigned addr = __cvta_generic_to_shared(ptr);
  if constexpr (Transpose)
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(x.x[0]), "=r"(x.x[1]), "=r"(x.x[2]), "=r"(x.x[3])
                 : "r"(addr)
                 : "memory");
  else
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(x.x[0]), "=r"(x.x[1]), "=r"(x.x[2]), "=r"(x.x[3])
                 : "r"(addr)
                 : "memory");
  return x;
}

template <bool Half, int Keys>
__device__ void WideQK(FragC (&scores)[Keys / 8], const FragA (&queries)[8],
                       const PrefillKvTile<Keys>& t) {
  unsigned dots[Keys / 8][2]{};
  int lane = threadIdx.x % 32;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
#pragma unroll
    for (int n = 0; n < Keys / 8; n += 2) {
      int row = n * 8 + lane / 16 * 8 + lane % 8;
      auto b = LoadWideMatrix<false>(&t.keys[row][t.Column(row, 2 * k + lane / 8 % 2)]);
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        FragB key{{b.x[2 * i], b.x[2 * i + 1]}};
        if constexpr (Half)
          MmaHalf(dots[n + i], queries[k], key);
        else
          MmaBf16(scores[n + i], queries[k], key);
      }
    }
  }
  if constexpr (Half) {
#pragma unroll
    for (int n = 0; n < Keys / 8; ++n) {
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        float2 v = UnpackHalf(dots[n][r]);
        scores[n].x[2 * r] = v.x;
        scores[n].x[2 * r + 1] = v.y;
      }
    }
  }
}
template <int Keys>
__device__ void WidePV(FragC (&acc)[16], const FragA (&prob)[Keys / 16],
                       const PrefillKvTile<Keys>& t, const float (&old)[2]) {
  int lane = threadIdx.x % 32;
#pragma unroll
  for (int c = 0; c < 16; c += 2) {
    unsigned panel[2][2]{};
#pragma unroll
    for (int k = 0; k < Keys / 16; ++k) {
      int row = k * 16 + lane % 16;
      auto b = LoadWideMatrix<true>(&t.values[row][t.Column(row, c + lane / 16)]);
#pragma unroll
      for (int i = 0; i < 2; ++i) MmaHalf(panel[i], prob[k], {{b.x[2 * i], b.x[2 * i + 1]}});
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        float2 x = UnpackHalf(panel[i][r]);
        auto* dst = acc[c + i].x + 2 * r;
        dst[0] = fmaf(dst[0], old[r], x.x);
        dst[1] = fmaf(dst[1], old[r], x.y);
      }
    }
  }
}
// One half of a physical 64-token KV block. A 32-aligned start never crosses heads.
struct alignas(16) RawPrefillTile {
  unsigned k[32][16], v[32][16];
  uint8_t sk[32][8], sv[32][8];
};
__device__ void StageWide(RawPrefillTile& tile, Nvfp4AttentionParams p, int start, int end) {
  int tid = threadIdx.x;
  size_t base = PackedHead(start, blockIdx.x);
  if (tid < 128) {
    int row = tid / 4, col = tid % 4 * 4;
    auto offset = (base + row) * 16 + col;
    int bytes = start + row < end ? 16 : 0;
    CopyAsync(&tile.k[row][col], static_cast<const unsigned*>(p.cache_k) + offset, bytes);
    CopyAsync(&tile.v[row][col], static_cast<const unsigned*>(p.cache_v) + offset, bytes);
  }
  if (tid < 32) {
    int row = (tid % 16) * 2;
    auto src = static_cast<const uint8_t*>(tid < 16 ? p.scale_k : p.scale_v);
    CopyAsync(tid < 16 ? tile.sk[row] : tile.sv[row], src + (base + row) * 8,
              min(2, max(0, end - start - row)) * 8);
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
}
__device__ uint4 ExpandVector(unsigned packed, uint8_t scale) {
  unsigned h = ScalePair(scale);
  return make_uint4(HalfDequant(packed, h), HalfDequant(packed >> 8, h),
                    HalfDequant(packed >> 16, h), HalfDequant(packed >> 24, h));
}
template <bool Project>
__global__ void Nvfp4PrefillMmaWide(Nvfp4AttentionParams p, const void* table = nullptr,
                                    const void* rel_scale = nullptr) {
  constexpr int Rows = 64;
  __shared__ RawPrefillTile tiles[2];
  __shared__ PrefillKvTile<32> expanded;
  int base = Position(p.position, p.d_pos, p.pos_offset);
  int splits = LiveSplits(p, base, gridDim.z), split = blockIdx.z;
  if (split >= splits) return;
  int first = (gridDim.y - 1 - blockIdx.y) * Rows, lane = threadIdx.x % 32, group = lane / 4,
      pair = lane % 4;
  int row = first + (threadIdx.x / 32) * 16 + group;
  int end = base + min(p.tokens, (first + Rows - 1) / 3 + 1);
  FragA queries[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    FragA q = MakeQueryFragment(p, row, pair, k);
    // Scale Q by 1/8 before half accumulation. K retains its dequantized FP16 value.
#pragma unroll
    for (auto& x : q.x) asm("mul.rn.f16x2 %0,%0,%1;" : "+r"(x) : "r"(0x30003000u));
    queries[k] = q;
  }
  int query[2];
  float peak[2], denom[2];
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    int qr = row + 8 * r;
    query[r] = qr < p.tokens * 3 ? QueryIndex(qr) : -1;
    bool sink = !split && query[r] >= 0;
    peak[r] = sink ? Get(p.sink, query[r]) * kLog2e : -CUDART_INF_F;
    denom[r] = sink ? 1.f : 0.f;
  }
  constexpr int tile_keys = 32;
  B* bias_tile = nullptr;
  if constexpr (Project) bias_tile = WarpBias<tile_keys>();
  FragA rq{};
  if constexpr (Project) rq = RelativeQuery<true>(p.rel, rel_scale, row, p.tokens, base);
  const int last_pos = base + (first + threadIdx.x / 32 * 16 + 15) / 3;
  FragC acc[16]{};
  int start = 32 * split, stride = 32 * splits, stage = 0;
  if (start < end) StageWide(tiles[0], p, start, end);
  for (; start < end; start += stride, stage ^= 1) {
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    if (start + stride < end) StageWide(tiles[stage ^ 1], p, start + stride, end);
    const auto& t = tiles[stage];
#pragma unroll
    for (int i = threadIdx.x; i < 32 * 16; i += 128) {
      int row = i / 16, col = i % 16, dst = expanded.Column(row, col);
      expanded.keys[row][dst] = ExpandVector(t.k[row][col], t.sk[row][col / 2]);
      expanded.values[row][dst] = ExpandVector(t.v[row][col], t.sv[row][col / 2]);
    }
    __syncthreads();
    FragC scores[4]{};
    WideQK<true>(scores, queries, expanded);
    // The oldest query and newest key give the smallest distance in this CTA.
    bool near = start + tile_keys - 1 >= base + first / 3 - 1023;
    if constexpr (Project) {
      if (near) RelativeTile<tile_keys>(rq, table, last_pos - start, bias_tile);
    }
    bool interior = first + Rows <= p.tokens * 3 && start >= base + (first + Rows - 1) / 3 - 1023 &&
                    start + tile_keys - 1 <= base + first / 3;
    if (near) {
#pragma unroll
      for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int n = 0; n < 4; ++n)
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            auto& s = scores[n].x[2 * r + j];
            s *= 8.f * kDotScale;
            int dist = base + (row + 8 * r) / 3 - (start + n * 8 + pair * 2 + j);
            if (!interior && (dist < 0 || query[r] < 0))
              s = -CUDART_INF_F;
            else if (interior || dist < 1024)
              s +=
                  (Project
                       ? float(
                             bias_tile[(group + 8 * r) * (tile_keys + 8) + last_pos - start - dist])
                       : Get(p.rel, query[r] * 1024 + dist)) *
                  kLog2e;
          }
    } else {
#pragma unroll
      for (auto& score : scores)
#pragma unroll
        for (auto& x : score.x) x *= 8.f * kDotScale;
    }
    FragA prob[2];
    float old[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      float next = peak[r];
#pragma unroll
      for (int n = 0; n < 4; ++n) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          float& s = scores[n].x[2 * r + j];
          next = fmaxf(next, s);
        }
      }
      next = fmaxf(next, __shfl_xor_sync(~0u, next, 1));
      next = fmaxf(next, __shfl_xor_sync(~0u, next, 2));
      float safe = next == -CUDART_INF_F ? 0.f : next;
      old[r] = PrefillExp2(peak[r] - safe);
      peak[r] = next;
      float sum = 0.f;
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        float a = PrefillExp2(scores[n].x[2 * r] - safe),
              b = PrefillExp2(scores[n].x[2 * r + 1] - safe);
        sum += a + b;
        // Keep the FP16 PV sum finite and undo the scale once at the output.
        prob[n / 2].x[2 * (n % 2) + r] = HalfPair(0.25f * a, 0.25f * b);
      }
      sum += __shfl_xor_sync(~0u, sum, 1);
      sum += __shfl_xor_sync(~0u, sum, 2);
      denom[r] = fmaf(denom[r], old[r], sum);
    }
    WidePV(acc, prob, expanded, old);
  }
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    if (query[r] < 0) continue;
#pragma unroll
    for (int n = 0; n < 16; ++n)
      StorePair(p, splits, query[r], n * 8 + pair * 2, peak[r], denom[r],
                make_float2(4.f * acc[n].x[2 * r], 4.f * acc[n].x[2 * r + 1]));
  }
}

template <bool Project, bool HalfAccum, bool HalfQK = false>
__global__ void SwaPrefillMma(AttentionParams p, const void* table = nullptr,
                              const void* rel_scale = nullptr) {
  constexpr bool Wide = Project && HalfAccum;
  constexpr int Keys = Wide ? 64 : 32;
  __shared__ PrefillKvTile<Keys> tiles[Wide ? 1 : 2];
  // The latest query tiles have the most causal work at the start of a prompt.
  int lane = threadIdx.x % 32, pair = lane % 4, first = (gridDim.y - 1 - blockIdx.y) * 64;
  int row = first + threadIdx.x / 32 * 16 + lane / 4;
  int base = Position(p.position, p.d_pos, p.pos_offset);
  int begin = max(0, base + first / 3 + 1 - p.capacity);
  int end = base + min(p.tokens, (first + 63) / 3 + 1);
  int query[2], pos[2];
  FragA q[8]{};
  float peak[2], denom[2] = {1.f, 1.f};
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    int qr = row + 8 * r;
    query[r] = qr < p.tokens * 3 ? QueryIndex(qr) : -1;
    pos[r] = base + qr / 3;
    if constexpr (HalfAccum)
      peak[r] = query[r] >= 0 ? Get(p.sink, query[r]) * kLog2e : 0.f;
    else
      peak[r] = query[r] >= 0 ? Get(p.sink, query[r]) : 0.f;
    if (query[r] >= 0) {
      auto* input = static_cast<const unsigned*>(p.q) + query[r] * 64 + pair;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        q[k].x[r] = input[k * 8];
        q[k].x[r + 2] = input[k * 8 + 4];
      }
    }
  }
  if constexpr (HalfQK) {
#pragma unroll
    for (auto& fragment : q)
#pragma unroll
      for (auto& x : fragment.x) {
        x = SwaHalfPair(x);
        asm("mul.rn.f16x2 %0,%0,%1;" : "+r"(x) : "r"(0x30003000u));
      }
  }
  constexpr int tile_keys = Keys;
  B* bias_tile = nullptr;
  if constexpr (Project) bias_tile = WarpBias<tile_keys>();
  FragA rq{};
  if constexpr (Project) rq = RelativeQuery<false>(p.rel, rel_scale, row, p.tokens, base);
  const int last_pos = base + (first + threadIdx.x / 32 * 16 + 15) / 3;
  FragC acc[16]{};
  if constexpr (!Wide) LoadPrefillTile(tiles[0], p, begin, base, end);
  for (int start = begin, stage = 0; start < end; start += Keys, stage ^= 1) {
    // Wide tiles reuse one buffer. Each copy issuer converts its own vectors
    // after wait_group. The CTA barrier then publishes the converted tile.
    if constexpr (Wide) {
      __syncthreads();
      LoadPrefillTile(tiles[0], p, start, base, end);
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    auto& tile = tiles[Wide ? 0 : stage];
    if constexpr (Wide) {
#pragma unroll
      for (int i = threadIdx.x; i < Keys * 16; i += 128) {
        auto convert = [](uint4 v) {
          return make_uint4(SwaHalfPair(v.x), SwaHalfPair(v.y), SwaHalfPair(v.z), SwaHalfPair(v.w));
        };
        auto& v = tile.values[i / 16][tile.Column(i / 16, i % 16)];
        v = convert(v);
        if constexpr (HalfQK) {
          auto& k = tile.keys[i / 16][tile.Column(i / 16, i % 16)];
          k = convert(k);
        }
      }
    }
    __syncthreads();
    if (!Wide && start + Keys < end) LoadPrefillTile(tiles[stage ^ 1], p, start + Keys, base, end);
    FragC scores[Keys / 8]{};
    if constexpr (Wide) {
      WideQK<HalfQK>(scores, q, tile);
    } else {
#pragma unroll
      for (int k = 0; k < 8; ++k) {
#pragma unroll
        for (int n = 0; n < Keys / 8; ++n) {
          FragB key;
          int key_row = n * 8 + lane % 8;
          auto* ptr = &tile.keys[key_row][tile.Column(key_row, k * 2 + lane / 8 % 2)];
          asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                       : "=r"(key.x[0]), "=r"(key.x[1])
                       : "r"(uint32_t(__cvta_generic_to_shared(ptr)))
                       : "memory");
          MmaBf16(scores[n], q[k], key);
        }
      }
    }
    if constexpr (Project) RelativeTile<tile_keys>(rq, table, last_pos - start, bias_tile);
    FragA prob[Keys / 16], residual[Keys / 16];
    float old[2];
    // Wide scores use base-two units; exact scores keep the BF16 rounding points
    // and natural-exponential softmax of the reference.
    auto exponential = [](float x) {
      if constexpr (HalfAccum)
        return PrefillExp2(x);
      else
        return expf(x);
    };
    auto softmax = [&]<bool Interior>() {
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        float next = peak[r];
#pragma unroll
        for (int n = 0; n < Keys / 8; ++n) {
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            int dist = pos[r] - (start + n * 8 + pair * 2 + j);
            auto& score = scores[n].x[r * 2 + j];
            if (!Interior && (query[r] < 0 || dist < 0 || dist >= p.capacity))
              score = -CUDART_INF_F;
            else if constexpr (HalfAccum)
              score = score * ((HalfQK ? 8.f : 1.f) * 0.08838834764831845f * kLog2e) +
                      ((Interior || dist < 1024)
                           ? (Project ? float(bias_tile[(lane / 4 + 8 * r) * (tile_keys + 8) +
                                                        last_pos - start - dist])
                                      : Get(p.rel, query[r] * 1024 + dist))
                           : 0.f) *
                          kLog2e;
            else {
              float bias = (Interior || dist < 1024) ? Get(p.rel, query[r] * 1024 + dist) : 0.f;
              score = Round(Round(Round(score) * 0.08838834764831845f) + bias);
            }
            next = fmaxf(next, score);
          }
        }
        next = fmaxf(next, __shfl_xor_sync(~0u, next, 1));
        next = fmaxf(next, __shfl_xor_sync(~0u, next, 2));
        float safe = next == -CUDART_INF_F ? 0.f : next;
        old[r] = exponential(peak[r] - safe);
        peak[r] = next;
        float sum = 0.f;
#pragma unroll
        for (int n = 0; n < Keys / 8; ++n) {
          float a = exponential(scores[n].x[r * 2] - safe),
                b = exponential(scores[n].x[r * 2 + 1] - safe);
          sum += a + b;
          int index = (n % 2) * 2 + r;
          if constexpr (HalfAccum) {
            prob[n / 2].x[index] = HalfPair(0.25f * a, 0.25f * b);
          } else {
            prob[n / 2].x[index] = Bf16Pair(a, b);
            residual[n / 2].x[index] = Bf16Pair(a - Round(a), b - Round(b));
          }
        }
        sum += __shfl_xor_sync(~0u, sum, 1);
        sum += __shfl_xor_sync(~0u, sum, 2);
        denom[r] = fmaf(denom[r], old[r], sum);
      }
    };
    if (first + 63 < p.tokens * 3 && start >= base + (first + 63) / 3 + 1 - min(1024, p.capacity) &&
        start + Keys - 1 <= base + first / 3)
      softmax.template operator()<true>();
    else
      softmax.template operator()<false>();
    if constexpr (Wide)
      WidePV(acc, prob, tile, old);
    else {
#pragma unroll
      for (int c = 0; c < 16; ++c) {
        std::conditional_t<HalfAccum, unsigned[2], FragC> panel{};
#pragma unroll
        for (int k = 0; k < Keys / 16; ++k) {
          FragB value;
          int value_row = k * 16 + lane % 16;
          auto* ptr = &tile.values[value_row][tile.Column(value_row, c)];
          asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                       : "=r"(value.x[0]), "=r"(value.x[1])
                       : "r"(uint32_t(__cvta_generic_to_shared(ptr)))
                       : "memory");
          if constexpr (HalfAccum) {
            value = {{SwaHalfPair(value.x[0]), SwaHalfPair(value.x[1])}};
            MmaHalf(panel, prob[k], value);
          } else {
            MmaBf16(panel, residual[k], value);
            MmaBf16(panel, prob[k], value);
          }
        }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          float2 x;
          if constexpr (HalfAccum)
            x = UnpackHalf(panel[r]);
          else
            x = make_float2(panel.x[2 * r], panel.x[2 * r + 1]);
          acc[c].x[r * 2] = fmaf(acc[c].x[r * 2], old[r], x.x);
          acc[c].x[r * 2 + 1] = fmaf(acc[c].x[r * 2 + 1], old[r], x.y);
        }
      }
    }
  }
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    if (query[r] < 0) continue;
    const float output_scale = 4.f / denom[r];
    auto* out = static_cast<unsigned*>(p.y) + query[r] * 64 + pair;
#pragma unroll
    for (int c = 0; c < 16; ++c) {
      if constexpr (HalfAccum)
        out[4 * c] = Bf16Pair(acc[c].x[2 * r] * output_scale, acc[c].x[2 * r + 1] * output_scale);
      else
        out[4 * c] = Bf16Pair(acc[c].x[2 * r] / denom[r], acc[c].x[2 * r + 1] / denom[r]);
    }
  }
}

bool UseSwaPrefillMma(int tokens, int sliding, int match_batched_reductions) {
  return sliding && tokens > 8 && !match_batched_reductions;
}

template <Mode mode, class Params>
int LaunchFlash(Params p, int first, int splits, void* stream) {
  if (splits < 1 || splits > kMaxSplits) return cudaErrorInvalidValue;
  auto s = static_cast<cudaStream_t>(stream);
  if constexpr (mode == Mode::Target) {
    if (UseSwaPrefillMma(p.tokens, p.sliding, p.match_batched_reductions)) {
      dim3 grid(8, (3 * p.tokens + 63) / 64);
      if (p.tokens > kMaxExactPrefillTokens)
        SwaPrefillMma<false, true><<<grid, 128, 0, s>>>(p);
      else
        SwaPrefillMma<false, false><<<grid, 128, 0, s>>>(p);
      return cudaGetLastError();
    }
  }
  int rows = p.tokens < kQueryTile ? p.tokens : kQueryTile;
  dim3 grid(8, (p.tokens + kQueryTile - 1) / kQueryTile, splits);
  constexpr int group = mode == Mode::Draft ? 4 : 3;
  if (mode != Mode::Prewritten && p.sliding && p.tokens >= 2 && p.tokens <= 8 && splits > 1 &&
      !first && !p.match_batched_reductions)
    SwaDecodeMma<mode == Mode::Draft><<<dim3(8, 1, splits), 128, 0, s>>>(p);
  else
    Flash<mode><<<grid, rows * group * 32, 0, s>>>(p, first);
  auto status = cudaGetLastError();
  if (status || splits == 1) return status;
  Combine<false><<<dim3(8 * group, p.tokens), 128, 0, s>>>(p.scores, p.y, p.tokens, splits);
  return cudaGetLastError();
}
__global__ void Gate(GateMulParams p) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < p.count) Put(p.y, i, Get(p.x, i) * (1.f / (1.f + expf(-Get(p.gate, i)))));
}
}  // namespace
int flint_q_norm_clip(ClipParams p, void* s) {
  return LaunchClip(p, s, 24, 128, 22.627416997969522f);
}
int flint_k_l2_clip(ClipParams p, void* s) {
  p.scale = nullptr;
  p.log_scale = 0;
  return LaunchClip(p, s, 8, 128, 22.627416997969522f);
}
int flint_rel_norm_clip(ClipParams p, void* s) { return LaunchClip(p, s, 24, 16, 8.f); }
int flint_kv_cache_write(CacheParams p, void* s) {
  if (p.position < 0 || p.tokens < 1 || p.capacity < 1 ||
      (!p.sliding && p.position > p.capacity - p.tokens))
    return cudaErrorInvalidValue;
  int retained = p.tokens < p.capacity ? p.tokens : p.capacity;
  Cache<<<retained, 256, 0, static_cast<cudaStream_t>(s)>>>(p);
  return cudaGetLastError();
}
int flint_attention_splits(int capacity) { return capacity > 8192 ? kMaxSplits : 16; }
int flint_target_attention_splits(int capacity, int tokens, int sliding,
                                  int match_batched_reductions) {
  return UseSwaPrefillMma(tokens, sliding, match_batched_reductions)
             ? 1
             : flint_attention_splits(capacity);
}
int flint_bidirectional_attention(AttentionParams p, int first, int splits, void* s) {
  return LaunchFlash<Mode::Draft>(p, first, splits, s);
}
int flint_swa_verify_partials(AttentionParams p, int splits, void* stream) {
  if (p.tokens != 8 || !p.sliding || !p.scores || !p.k_new || !p.v_new || splits <= 1 ||
      splits > kMaxSplits || p.match_batched_reductions)
    return cudaErrorInvalidValue;
  SwaDecodeMma<false><<<dim3(8, 1, splits), 128, 0, static_cast<cudaStream_t>(stream)>>>(p);
  return cudaGetLastError();
}
int flint_swa_verify_combine(AttentionParams p, int splits, DenseAttentionInput dst, void* stream) {
  auto s = static_cast<cudaStream_t>(stream);
  if (dst.fragments)
    Combine<true><<<dim3(24, p.tokens), 128, 0, s>>>(p.scores, p.y, p.tokens, splits, dst);
  else
    Combine<false><<<dim3(24, p.tokens), 128, 0, s>>>(p.scores, p.y, p.tokens, splits);
  return cudaGetLastError();
}
int flint_attention_forward(AttentionParams p, void* s) {
  if (p.tokens < 1 || p.position < 0 || p.capacity < 1 ||
      (!p.sliding && p.position > p.capacity - p.tokens) || bool(p.k_new) != bool(p.v_new))
    return cudaErrorInvalidValue;
  if (!p.k_new) return LaunchFlash<Mode::Prewritten>(p, 0, 1, s);
  int splits =
      flint_target_attention_splits(p.capacity, p.tokens, p.sliding, p.match_batched_reductions);
  if (splits > 1 && !p.scores) return cudaErrorInvalidValue;
  return LaunchFlash<Mode::Target>(p, 0, splits, s);
}
int flint_gated_mul_sigmoid(GateMulParams p, void* s) {
  Gate<<<(p.count + 255) / 256, 256, 0, static_cast<cudaStream_t>(s)>>>(p);
  return cudaGetLastError();
}

int flint_kv_cache_write_nvfp4(Nvfp4CacheParams p, void* s) {
  if (!p.k || !p.v || !p.cache_k || !p.cache_v || !p.scale_k || !p.scale_v || p.tokens < 1 ||
      p.capacity < 1 || p.position < 0 || p.position > p.capacity - p.tokens)
    return cudaErrorInvalidValue;
  CacheNvfp4<<<dim3(p.tokens, 2), 128, 0, static_cast<cudaStream_t>(s)>>>(p);
  return cudaGetLastError();
}
int flint_kv_cache_dequant_nvfp4(const void* cache, const void* scale, void* out_bf16, int tokens,
                                 void* s) {
  if (!cache || !scale || !out_bf16 || tokens < 1) return cudaErrorInvalidValue;
  DequantNvfp4<<<tokens, 256, 0, static_cast<cudaStream_t>(s)>>>(cache, scale,
                                                                 static_cast<B*>(out_bf16));
  return cudaGetLastError();
}
int flint_attention_nvfp4_splits(int tokens, int capacity) {
  int tiles = 1 + (capacity - 1) / 64;
  if (tokens <= 8) return std::min(tiles, tokens == 1 ? kArSplits : kVerifySplits);
  int qtiles = (3 * tokens + 63) / 64;
  int limit = qtiles >= 6 ? kPrefillSplits
                          : std::max(kPrefillSplits, std::min(8, (11 + qtiles - 1) / qtiles));
  return std::min(tiles, PrefillLimit(capacity - tokens, limit));
}
static int ForwardNvfp4(Nvfp4AttentionParams p, DenseAttentionInput dst, void* s,
                        const void* table = nullptr, const void* rel_scale = nullptr) {
  if (!p.q || !p.cache_k || !p.cache_v || !p.scale_k || !p.scale_v || !p.rel || !p.sink || !p.y ||
      p.tokens < 1 || p.capacity < 1 || p.position < 0 || p.position > p.capacity - p.tokens)
    return cudaErrorInvalidValue;
  int bound = p.tokens > 8 && !p.d_pos ? p.position + p.tokens : p.capacity;
  int splits = flint_attention_nvfp4_splits(p.tokens, bound);
  if (splits > 1 && !p.scores) return cudaErrorInvalidValue;
  auto stream = static_cast<cudaStream_t>(s);
  if (table)
    Nvfp4PrefillMmaWide<true>
        <<<dim3(8, (3 * p.tokens + 63) / 64, splits), 128, 0, stream>>>(p, table, rel_scale);
  else if (p.tokens > kMaxExactPrefillTokens)
    Nvfp4PrefillMmaWide<false><<<dim3(8, (3 * p.tokens + 63) / 64, splits), 128, 0, stream>>>(p);
  else if (p.tokens > 8)
    Nvfp4PrefillMma<false, false><<<dim3(8, (3 * p.tokens + 63) / 64, splits), 128, 0, stream>>>(p);
  else if (p.tokens == 1 && !p.match_batched_reductions)
    Nvfp4DecodeT1<<<dim3(8, 1, splits), 256, 0, stream>>>(p);
  else
    Nvfp4DecodeMma<<<dim3(8, 1, splits), 128, 0, stream>>>(p);
  auto status = cudaGetLastError();
  if (status || splits == 1) return status;
  if (dst.fragments)
    CombineNvfp4<true><<<24 * p.tokens, 128, 0, stream>>>(p, splits, dst);
  else
    CombineNvfp4<false><<<24 * p.tokens, 128, 0, stream>>>(p, splits);
  return cudaGetLastError();
}
int flint_attention_forward_nvfp4(Nvfp4AttentionParams p, void* stream) {
  return ForwardNvfp4(p, {}, stream);
}
int flint_attention_verify_nvfp4_prepared(Nvfp4AttentionParams p, DenseAttentionInput dst,
                                          void* stream) {
  if (p.tokens != 8 || !p.scores || !dst.fragments || !dst.suh || !dst.gate)
    return cudaErrorInvalidValue;
  return ForwardNvfp4(p, dst, stream);
}

int flint_prefill_relative(AttentionParams p, const void* table, const void* rel_scale,
                           void* stream) {
  if (p.tokens <= kMaxExactPrefillTokens || !p.sliding || !p.rel || !table || !rel_scale ||
      !p.k_new || !p.v_new)
    return cudaErrorInvalidValue;
  SwaPrefillMma<true, true, false>
      <<<dim3(8, (3 * p.tokens + 63) / 64), 128, 0, static_cast<cudaStream_t>(stream)>>>(p, table,
                                                                                         rel_scale);
  return cudaGetLastError();
}
int flint_nvfp4_prefill_relative(Nvfp4AttentionParams p, const void* table, const void* rel_scale,
                                 void* stream) {
  if (p.tokens <= kMaxExactPrefillTokens || !table || !rel_scale) return cudaErrorInvalidValue;
  return ForwardNvfp4(p, {}, stream, table, rel_scale);
}
