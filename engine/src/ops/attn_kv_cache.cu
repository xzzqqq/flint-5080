#include <cuda_fp8.h>

#include "attn_common.cuh"
#include "row_reduction.cuh"

namespace {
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
