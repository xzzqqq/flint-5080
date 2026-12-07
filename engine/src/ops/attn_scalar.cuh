#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace flint::attn_detail {
using B = __nv_bfloat16;

__device__ inline float Get(const void* x, size_t i) {
  return __bfloat162float(static_cast<const B*>(x)[i]);
}

__device__ inline float Round(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

__device__ inline void Put(void* y, size_t i, float x) {
  static_cast<B*>(y)[i] = __float2bfloat16_rn(x);
}

__device__ inline int Position(int pos, const int32_t* ptr, int offset) {
  return ptr ? *ptr + offset : pos;
}

// Physical row within a plane: [time block][KV head][token in block].
__device__ inline size_t PackedHead(int token, int head) {
  return (size_t(token / 64) * 8 + head) * 64 + (token % 64);
}

// Eight lanes encode a block, one byte per lane. PTX packs its first operand high.
__device__ inline uint8_t PackPair(float even, float odd) {
  uint16_t result;
  asm("{ .reg .b8 b; cvt.rn.satfinite.e2m1x2.f32 b, %1, %2; mov.b16 %0, {b, 0}; }"
      : "=h"(result)
      : "f"(odd), "f"(even));
  return result;
}

__device__ inline __nv_bfloat162 DecodePair(uint8_t byte, float scale) {
  uint32_t pair;
  asm("{ .reg .b8 b, unused; mov.b16 {b, unused}, %1; cvt.rn.f16x2.e2m1x2 %0, b; }"
      : "=r"(pair)
      : "h"(uint16_t(byte)));
  float2 f = __half22float2(__half2_raw{uint16_t(pair), uint16_t(pair >> 16)});
  return __floats2bfloat162_rn(f.x * scale, f.y * scale);
}

inline constexpr int kMaxExactPrefillTokens = 32;
inline constexpr float kLog2e = 1.4426950408889634f;

__device__ inline unsigned HalfPair(float x, float y) {
  __half2_raw h = __floats2half2_rn(x, y);
  return unsigned(h.x) | (unsigned(h.y) << 16);
}

__device__ inline float2 UnpackHalf(unsigned p) {
  return __half22float2(__half2_raw{uint16_t(p), uint16_t(p >> 16)});
}

__device__ inline void CopyAsync(void* dst, const void* src, int valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(
                   uint32_t(__cvta_generic_to_shared(dst))),
               "l"(src), "r"(valid)
               : "memory");
}

__device__ inline void CopyAsyncFull(void* dst, const void* src) {
  asm volatile(
      "cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(uint32_t(__cvta_generic_to_shared(dst))),
      "l"(src)
      : "memory");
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

__device__ inline void MmaHalf(unsigned (&c)[2], FragA a, FragB b) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16"
      " {%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};"
      : "+r"(c[0]), "+r"(c[1])
      : "r"(a.x[0]), "r"(a.x[1]), "r"(a.x[2]), "r"(a.x[3]), "r"(b.x[0]), "r"(b.x[1]));
}

__device__ inline int QueryIndex(int row) { return row / 3 * 24 + blockIdx.x * 3 + row % 3; }
}  // namespace flint::attn_detail
