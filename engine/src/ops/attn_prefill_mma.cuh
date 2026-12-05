#pragma once
#include "attn_scalar.cuh"

namespace flint::attn_detail {
__device__ inline void MmaBf16(FragC& c, FragA a, FragB b) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
      : "+f"(c.x[0]), "+f"(c.x[1]), "+f"(c.x[2]), "+f"(c.x[3])
      : "r"(a.x[0]), "r"(a.x[1]), "r"(a.x[2]), "r"(a.x[3]), "r"(b.x[0]), "r"(b.x[1]));
}

// Each quad owns four pairs of a 16-channel relative query. Reduce the squared
// norm in the same 8, 4, 2, 1 channel order as the standalone clip.
template <bool Full>
__device__ inline FragA RelativeQuery(const void* rel, const void* scale, int row, int tokens,
                                      int base) {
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
__device__ inline B* WarpBias() {
  __shared__ B tile[4][16][Keys + 8];
  return &tile[threadIdx.x / 32][0][0];
}

// Sixteen consecutive GQA rows span at most six query positions. The extra
// eight distances let each row select its own causal diagonal from the MMA.
template <int Keys>
__device__ inline void RelativeTile(FragA q, const void* weights, int max_dist, B* tile) {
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

// XOR the vector column with the low row bits for conflict-free warp matrix loads.
template <int Keys>
struct alignas(16) PrefillKvTile {
  uint4 keys[Keys][16], values[Keys][16];
  __device__ static int Column(int r, int v) { return v ^ (r % 8); }
};

__device__ inline float PrefillExp2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

// Each group of eight lanes supplies one 8x8 matrix address. Two adjacent
// m16n8 instructions consume the four registers returned by a matrix load.
template <bool Transpose>
__device__ inline FragA LoadWideMatrix(const uint4* ptr) {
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
__device__ inline void WideQK(FragC (&scores)[Keys / 8], const FragA (&queries)[8],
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
__device__ inline void WidePV(FragC (&acc)[16], const FragA (&prob)[Keys / 16],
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
}  // namespace flint::attn_detail
