#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "attention_ops.h"

namespace {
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

constexpr int kMaxExactPrefillTokens = 32;
constexpr float kNvfp4InvScaleShift = 0.0625f;
constexpr float kLog2e = 1.4426950408889634f;
constexpr float kDotScale = 0.08838834764831845f * kNvfp4InvScaleShift * kLog2e;

// Launch dimensions stay fixed during graph replay. Give each active split at least one tile.
__device__ inline int ActiveSplits(int length, int limit) {
  return min(limit, 1 + (length - 1) / 64);
}

__host__ __device__ inline int PrefillLimit(int position, int limit) {
  return position < 4096 ? 1 : (position < 8192 && limit > 2 ? 2 : limit);
}

__device__ inline int LiveSplits(Nvfp4AttentionParams p, int pos, int limit) {
  return ActiveSplits(pos + p.tokens, p.tokens > 8 ? PrefillLimit(pos, limit) : limit);
}

__device__ inline unsigned HalfPair(float x, float y) {
  __half2_raw h = __floats2half2_rn(x, y);
  return unsigned(h.x) | (unsigned(h.y) << 16);
}

__device__ inline float2 UnpackHalf(unsigned p) {
  return __half22float2(__half2_raw{uint16_t(p), uint16_t(p >> 16)});
}

__device__ inline unsigned ScalePair(uint8_t scale) {
  unsigned h;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"(uint16_t(scale * 257u)));
  return h;
}

__device__ inline unsigned HalfDequant(uint8_t data, unsigned scale) {
  unsigned h;
  asm("{ .reg .b8 b, unused; mov.b16 {b, unused}, %1; cvt.rn.f16x2.e2m1x2 %0, b;"
      " mul.rn.f16x2 %0, %0, %2; }"
      : "=&r"(h)
      : "h"(uint16_t(data)), "r"(scale));
  return h;
}

__device__ inline void StorePair(Nvfp4AttentionParams p, int splits, int query, int channel,
                                 float peak, float denom, float2 value) {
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

__device__ inline void CopyAsync(void* dst, const void* src, int valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(
                   uint32_t(__cvta_generic_to_shared(dst))),
               "l"(src), "r"(valid)
               : "memory");
}

template <int threads>
__device__ inline void StageTile(PackedTile& tile, Nvfp4AttentionParams p, int start, int length) {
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

struct FragA {
  unsigned x[4];
};

struct FragB {
  unsigned x[2];
};

struct FragC {
  float x[4];
};

__device__ inline void Mma(FragC& c, FragA a, FragB b) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32"
      " {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
      : "+f"(c.x[0]), "+f"(c.x[1]), "+f"(c.x[2]), "+f"(c.x[3])
      : "r"(a.x[0]), "r"(a.x[1]), "r"(a.x[2]), "r"(a.x[3]), "r"(b.x[0]), "r"(b.x[1]));
}

__device__ inline void MmaHalf(unsigned (&c)[2], FragA a, FragB b) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16"
      " {%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};"
      : "+r"(c[0]), "+r"(c[1])
      : "r"(a.x[0]), "r"(a.x[1]), "r"(a.x[2]), "r"(a.x[3]), "r"(b.x[0]), "r"(b.x[1]));
}

__device__ inline int QueryIndex(int row) { return row / 3 * 24 + blockIdx.x * 3 + row % 3; }

__device__ inline FragB KeyFragment(const PackedTile& t, int row, int k, int pair) {
  uint2 packed = *reinterpret_cast<const uint2*>(t.k.at(row, k * 8));
  unsigned scale = ScalePair(t.sk[row][k]);
  return {{HalfDequant(packed.x >> (8 * pair), scale), HalfDequant(packed.y >> (8 * pair), scale)}};
}

struct ValuePanels {
  FragB low, high;
};

// Transpose a 2x2 patch of half values between adjacent column groups. Each
// lane contributes both decoded channels and takes its other key from its peer.
__device__ inline unsigned TransposeValues(unsigned h, int odd) {
  unsigned other = __shfl_xor_sync(~0u, h, 4);
  return odd ? __byte_perm(other, h, 0x7632) : __byte_perm(h, other, 0x5410);
}

__device__ inline ValuePanels LoadValuePanels(const PackedTile& tile, int key, int block,
                                              int group) {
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
__device__ inline void AccumulatePV(FragC (&acc)[16], const FragA (&prob)[parts],
                                    const PackedTile& tile, int first, int pair, int group,
                                    const float (&old)[2]) {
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
}  // namespace

namespace flint::attn_detail {
int ForwardNvfp4(Nvfp4AttentionParams p, DenseAttentionInput dst, void* s,
                 const void* table = nullptr, const void* rel_scale = nullptr);
void LaunchNvfp4Prefill(Nvfp4AttentionParams p, int splits, cudaStream_t stream, const void* table,
                        const void* rel_scale);
}  // namespace flint::attn_detail
