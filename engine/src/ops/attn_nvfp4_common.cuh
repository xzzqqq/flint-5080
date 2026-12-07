#pragma once
#include "attention_ops.h"
#include "attn_scalar.cuh"

namespace flint::attn_detail {
inline constexpr float kNvfp4InvScaleShift = 0.0625f;
inline constexpr float kDotScale = 0.08838834764831845f * kNvfp4InvScaleShift * kLog2e;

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

__device__ inline unsigned ScalePair(uint8_t scale) {
  unsigned h;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"(uint16_t(scale * 257u)));
  return h;
}

__device__ inline unsigned ScaleTwo(uint16_t pair) {
  unsigned h;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"(pair));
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

template <int threads, bool Full = false>
__device__ inline void StageTile(PackedTile& tile, Nvfp4AttentionParams p, int start, int length) {
  int tid = threadIdx.x;
  size_t base = PackedHead(start, blockIdx.x);
#pragma unroll
  for (int i = tid; i < 256; i += threads) {
    int row = i / 4, byte = (i % 4) * 16;
    size_t src = (base + row) * 64 + byte;
    if constexpr (Full) {
      CopyAsyncFull(tile.k.at(row, byte), static_cast<const uint8_t*>(p.cache_k) + src);
      CopyAsyncFull(tile.v.at(row, byte), static_cast<const uint8_t*>(p.cache_v) + src);
    } else {
      int valid = start + row < length ? 16 : 0;
      CopyAsync(tile.k.at(row, byte), static_cast<const uint8_t*>(p.cache_k) + src, valid);
      CopyAsync(tile.v.at(row, byte), static_cast<const uint8_t*>(p.cache_v) + src, valid);
    }
  }
  if (tid < 64) {
    int row = (tid % 32) * 2;
    auto* src = static_cast<const uint8_t*>(tid < 32 ? p.scale_k : p.scale_v);
    if constexpr (Full) {
      CopyAsyncFull(tid < 32 ? tile.sk[row] : tile.sv[row], src + (base + row) * 8);
    } else {
      int valid = min(2, max(0, length - start - row)) * 8;
      CopyAsync(tid < 32 ? tile.sk[row] : tile.sv[row], src + (base + row) * 8, valid);
    }
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ inline void Mma(FragC& c, FragA a, FragB b) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32"
      " {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
      : "+f"(c.x[0]), "+f"(c.x[1]), "+f"(c.x[2]), "+f"(c.x[3])
      : "r"(a.x[0]), "r"(a.x[1]), "r"(a.x[2]), "r"(a.x[3]), "r"(b.x[0]), "r"(b.x[1]));
}

__device__ inline FragB KeyFragment(const PackedTile& t, int row, int k, int pair) {
  uint2 packed = *reinterpret_cast<const uint2*>(t.k.at(row, k * 8));
  unsigned scale = ScalePair(t.sk[row][k]);
  return {{HalfDequant(packed.x >> (8 * pair), scale), HalfDequant(packed.y >> (8 * pair), scale)}};
}

__device__ inline void KeyFragmentPair(const PackedTile& t, int row, int kp, int pair, unsigned s0,
                                       unsigned s1, FragB& b0, FragB& b1) {
  uint4 packed = *reinterpret_cast<const uint4*>(t.k.at(row, kp * 16));
  const int sh = 8 * pair;
  b0 = {{HalfDequant(packed.x >> sh, s0), HalfDequant(packed.y >> sh, s0)}};
  b1 = {{HalfDequant(packed.z >> sh, s1), HalfDequant(packed.w >> sh, s1)}};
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

template <int parts>
__device__ inline void AccumulatePV(FragC (&acc)[16], const FragA (&prob)[parts],
                                    const PackedTile& tile, int first, int pair, int group,
                                    const float (&old)[2]) {
  const int odd = group & 1, g2 = group / 2;
#pragma unroll
  for (int bp = 0; bp < 4; ++bp) {
    unsigned sp[parts][2];
#pragma unroll
    for (int k = 0; k < parts; ++k) {
      int key = first + k * 16 + pair * 2;
      sp[k][0] = ScaleTwo(*reinterpret_cast<const uint16_t*>(&tile.sv[key + odd][bp * 2]));
      sp[k][1] = ScaleTwo(*reinterpret_cast<const uint16_t*>(&tile.sv[key + 8 + odd][bp * 2]));
    }
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const int block = bp * 2 + sub, byte = 8 * block;
      const unsigned perm = sub ? 0x3232u : 0x1010u;
      unsigned low[2]{}, high[2]{};
#pragma unroll
      for (int k = 0; k < parts; ++k) {
        int key = first + k * 16 + pair * 2;
        ValuePanels b;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          int row = key + 8 * i + odd;
          unsigned scale = __byte_perm(sp[k][i], sp[k][i], perm);
          b.low.x[i] = TransposeValues(HalfDequant(*tile.v.at(row, byte + g2), scale), odd);
          b.high.x[i] = TransposeValues(HalfDequant(*tile.v.at(row, byte + g2 + 4), scale), odd);
        }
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
}

void LaunchNvfp4Prefill(Nvfp4AttentionParams p, int splits, cudaStream_t stream, const void* table,
                        const void* rel_scale);
}  // namespace flint::attn_detail
