#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cub/block/block_radix_sort.cuh>

#include "dflash2_q4_ops.h"
#include "unembed_q2_ops.h"

namespace {
using B = __nv_bfloat16;
constexpr int kWidth = 2304;
constexpr int kBlockK = 128;
constexpr int kBlocks = kWidth / kBlockK;  // 18
constexpr int kWarps = 8;
constexpr int kTilesPerCta = 2;  // 2 * 128 = 256 vocab rows per CTA -> 782 CTAs
constexpr int kRowsPerCta = kWarps * 16 * kTilesPerCta;  // 256
constexpr int kTopPerCta = 4;                            // 782 * 4 = 3128 coarse candidates
constexpr int kRerankK = 256;
constexpr int kQ2DraftTokens = 7;
// Optimal 2-bit zero-mean Gaussian Lloyd-Max centroids:
//   00 -> +0.453125 (0x3EE8), 01 -> +1.5078125 (0x3FC1)
//   10 -> -0.453125 (0xBEE8), 11 -> -1.5078125 (0xBFC1)
constexpr float kLloydBoundary = 0.98046875f;

__device__ __forceinline__ uint32_t Unpack2Bf16(uint32_t nibble) {
  uint32_t lo = ((nibble & 1u) ? 0x3FC1u : 0x3EE8u) | ((nibble & 2u) << 14);
  uint32_t hi = ((nibble & 4u) ? 0x3FC1u : 0x3EE8u) | ((nibble & 8u) << 12);
  return lo | (hi << 16);
}

__device__ __forceinline__ float DecodeFp8(uint8_t bits) {
  __nv_fp8_e4m3 v;
  v.__x = bits;
  return float(v);
}

__device__ __forceinline__ float2 DecodeFp8Pair(uint16_t packed) {
  uint32_t h;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"(packed));
  __half2 hh = *reinterpret_cast<const __half2*>(&h);
  return __half22float2(hh);
}

__device__ __forceinline__ uint32_t OrderedFloatBits(float x) {
  uint32_t bits = __float_as_uint(x);
  return bits ^ ((bits & 0x80000000u) ? 0xffffffffu : 0x80000000u);
}

__global__ void BuildQ2FromFp8(Fp8MatrixView src, uint4* data_out, uint32_t* scale_out) {
  int tile = blockIdx.x * blockDim.y + threadIdx.y;
  int blk = blockIdx.y;
  int lane = threadIdx.x;
  if (tile * 16 >= src.n) return;

  __shared__ float sm_w[4][16][128];
  int widx = threadIdx.y;
  int group = lane / 4;
  int pair = lane % 4;

  int src_blocks = kWidth / src.block_k;
  for (int r = 0; r < 16; ++r) {
    int row = tile * 16 + r;
    const uint8_t* row_ptr = src.data + size_t(row) * kWidth + blk * kBlockK;
    for (int i = lane; i < kBlockK; i += 32) {
      int sb = (blk * kBlockK + i) / src.block_k;
      float sc = src.scale[size_t(row) * src_blocks + sb];
      sm_w[widx][r][i] = DecodeFp8(row_ptr[i]) * sc;
    }
  }
  __syncwarp();

  __shared__ float sm_std[4][16];
  for (int r = 0; r < 16; ++r) {
    float ss = 0.f;
#pragma unroll
    for (int i = lane; i < kBlockK; i += 32) {
      float v = sm_w[widx][r][i];
      ss = fmaf(v, v, ss);
    }
#pragma unroll
    for (int d = 16; d; d >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, d);
    if (!lane) sm_std[widx][r] = sqrtf(ss * (1.f / 128.f));
  }
  __syncwarp();

  auto quant = [](float v, float thresh) -> uint32_t {
    uint32_t sign = v < 0.f ? 2u : 0u;
    uint32_t mag = fabsf(v) > thresh ? 1u : 0u;
    return sign | mag;
  };
  auto pack_half = [&](int local_r, float thresh, int half_k) -> uint32_t {
    uint32_t word = 0;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      int k0 = half_k + pair * 16 + s * 4;
      uint32_t q0 = quant(sm_w[widx][local_r][k0], thresh);
      uint32_t q1 = quant(sm_w[widx][local_r][k0 + 1], thresh);
      uint32_t q2 = quant(sm_w[widx][local_r][k0 + 2], thresh);
      uint32_t q3 = quant(sm_w[widx][local_r][k0 + 3], thresh);
      uint32_t byte = q0 | (q1 << 2) | (q2 << 4) | (q3 << 6);
      word |= (byte << (8 * s));
    }
    return word;
  };

  float std0 = sm_std[widx][group];
  float std1 = sm_std[widx][group + 8];
  __nv_bfloat162 sc_pair = __floats2bfloat162_rn(std0, std1);
  float2 sc_f = __bfloat1622float2(sc_pair);
  float th0 = sc_f.x * kLloydBoundary;
  float th1 = sc_f.y * kLloydBoundary;

  uint4 packed;
  packed.x = pack_half(group, th0, 0);
  packed.y = pack_half(group, th0, 64);
  packed.z = pack_half(group + 8, th1, 0);
  packed.w = pack_half(group + 8, th1, 64);

  size_t tile_blk = size_t(tile) * kBlocks + blk;
  data_out[tile_blk * 32 + lane] = packed;
  if (pair == 0) {
    scale_out[tile_blk * 8 + group] = *reinterpret_cast<uint32_t*>(&sc_pair);
  }
}

__device__ __forceinline__ uint4 LoadCs(const uint4* ptr) {
  uint4 v;
  asm volatile("ld.global.cs.L2::128B.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

__device__ __forceinline__ void MmaBf16(float (&acc)[4], uint32_t a0, uint32_t a1, uint32_t a2,
                                        uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
      : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Stage 1: Stream 122 MB 2-bit unembed, compute 7-token logits for 256 rows/CTA (782 CTAs),
// emit top-2 per CTA per token -> 1564 coarse candidates per token.
__global__ void UnembedQ2CoarseTopK(const B* __restrict__ hidden, UnembedQ2View q2, int vocab,
                                    uint64_t* __restrict__ coarse_out) {
  int warp = threadIdx.x / 32;
  int lane = threadIdx.x % 32;
  int group = lane / 4;
  int pair = lane % 4;
  int x_row = min(group, kQ2DraftTokens - 1);
  const B* x_base = hidden + size_t(x_row) * kWidth + pair * 16;

  __shared__ float sm_scores[kQ2DraftTokens][128];
  __shared__ int sm_ids[128];

  float best_v[kTopPerCta] = {-1e30f, -1e30f, -1e30f, -1e30f};
  int best_id[kTopPerCta] = {0, 0, 0, 0};

#pragma unroll
  for (int sub = 0; sub < kTilesPerCta; ++sub) {
    // Stride 16-row tiles across gridDim.x so clustered frequent/ASCII vocab IDs spread across
    // CTAs!
    int tile = (sub * kWarps + warp) * gridDim.x + blockIdx.x;
    if (lane < 16) sm_ids[warp * 16 + lane] = tile * 16 + lane;
    int base_row = tile * 16;
    if (base_row < vocab) {
      size_t tile_base = size_t(tile) * kBlocks;
      uint4 cur = LoadCs(static_cast<const uint4*>(q2.data) + tile_base * 32 + lane);
      float acc[4] = {0.f, 0.f, 0.f, 0.f};

#pragma unroll 1
      for (int blk = 0; blk < kBlocks; ++blk) {
        uint4 nxt{};
        if (blk + 1 < kBlocks)
          nxt = LoadCs(static_cast<const uint4*>(q2.data) + (tile_base + blk + 1) * 32 + lane);
        uint32_t sc_raw = __ldg(q2.scale + (tile_base + blk) * 8 + group);
        float2 sc = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sc_raw));
        float bacc[4] = {0.f, 0.f, 0.f, 0.f};
        const B* xb = x_base + blk * kBlockK;

        auto run_half = [&](uint32_t w0, uint32_t w1, const B* xp) {
          const auto* xv = reinterpret_cast<const uint4*>(xp);
          uint4 x0 = xv[0], x1 = xv[1];
          uint32_t bx[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
          for (int s = 0; s < 4; ++s) {
            uint32_t a0 = Unpack2Bf16(w0 & 0xfu);
            uint32_t a2 = Unpack2Bf16((w0 >> 4) & 0xfu);
            uint32_t a1 = Unpack2Bf16(w1 & 0xfu);
            uint32_t a3 = Unpack2Bf16((w1 >> 4) & 0xfu);
            w0 >>= 8;
            w1 >>= 8;
            MmaBf16(bacc, a0, a1, a2, a3, bx[2 * s], bx[2 * s + 1]);
          }
        };
        run_half(cur.x, cur.z, xb);
        run_half(cur.y, cur.w, xb + 64);

        acc[0] = fmaf(bacc[0], sc.x, acc[0]);
        acc[1] = fmaf(bacc[1], sc.x, acc[1]);
        acc[2] = fmaf(bacc[2], sc.y, acc[2]);
        acc[3] = fmaf(bacc[3], sc.y, acc[3]);
        cur = nxt;
      }

#pragma unroll
      for (int j = 0; j < 4; ++j) {
        int local_col = warp * 16 + group + 8 * (j / 2);
        int col = base_row + group + 8 * (j / 2);
        int t = pair * 2 + (j & 1);
        if (t < kQ2DraftTokens) sm_scores[t][local_col] = col < vocab ? acc[j] : -1e30f;
      }
    } else {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        int local_col = warp * 16 + group + 8 * (j / 2);
        int t = pair * 2 + (j & 1);
        if (t < kQ2DraftTokens) sm_scores[t][local_col] = -1e30f;
      }
    }
    __syncthreads();

    if (warp < kQ2DraftTokens) {
      float v[4];
      int id[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        int off = lane + i * 32;
        v[i] = sm_scores[warp][off];
        id[i] = sm_ids[off];
      }
#pragma unroll
      for (int pick = 0; pick < kTopPerCta; ++pick) {
        float lv = v[0];
        int li = id[0], lslot = 0;
#pragma unroll
        for (int i = 1; i < 4; ++i) {
          if (v[i] > lv) {
            lv = v[i];
            li = id[i];
            lslot = i;
          }
        }
        float gv = lv;
        int gi = li;
#pragma unroll
        for (int d = 16; d; d >>= 1) {
          float pv = __shfl_xor_sync(0xffffffffu, gv, d);
          int pi = __shfl_xor_sync(0xffffffffu, gi, d);
          if (pv > gv || (pv == gv && pi < gi)) {
            gv = pv;
            gi = pi;
          }
        }
        if (li == gi) v[lslot] = -1e30f;
        if (gv > best_v[kTopPerCta - 1]) {
          int pos = kTopPerCta - 1;
          while (pos > 0 && gv > best_v[pos - 1]) {
            best_v[pos] = best_v[pos - 1];
            best_id[pos] = best_id[pos - 1];
            --pos;
          }
          best_v[pos] = gv;
          best_id[pos] = gi;
        }
      }
    }
    if (sub + 1 < kTilesPerCta) __syncthreads();
  }

  if (warp < kQ2DraftTokens && lane < kTopPerCta) {
    uint64_t key =
        (uint64_t(OrderedFloatBits(best_v[lane])) << 20) | ((~uint32_t(best_id[lane])) & 0x3ffffu);
    coarse_out[(size_t(warp) * gridDim.x + blockIdx.x) * kTopPerCta + lane] = key;
  }
}

// Batched C2 Stage 1: Stream 122 MB 2-bit unembed ONCE for two 7-token sequences (14 rows total).
__global__ void UnembedQ2CoarseTopKC2(const B* __restrict__ hidden0, const B* __restrict__ hidden1,
                                      UnembedQ2View q2, int vocab, uint64_t* __restrict__ out0,
                                      uint64_t* __restrict__ out1) {
  int warp = threadIdx.x / 32;
  int lane = threadIdx.x % 32;
  int group = lane / 4;
  int pair = lane % 4;
  int x_row = min(group, kQ2DraftTokens - 1);
  const B* x0_base = hidden0 + size_t(x_row) * kWidth + pair * 16;
  const B* x1_base = hidden1 + size_t(x_row) * kWidth + pair * 16;

  __shared__ float sm_scores[2][kQ2DraftTokens][128];
  __shared__ int sm_ids[128];

  float best_v[2][kTopPerCta];
  int best_id[2][kTopPerCta];
#pragma unroll
  for (int b = 0; b < 2; ++b) {
#pragma unroll
    for (int k = 0; k < kTopPerCta; ++k) {
      best_v[b][k] = -1e30f;
      best_id[b][k] = 0;
    }
  }

#pragma unroll
  for (int sub = 0; sub < kTilesPerCta; ++sub) {
    int tile = (sub * kWarps + warp) * gridDim.x + blockIdx.x;
    if (lane < 16) sm_ids[warp * 16 + lane] = tile * 16 + lane;
    int base_row = tile * 16;
    if (base_row < vocab) {
      size_t tile_base = size_t(tile) * kBlocks;
      uint4 cur = LoadCs(static_cast<const uint4*>(q2.data) + tile_base * 32 + lane);
      float acc0[4] = {0.f, 0.f, 0.f, 0.f};
      float acc1[4] = {0.f, 0.f, 0.f, 0.f};

#pragma unroll 1
      for (int blk = 0; blk < kBlocks; ++blk) {
        uint4 nxt{};
        if (blk + 1 < kBlocks)
          nxt = LoadCs(static_cast<const uint4*>(q2.data) + (tile_base + blk + 1) * 32 + lane);
        uint32_t sc_raw = __ldg(q2.scale + (tile_base + blk) * 8 + group);
        float2 sc = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sc_raw));
        float bacc0[4] = {0.f, 0.f, 0.f, 0.f};
        float bacc1[4] = {0.f, 0.f, 0.f, 0.f};
        const B* xb0 = x0_base + blk * kBlockK;
        const B* xb1 = x1_base + blk * kBlockK;

        auto run_half = [&](uint32_t w0, uint32_t w1, const B* xp0, const B* xp1) {
          const auto* xv0 = reinterpret_cast<const uint4*>(xp0);
          const auto* xv1 = reinterpret_cast<const uint4*>(xp1);
          uint4 r0a = xv0[0], r0b = xv0[1];
          uint4 r1a = xv1[0], r1b = xv1[1];
          uint32_t bx0[8] = {r0a.x, r0a.y, r0a.z, r0a.w, r0b.x, r0b.y, r0b.z, r0b.w};
          uint32_t bx1[8] = {r1a.x, r1a.y, r1a.z, r1a.w, r1b.x, r1b.y, r1b.z, r1b.w};
#pragma unroll
          for (int s = 0; s < 4; ++s) {
            uint32_t a0 = Unpack2Bf16(w0 & 0xfu);
            uint32_t a2 = Unpack2Bf16((w0 >> 4) & 0xfu);
            uint32_t a1 = Unpack2Bf16(w1 & 0xfu);
            uint32_t a3 = Unpack2Bf16((w1 >> 4) & 0xfu);
            w0 >>= 8;
            w1 >>= 8;
            MmaBf16(bacc0, a0, a1, a2, a3, bx0[2 * s], bx0[2 * s + 1]);
            MmaBf16(bacc1, a0, a1, a2, a3, bx1[2 * s], bx1[2 * s + 1]);
          }
        };
        run_half(cur.x, cur.z, xb0, xb1);
        run_half(cur.y, cur.w, xb0 + 64, xb1 + 64);

        acc0[0] = fmaf(bacc0[0], sc.x, acc0[0]);
        acc0[1] = fmaf(bacc0[1], sc.x, acc0[1]);
        acc0[2] = fmaf(bacc0[2], sc.y, acc0[2]);
        acc0[3] = fmaf(bacc0[3], sc.y, acc0[3]);
        acc1[0] = fmaf(bacc1[0], sc.x, acc1[0]);
        acc1[1] = fmaf(bacc1[1], sc.x, acc1[1]);
        acc1[2] = fmaf(bacc1[2], sc.y, acc1[2]);
        acc1[3] = fmaf(bacc1[3], sc.y, acc1[3]);
        cur = nxt;
      }

#pragma unroll
      for (int j = 0; j < 4; ++j) {
        int local_col = warp * 16 + group + 8 * (j / 2);
        int col = base_row + group + 8 * (j / 2);
        int t = pair * 2 + (j & 1);
        if (t < kQ2DraftTokens) {
          sm_scores[0][t][local_col] = col < vocab ? acc0[j] : -1e30f;
          sm_scores[1][t][local_col] = col < vocab ? acc1[j] : -1e30f;
        }
      }
    } else {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        int local_col = warp * 16 + group + 8 * (j / 2);
        int t = pair * 2 + (j & 1);
        if (t < kQ2DraftTokens) {
          sm_scores[0][t][local_col] = -1e30f;
          sm_scores[1][t][local_col] = -1e30f;
        }
      }
    }
    __syncthreads();

    if (warp < kQ2DraftTokens) {
#pragma unroll
      for (int b = 0; b < 2; ++b) {
        float v[4];
        int id[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          int off = lane + i * 32;
          v[i] = sm_scores[b][warp][off];
          id[i] = sm_ids[off];
        }
#pragma unroll
        for (int pick = 0; pick < kTopPerCta; ++pick) {
          float lv = v[0];
          int li = id[0], lslot = 0;
#pragma unroll
          for (int i = 1; i < 4; ++i) {
            if (v[i] > lv) {
              lv = v[i];
              li = id[i];
              lslot = i;
            }
          }
          float gv = lv;
          int gi = li;
#pragma unroll
          for (int d = 16; d; d >>= 1) {
            float pv = __shfl_xor_sync(0xffffffffu, gv, d);
            int pi = __shfl_xor_sync(0xffffffffu, gi, d);
            if (pv > gv || (pv == gv && pi < gi)) {
              gv = pv;
              gi = pi;
            }
          }
          if (li == gi) v[lslot] = -1e30f;
          if (gv > best_v[b][kTopPerCta - 1]) {
            int pos = kTopPerCta - 1;
            while (pos > 0 && gv > best_v[b][pos - 1]) {
              best_v[b][pos] = best_v[b][pos - 1];
              best_id[b][pos] = best_id[b][pos - 1];
              --pos;
            }
            best_v[b][pos] = gv;
            best_id[b][pos] = gi;
          }
        }
      }
    }
    if (sub + 1 < kTilesPerCta) __syncthreads();
  }

  if (warp < kQ2DraftTokens && lane < kTopPerCta) {
    uint64_t k0 = (uint64_t(OrderedFloatBits(best_v[0][lane])) << 20) |
                  ((~uint32_t(best_id[0][lane])) & 0x3ffffu);
    uint64_t k1 = (uint64_t(OrderedFloatBits(best_v[1][lane])) << 20) |
                  ((~uint32_t(best_id[1][lane])) & 0x3ffffu);
    size_t idx = (size_t(warp) * gridDim.x + blockIdx.x) * kTopPerCta + lane;
    out0[idx] = k0;
    out1[idx] = k1;
  }
}

// Stage 2a: 7 CTAs, radix-sort 1564 coarse keys -> top-128 candidate IDs per token.
__global__ void CoarseSelectTop128(const uint64_t* __restrict__ coarse_in, int coarse_count,
                                   int* __restrict__ top_ids) {
  using Sort = cub::BlockRadixSort<uint64_t, 256, 13>;
  __shared__ typename Sort::TempStorage sort_tmp;
  int t = blockIdx.x;
  int tid = threadIdx.x;
  uint64_t keys[13];
  const uint64_t* in = coarse_in + size_t(t) * coarse_count;
#pragma unroll
  for (int i = 0; i < 13; ++i) {
    int idx = tid * 13 + i;
    keys[i] = idx < coarse_count ? in[idx] : 0ull;
  }
  Sort(sort_tmp).SortDescendingBlockedToStriped(keys, 0, 52);
  if (tid < kRerankK) top_ids[t * kRerankK + tid] = (~uint32_t(keys[0])) & 0x3ffffu;
}

// Stage 2b: Parallel FP8 re-rank across ALL 84 SMs!
// Grid = (16, 7) = 112 CTAs, 256 threads (8 warps = 1 warp per candidate, 8 candidates/CTA).
// Each warp loads 16 FP8 bytes/lane with 128-bit uint4 + hardware cvt.rn.f16x2.e4m3x2!
__global__ void Fp8RerankScore128(const B* __restrict__ hidden, Fp8MatrixView fp8,
                                  const int* __restrict__ top_ids,
                                  uint64_t* __restrict__ exact_out) {
  int t = blockIdx.y;
  int warp = threadIdx.x / 32;
  int lane = threadIdx.x % 32;
  int cand = blockIdx.x * 8 + warp;

  __shared__ B sm_h[kWidth];
  const uint4* h_src = reinterpret_cast<const uint4*>(hidden + size_t(t) * kWidth);
  uint4* h_dst = reinterpret_cast<uint4*>(sm_h);
  for (int i = threadIdx.x; i < kWidth / 8; i += 256) h_dst[i] = h_src[i];
  __syncthreads();

  int vid = top_ids[t * kRerankK + cand];
  if (vid < 0 || vid >= fp8.n) {
    if (lane == 0) {
      uint32_t ord = OrderedFloatBits(-1e30f);
      exact_out[t * kRerankK + cand] = (uint64_t(ord) << 18) | (uint64_t(~0u) & 0x3ffffu);
    }
    return;
  }
  const uint8_t* wrow = fp8.data + size_t(vid) * kWidth;
  int src_blocks = kWidth / fp8.block_k;
  const float* srow = fp8.scale + size_t(vid) * src_blocks;

  float acc = 0.f;
  if (fp8.block_k == 128) {
    // Process 2 blocks (256 elements = 8 bytes/lane = uint2) or 4 blocks (512 elements = 16
    // bytes/lane = uint4)! 16 lanes = 128 elements (8 bytes/lane = uint2)! So half-warp (lanes
    // 0..15) does blk, lanes 16..31 do blk+1!
#pragma unroll 1
    for (int blk2 = 0; blk2 < 18; blk2 += 2) {
      int half = lane >> 4;
      int hlane = lane & 15;
      int blk = blk2 + half;
      int off = blk * 128 + hlane * 8;
      uint2 w8 = *reinterpret_cast<const uint2*>(wrow + off);
      uint4 h8 = *reinterpret_cast<const uint4*>(sm_h + off);
      const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&h8);
      float dot = 0.f;
      uint32_t ws[2] = {w8.x, w8.y};
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        float2 w0 = DecodeFp8Pair(uint16_t(ws[p] & 0xffffu));
        float2 w1 = DecodeFp8Pair(uint16_t(ws[p] >> 16));
        float2 f0 = __bfloat1622float2(hb[p * 2]);
        float2 f1 = __bfloat1622float2(hb[p * 2 + 1]);
        dot = fmaf(w0.x, f0.x, dot);
        dot = fmaf(w0.y, f0.y, dot);
        dot = fmaf(w1.x, f1.x, dot);
        dot = fmaf(w1.y, f1.y, dot);
      }
#pragma unroll
      for (int d = 8; d; d >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, d, 16);
      acc = fmaf(dot, srow[blk], acc);
    }
    // Combine half-warp 0 (even blocks) + half-warp 1 (odd blocks)
    acc += __shfl_xor_sync(0xffffffffu, acc, 16);
  } else {
    // block_k == 64: 8 lanes = 64 elements (8 bytes/lane = uint2) -> 4 blocks per warp iteration!
    for (int blk4 = 0; blk4 < 36; blk4 += 4) {
      int q = lane >> 3;
      int qlane = lane & 7;
      int blk = blk4 + q;
      int off = blk * 64 + qlane * 8;
      uint2 w8 = *reinterpret_cast<const uint2*>(wrow + off);
      uint4 h8 = *reinterpret_cast<const uint4*>(sm_h + off);
      const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&h8);
      float dot = 0.f;
      uint32_t ws[2] = {w8.x, w8.y};
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        float2 w0 = DecodeFp8Pair(uint16_t(ws[p] & 0xffffu));
        float2 w1 = DecodeFp8Pair(uint16_t(ws[p] >> 16));
        float2 f0 = __bfloat1622float2(hb[p * 2]);
        float2 f1 = __bfloat1622float2(hb[p * 2 + 1]);
        dot = fmaf(w0.x, f0.x, dot);
        dot = fmaf(w0.y, f0.y, dot);
        dot = fmaf(w1.x, f1.x, dot);
        dot = fmaf(w1.y, f1.y, dot);
      }
#pragma unroll
      for (int d = 4; d; d >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, d, 8);
      acc = fmaf(dot, srow[blk], acc);
    }
    acc += __shfl_xor_sync(0xffffffffu, acc, 8);
    acc += __shfl_xor_sync(0xffffffffu, acc, 16);
  }

  if (!lane) {
    B rounded = __float2bfloat16_rn(acc);
    unsigned bits = __bfloat16_as_ushort(rounded);
    if ((bits & 0x7fffu) == 0) bits = 0;
    unsigned ordered = bits ^ ((bits & 0x8000u) ? 0xffffu : 0x8000u);
    exact_out[t * kRerankK + cand] = (uint64_t(ordered) << 18) | ((~uint32_t(vid)) & 0x3ffffu);
  }
}

// Stage 2c: 7 warps (1 warp per token) extract exact top-16 out of 128 scored candidates.
__global__ void Fp8RerankTop16(const uint64_t* __restrict__ exact_in, ForwardDraftResult* result,
                               float* unary) {
  int t = blockIdx.x;
  int lane = threadIdx.x;
  constexpr int kPerLane = kRerankK / 32;
  uint64_t v[kPerLane];
#pragma unroll
  for (int i = 0; i < kPerLane; ++i) v[i] = exact_in[t * kRerankK + lane + i * 32];
  for (int rank = 0; rank < 16; ++rank) {
    uint64_t lv = v[0];
    int lslot = 0;
#pragma unroll
    for (int i = 1; i < kPerLane; ++i) {
      if (v[i] > lv) {
        lv = v[i];
        lslot = i;
      }
    }
    uint64_t gv = lv;
#pragma unroll
    for (int d = 16; d; d >>= 1) gv = max(gv, __shfl_xor_sync(0xffffffffu, gv, d));
    if (lv == gv) v[lslot] = 0ull;
    if (!lane) {
      int id = (~uint32_t(gv)) & 0x3ffffu;
      unsigned ordered = uint32_t(gv >> 18);
      unsigned bits = ordered ^ ((ordered & 0x8000u) ? 0x8000u : 0xffffu);
      B bf = __ushort_as_bfloat16(uint16_t(bits));
      result->candidate_ids[t * 16 + rank] = id;
      unary[t * 16 + rank] = float(bf);
    }
  }
}
constexpr int kQ4BlockK = 64;
// 16-level unit-variance Gaussian Lloyd-Max (NF4) centroids rounded to exact BF16 values.
__device__ __constant__ float kNf4Centroid[16] = {
    -2.734375f,    -2.0625f,       -1.6171875f,   -1.2578125f,  -0.94140625f, -0.65625f,
    -0.388671875f, -0.1279296875f, 0.1279296875f, 0.388671875f, 0.65625f,     0.94140625f,
    1.2578125f,    1.6171875f,     2.0625f,       2.734375f,
};
__device__ __constant__ float kNf4Mid[15] = {
    -2.3984375f,    -1.83984375f,    -1.4375f, -1.099609375f,  -0.798828125f,
    -0.5224609375f, -0.25830078125f, 0.0f,     0.25830078125f, 0.5224609375f,
    0.798828125f,   1.099609375f,    1.4375f,  1.83984375f,    2.3984375f,
};

__device__ __forceinline__ int QuantizeNf4Code(float y) {
  int lo = 0, hi = 15;
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    int mid = (lo + hi) >> 1;
    if (y > kNf4Mid[mid])
      lo = mid + 1;
    else
      hi = mid;
  }
  return lo;
}

// Build MMA-swizzled NF4-g16 (16-level Gaussian Lloyd-Max, per-16 BF16 ALS-optimal scale)
// from an FP8 E4M3 matrix on GPU at load time.
__global__ void BuildQ4FromFp8(Fp8MatrixView src, uint4* data_out, uint4* scale_out) {
  int tile = blockIdx.x * blockDim.y + threadIdx.y;
  int blk = blockIdx.y;
  int lane = threadIdx.x;
  if (tile * 16 >= src.n) return;

  __shared__ float sm_w[4][16][64];
  __shared__ float sm_sc[4][16][4];
  int widx = threadIdx.y;
  int group = lane / 4;
  int pair = lane % 4;
  int src_blocks = src.k / src.block_k;

  for (int r = 0; r < 16; ++r) {
    int row = tile * 16 + r;
    const uint8_t* row_ptr = src.data + size_t(row) * src.k + blk * kQ4BlockK;
    for (int i = lane; i < kQ4BlockK; i += 32) {
      int sb = (blk * kQ4BlockK + i) / src.block_k;
      float sc = src.scale[size_t(row) * src_blocks + sb];
      sm_w[widx][r][i] = DecodeFp8(row_ptr[i]) * sc;
    }
  }
  __syncwarp();

  // 16 rows x 4 steps = 64 sub-blocks of 16 weights each (k = p*16 + s*4 + j).
  // Each lane optimizes 2 sub-blocks independently with 3-init x 2-step closed-form ALS.
  for (int sb = lane; sb < 64; sb += 32) {
    int r = sb >> 2;
    int s = sb & 3;
    float vals[16];
    float ss = 0.f;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float v = sm_w[widx][r][p * 16 + s * 4 + j];
        vals[p * 4 + j] = v;
        ss = fmaf(v, v, ss);
      }
    }
    float rms = sqrtf(ss * (1.f / 16.f));
    if (rms <= 1e-12f) {
      sm_sc[widx][r][s] = 1e-12f;
      continue;
    }
    constexpr float kInits[3] = {0.75f, 1.0f, 1.30f};
    float best_err = 1e30f;
    float best_sc = rms;
#pragma unroll
    for (int init = 0; init < 3; ++init) {
      float sc = rms * kInits[init];
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        float inv = 1.f / sc;
        float num = 0.f, den = 0.f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          float c = kNf4Centroid[QuantizeNf4Code(vals[i] * inv)];
          num = fmaf(vals[i], c, num);
          den = fmaf(c, c, den);
        }
        if (den > 0.f && num > 0.f) sc = num / den;
      }
      float sc_bf = __bfloat162float(__float2bfloat16_rn(sc));
      if (sc_bf <= 0.f) sc_bf = sc;
      float inv = 1.f / sc_bf;
      float err = 0.f;
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        float c = kNf4Centroid[QuantizeNf4Code(vals[i] * inv)];
        float d = vals[i] - c * sc_bf;
        err = fmaf(d, d, err);
      }
      if (err < best_err) {
        best_err = err;
        best_sc = sc_bf;
      }
    }
    sm_sc[widx][r][s] = best_sc;
  }
  __syncwarp();

  uint32_t sc_words[4];
  float inv0[4], inv1[4];
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    __nv_bfloat162 sc_pair =
        __floats2bfloat162_rn(sm_sc[widx][group][s], sm_sc[widx][group + 8][s]);
    sc_words[s] = *reinterpret_cast<uint32_t*>(&sc_pair);
    float2 sc_f = __bfloat1622float2(sc_pair);
    inv0[s] = sc_f.x > 0.f ? (1.f / sc_f.x) : 0.f;
    inv1[s] = sc_f.y > 0.f ? (1.f / sc_f.y) : 0.f;
  }

  auto pack_word = [&](int local_r, const float (&inv)[4], int s_base) -> uint32_t {
    uint32_t word = 0;
#pragma unroll
    for (int s = 0; s < 2; ++s) {
      int step = s_base + s;
      int k0 = pair * 16 + step * 4;
      float iv = inv[step];
      uint32_t q0 = uint32_t(QuantizeNf4Code(sm_w[widx][local_r][k0] * iv));
      uint32_t q1 = uint32_t(QuantizeNf4Code(sm_w[widx][local_r][k0 + 1] * iv));
      uint32_t q2 = uint32_t(QuantizeNf4Code(sm_w[widx][local_r][k0 + 2] * iv));
      uint32_t q3 = uint32_t(QuantizeNf4Code(sm_w[widx][local_r][k0 + 3] * iv));
      uint32_t p16 = q0 | (q1 << 4) | (q2 << 8) | (q3 << 12);
      word |= (p16 << (16 * s));
    }
    return word;
  };

  uint4 packed;
  packed.x = pack_word(group, inv0, 0);
  packed.y = pack_word(group, inv0, 2);
  packed.z = pack_word(group + 8, inv1, 0);
  packed.w = pack_word(group + 8, inv1, 2);

  int num_blocks = src.k / kQ4BlockK;
  size_t tile_blk = size_t(tile) * num_blocks + blk;
  data_out[tile_blk * 32 + lane] = packed;
  if (pair == 0) {
    scale_out[tile_blk * 8 + group] =
        make_uint4(sc_words[0], sc_words[1], sc_words[2], sc_words[3]);
  }
}

}  // namespace

size_t flint_unembed_q2_data_bytes(int n, int k) {
  int tiles = (n + 15) / 16;
  int blocks = k / kBlockK;
  return size_t(tiles) * blocks * 32 * sizeof(uint4);
}
size_t flint_unembed_q2_scale_bytes(int n, int k) {
  int tiles = (n + 15) / 16;
  int blocks = k / kBlockK;
  return size_t(tiles) * blocks * 8 * sizeof(uint32_t);
}
size_t flint_unembed_q2_scratch_bytes(int vocab) {
  int ctas = (vocab + kRowsPerCta - 1) / kRowsPerCta;
  size_t coarse_bytes = size_t(kQ2DraftTokens) * ctas * kTopPerCta * sizeof(uint64_t);
  size_t aux_bytes = size_t(kQ2DraftTokens) * kRerankK * (sizeof(int) + sizeof(uint64_t)) + 256;
  return coarse_bytes + aux_bytes;
}

int flint_unembed_q2_build_from_fp8(Fp8MatrixView src, void* data_out, void* scale_out,
                                    void* stream) {
  if (!src.data || !src.scale || !data_out || !scale_out || src.n <= 0 || (src.n % 16) != 0 ||
      src.k != kWidth || (src.block_k != 128 && src.block_k != 64))
    return cudaErrorInvalidValue;
  int tiles = (src.n + 15) / 16;
  dim3 grid((tiles + 3) / 4, kBlocks);
  dim3 block(32, 4);
  BuildQ2FromFp8<<<grid, block, 0, static_cast<cudaStream_t>(stream)>>>(
      src, static_cast<uint4*>(data_out), static_cast<uint32_t*>(scale_out));
  return cudaGetLastError();
}

int flint_dflash2_unembed_q2_rerank(const void* hidden_bf16, UnembedQ2View q2, Fp8MatrixView fp8,
                                    int vocab, void* coarse_scratch, ForwardDraftResult* result,
                                    float* unary, void* stream) {
  if (!hidden_bf16 || !q2.data || !q2.scale || !fp8.data || !fp8.scale || !coarse_scratch ||
      !result || !unary || q2.k != kWidth || fp8.k != kWidth || vocab < 1 || vocab > q2.n ||
      vocab > fp8.n || (q2.n % 16) != 0 || (fp8.block_k != 128 && fp8.block_k != 64))
    return cudaErrorInvalidValue;
  auto s = static_cast<cudaStream_t>(stream);
  int ctas = (vocab + kRowsPerCta - 1) / kRowsPerCta;
  int coarse_count = ctas * kTopPerCta;
  if (coarse_count > 256 * 13) return cudaErrorInvalidValue;
  auto* coarse = static_cast<uint64_t*>(coarse_scratch);
  auto* exact = coarse + size_t(kQ2DraftTokens) * coarse_count;
  auto* top_ids = reinterpret_cast<int*>(exact + size_t(kQ2DraftTokens) * kRerankK);

  UnembedQ2CoarseTopK<<<ctas, 256, 0, s>>>(static_cast<const B*>(hidden_bf16), q2, vocab, coarse);
  if (auto e = cudaGetLastError()) return e;
  CoarseSelectTop128<<<kQ2DraftTokens, 256, 0, s>>>(coarse, coarse_count, top_ids);
  if (auto e = cudaGetLastError()) return e;
  Fp8RerankScore128<<<dim3(kRerankK / 8, kQ2DraftTokens), 256, 0, s>>>(
      static_cast<const B*>(hidden_bf16), fp8, top_ids, exact);
  if (auto e = cudaGetLastError()) return e;
  Fp8RerankTop16<<<kQ2DraftTokens, 32, 0, s>>>(exact, result, unary);
  return cudaGetLastError();
}

size_t flint_q4_data_bytes(int n, int k) {
  int tiles = (n + 15) / 16;
  int blocks = k / kQ4BlockK;
  return size_t(tiles) * blocks * 32 * sizeof(uint4);
}
size_t flint_q4_scale_bytes(int n, int k) {
  int tiles = (n + 15) / 16;
  int blocks = k / kQ4BlockK;
  return size_t(tiles) * blocks * 8 * sizeof(uint4);
}
int flint_q4_build_from_fp8(Fp8MatrixView src, void* data_out, void* scale_out, void* stream) {
  if (!src.data || !src.scale || !data_out || !scale_out || src.n <= 0 || (src.n % 16) != 0 ||
      src.k <= 0 || (src.k % kQ4BlockK) != 0 || (src.block_k != 128 && src.block_k != 64) ||
      (src.k % src.block_k) != 0)
    return cudaErrorInvalidValue;
  int tiles = (src.n + 15) / 16;
  int blocks = src.k / kQ4BlockK;
  dim3 grid((tiles + 3) / 4, blocks);
  dim3 block(32, 4);
  BuildQ4FromFp8<<<grid, block, 0, static_cast<cudaStream_t>(stream)>>>(
      src, static_cast<uint4*>(data_out), static_cast<uint4*>(scale_out));
  return cudaGetLastError();
}

int flint_dflash2_unembed_q2_rerank_c2(const void* hidden0_bf16, const void* hidden1_bf16,
                                       UnembedQ2View q2, Fp8MatrixView fp8, int vocab,
                                       void* coarse_scratch, ForwardDraftResult* result0,
                                       ForwardDraftResult* result1, float* unary0, float* unary1,
                                       void* stream) {
  if (!hidden0_bf16 || !hidden1_bf16 || !q2.data || !q2.scale || !fp8.data || !fp8.scale ||
      !coarse_scratch || !result0 || !result1 || !unary0 || !unary1 || q2.k != kWidth ||
      fp8.k != kWidth || vocab < 1 || vocab > q2.n || vocab > fp8.n || (q2.n % 16) != 0 ||
      (fp8.block_k != 128 && fp8.block_k != 64))
    return cudaErrorInvalidValue;
  auto s = static_cast<cudaStream_t>(stream);
  int ctas = (vocab + kRowsPerCta - 1) / kRowsPerCta;
  int coarse_count = ctas * kTopPerCta;
  size_t slot_bytes = (flint_unembed_q2_scratch_bytes(vocab) + 255) & ~size_t(255);
  auto* base0 = static_cast<char*>(coarse_scratch);
  auto* base1 = base0 + slot_bytes;
  auto* coarse0 = reinterpret_cast<uint64_t*>(base0);
  auto* coarse1 = reinterpret_cast<uint64_t*>(base1);
  UnembedQ2CoarseTopKC2<<<ctas, kWarps * 32, 0, s>>>(static_cast<const B*>(hidden0_bf16),
                                                     static_cast<const B*>(hidden1_bf16), q2, vocab,
                                                     coarse0, coarse1);
  if (auto e = cudaGetLastError()) return e;
  for (int b = 0; b < 2; ++b) {
    auto* coarse = b ? coarse1 : coarse0;
    auto* top_ids = reinterpret_cast<int*>(coarse + size_t(kQ2DraftTokens) * coarse_count);
    auto* exact = reinterpret_cast<uint64_t*>(
        reinterpret_cast<uintptr_t>(top_ids + kQ2DraftTokens * kRerankK + 15) & ~uintptr_t(15));
    CoarseSelectTop128<<<kQ2DraftTokens, 256, 0, s>>>(coarse, coarse_count, top_ids);
    if (auto e = cudaGetLastError()) return e;
    Fp8RerankScore128<<<dim3(kRerankK / 8, kQ2DraftTokens), 256, 0, s>>>(
        static_cast<const B*>(b ? hidden1_bf16 : hidden0_bf16), fp8, top_ids, exact);
    if (auto e = cudaGetLastError()) return e;
    Fp8RerankTop16<<<kQ2DraftTokens, 32, 0, s>>>(exact, b ? result1 : result0, b ? unary1 : unary0);
    if (auto e = cudaGetLastError()) return e;
  }
  return cudaSuccess;
}
