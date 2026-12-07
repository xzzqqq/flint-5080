#include <cuda_bf16.h>

#include "dflash2_q4_ops.h"
#include "norm_ops.h"

namespace {
using B = __nv_bfloat16;
using Acc = float[4];
constexpr int H = 2304, Q = 4096, K = 1024, I = 6912, Groups = H / 16;
constexpr int kBlockK = 64;
constexpr int QkvWarps = 6, GateWarps = 6, ConvWarps = 16, DownWarps = 12, FcWarps = 16;

// 16-level unit-variance Gaussian Lloyd-Max (NF4) centroids in exact BF16 bit representation.
__device__ __constant__ uint16_t kNf4Bf16Bits[16] = {
    0xc02fu, 0xc004u, 0xbfcfu, 0xbfa1u, 0xbf71u, 0xbf28u, 0xbec7u, 0xbe03u,
    0x3e03u, 0x3ec7u, 0x3f28u, 0x3f71u, 0x3fa1u, 0x3fcfu, 0x4004u, 0x402fu,
};

// Unpack two 4-bit NF4 codes to bf16x2 via register warp-shuffle LUT (zero smem, zero bank
// conflicts).
__device__ __forceinline__ uint32_t UnpackNf4Pair(uint32_t byte, uint32_t lut_lo, uint32_t lut_hi) {
  uint32_t lo = __shfl_sync(0xffffffffu, lut_lo, byte & 0xfu);
  uint32_t hi = __shfl_sync(0xffffffffu, lut_hi, (byte >> 4) & 0xfu);
  return lo | hi;
}

__device__ __forceinline__ uint4 LoadCs(const uint4* ptr) {
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

__device__ __forceinline__ void MmaBf16(Acc& d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                        uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void AccumScaled(Acc& acc, const Acc& step, uint32_t sc_raw) {
  float2 sc = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sc_raw));
  acc[0] = fmaf(step[0], sc.x, acc[0]);
  acc[1] = fmaf(step[1], sc.x, acc[1]);
  acc[2] = fmaf(step[2], sc.y, acc[2]);
  acc[3] = fmaf(step[3], sc.y, acc[3]);
}

template <int Width, int Warps>
__device__ inline void ProjectQ4(const B* x, Q4MatrixView w, int tile, Acc& acc, int tokens = 8) {
  constexpr int NumBlocks = Width / kBlockK;
  int lane = threadIdx.x % 32, group = lane / 4, pair = lane % 4;
  int stripe = threadIdx.x / 32 % Warps;
  const uint32_t lut_lo = uint32_t(kNf4Bf16Bits[lane & 15]);
  const uint32_t lut_hi = lut_lo << 16;
  const B* x_base = x + size_t(min(group, tokens - 1)) * Width + pair * 16;
  const uint4* data = static_cast<const uint4*>(w.data) + size_t(tile) * NumBlocks * 32;
  const uint4* scales = reinterpret_cast<const uint4*>(w.scale) + size_t(tile) * NumBlocks * 8;

  for (int blk = stripe; blk < NumBlocks; blk += Warps) {
    uint4 cur = LoadCs(data + blk * 32 + lane);
    uint4 sc = __ldg(scales + blk * 8 + group);
    const auto* xv = reinterpret_cast<const uint4*>(x_base + blk * kBlockK);
    uint4 x0 = xv[0], x1 = xv[1];

    Acc s0{};
    MmaBf16(s0, UnpackNf4Pair(cur.x & 0xffu, lut_lo, lut_hi),
            UnpackNf4Pair(cur.z & 0xffu, lut_lo, lut_hi),
            UnpackNf4Pair((cur.x >> 8) & 0xffu, lut_lo, lut_hi),
            UnpackNf4Pair((cur.z >> 8) & 0xffu, lut_lo, lut_hi), x0.x, x0.y);
    AccumScaled(acc, s0, sc.x);

    Acc s1{};
    MmaBf16(s1, UnpackNf4Pair((cur.x >> 16) & 0xffu, lut_lo, lut_hi),
            UnpackNf4Pair((cur.z >> 16) & 0xffu, lut_lo, lut_hi),
            UnpackNf4Pair(cur.x >> 24, lut_lo, lut_hi), UnpackNf4Pair(cur.z >> 24, lut_lo, lut_hi),
            x0.z, x0.w);
    AccumScaled(acc, s1, sc.y);

    Acc s2{};
    MmaBf16(s2, UnpackNf4Pair(cur.y & 0xffu, lut_lo, lut_hi),
            UnpackNf4Pair(cur.w & 0xffu, lut_lo, lut_hi),
            UnpackNf4Pair((cur.y >> 8) & 0xffu, lut_lo, lut_hi),
            UnpackNf4Pair((cur.w >> 8) & 0xffu, lut_lo, lut_hi), x1.x, x1.y);
    AccumScaled(acc, s2, sc.z);

    Acc s3{};
    MmaBf16(s3, UnpackNf4Pair((cur.y >> 16) & 0xffu, lut_lo, lut_hi),
            UnpackNf4Pair((cur.w >> 16) & 0xffu, lut_lo, lut_hi),
            UnpackNf4Pair(cur.y >> 24, lut_lo, lut_hi), UnpackNf4Pair(cur.w >> 24, lut_lo, lut_hi),
            x1.z, x1.w);
    AccumScaled(acc, s3, sc.w);
  }
}

template <int Warps>
__device__ void StoreStripe(const Acc& acc, float (&parts)[Warps][128], int stripe) {
  int lane = threadIdx.x % 32;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    int t = 2 * (lane % 4) + j % 2, c = lane / 4 + 8 * (j / 2);
    parts[stripe][16 * t + c] = acc[j];
  }
}
template <int Warps>
__device__ float SumStripes(const float (&parts)[Warps][128], int idx) {
  float v = parts[0][idx];
#pragma unroll
  for (int w = 1; w < Warps; ++w) v += parts[w][idx];
  return v;
}
__device__ float Round(float x) { return float(B(x)); }
__device__ float Inv(float ss, int width) {
  return rsqrtf(__fadd_rn(__fmul_rn(ss, 1.f / width), 1e-6f));
}
__device__ void RopeHead(const B* src, const B* norm, B* dst, int pos) {
  int lane = threadIdx.x % 32;
  float ss = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float v = float(src[4 * lane + j]);
    ss += __fmul_rn(v, v);
  }
  for (int d = 16; d; d /= 2) ss += __shfl_down_sync(~0u, ss, d);
  float inv = Inv(__shfl_sync(~0u, ss, 0), 128);
#pragma unroll
  for (int i = lane; i < 64; i += 32) {
    float a = Round(float(src[i]) * inv * float(norm[i]));
    float b = Round(float(src[i + 64]) * inv * float(norm[i + 64]));
    float sn, cs;
    sincosf(pos * (1.f / powf(10000.f, float(i) / 64)), &sn, &cs);
    dst[i] = B(__fmul_rn(a, cs) - __fmul_rn(b, sn));
    dst[i + 64] = B(__fmul_rn(b, cs) + __fmul_rn(a, sn));
  }
}

__global__ void DFlash2StoreKvQ4(const __grid_constant__ DFlash2Q4StoreParams p) {
  constexpr int Warps = 4;
  __shared__ float parts[8][Warps][128];
  __shared__ B head[8][128];
  int first = blockIdx.y * 8;
  int tokens = min(8, p.tokens - first);
  auto& l = p.layers[blockIdx.x / 16];
  bool key = blockIdx.x % 16 < 8;
  int h = blockIdx.x % 8, warp = threadIdx.x / 32, tile = warp / Warps, stripe = warp % Warps;
  Acc acc{};
  ProjectQ4<H, Warps>(static_cast<const B*>(p.x) + first * H, key ? l.k_proj : l.v_proj,
                      h * 8 + tile, acc, tokens);
  StoreStripe(acc, parts[tile], stripe);
  __syncthreads();
  int idx = threadIdx.x % 128, t = idx / 16, c = tile * 16 + idx % 16;
  int pos = (p.d_pos ? *p.d_pos : p.pos) + first;
  int committed = p.d_count ? min(p.tokens, *p.d_count) : p.tokens;
  if (p.d_error_code) committed = *p.d_error_code == 0 ? min(p.tokens, *p.d_accepted_draft + 1) : 0;
  int count = min(8, committed - first);
  int oldest = committed - l.cache.capacity - first;
  B value = B(SumStripes(parts[tile], idx));
  if (!key) {
    if (t >= oldest && t < count)
      static_cast<B*>(l.cache.v)[((pos + t) % l.cache.capacity) * K + h * 128 + c] = value;
    return;
  }
  head[t][c] = value;
  __syncthreads();
  if (warp >= oldest && warp < count)
    RopeHead(head[warp], static_cast<const B*>(l.k_norm),
             static_cast<B*>(l.cache.k) + ((pos + warp) % l.cache.capacity) * K + h * 128,
             pos + warp);
}

__device__ float Conv(float v, float prev, float d0, float d1, const B* base, int c, int t) {
  float y = (float(base[c]) + d0) * v;
  if (t) y += (float(base[H + c]) + d1) * prev;
  return Round(y);
}

template <int Warps>
__global__ void DFlash2QkvProjQ4(const B* h, Q4MatrixView qw, Q4MatrixView kw, Q4MatrixView vw,
                                 B* q, B* k, DraftKv cache, const int32_t* pos) {
  __shared__ float partial[Warps][128];
  int col = 16 * blockIdx.x;
  bool query = col < Q, value = col >= Q + K;
  col = query ? col : (col - Q) % K;
  Acc a{};
  ProjectQ4<H, Warps>(h, query ? qw : value ? vw : kw, col / 16, a);
  StoreStripe(a, partial, threadIdx.x / 32);
  __syncthreads();
  for (int i = threadIdx.x; i < 128; i += blockDim.x) {
    int t = i / 16, row = value ? (*pos + t) % cache.capacity : t;
    (query   ? q
     : value ? static_cast<B*>(cache.v)
             : k)[row * (query ? Q : K) + col + i % 16] = B(SumStripes(partial, i));
  }
}

__global__ void DFlash2QkRopeWriteQ4(B* q, const B* k, const B* qw, const B* kw, DraftKv cache,
                                     const int32_t* pos) {
  int head = blockIdx.x, t = threadIdx.x / 32, p = *pos + t;
  if (head < 32) {
    B* row = q + t * Q + head * 128;
    RopeHead(row, qw, row, p);
  } else {
    int c = (head - 32) * 128;
    RopeHead(k + t * K + c, kw, static_cast<B*>(cache.k) + (p % cache.capacity) * K + c, p);
  }
}

template <int Warps>
__global__ void DFlash2GateUpQ4(const B* h, Q4MatrixView gw, Q4MatrixView uw, B* gate) {
  __shared__ float partial[2][Warps][128];
  int warp = threadIdx.x / 32;
  int projection = warp / Warps;
  Acc a{};
  ProjectQ4<H, Warps>(h, projection ? uw : gw, blockIdx.x, a);
  StoreStripe(a, partial[projection], warp % Warps);
  __syncthreads();
  for (int i = threadIdx.x; i < 128; i += blockDim.x) {
    float g = Round(SumStripes(partial[0], i)), u = Round(SumStripes(partial[1], i));
    gate[(i / 16) * I + blockIdx.x * 16 + i % 16] = B((g / (1.f + expf(-g))) * u);
  }
}

template <int Width, int Warps>
__global__ void DFlash2ConvPostQ4(const B* input, Q4MatrixView weight, const B* base,
                                  const B* delta, B* x, float* ss) {
  __shared__ float partial[Warps][128];
  __shared__ B tile[128];
  int stripe = threadIdx.x / 32, group = blockIdx.x;
  Acc a{};
  ProjectQ4<Width, Warps>(input, weight, group, a);
  StoreStripe(a, partial, stripe);
  __syncthreads();
  if (threadIdx.x < 128) tile[threadIdx.x] = B(SumStripes(partial, threadIdx.x));
  __syncthreads();
  if (threadIdx.x < 32) {
    int t = threadIdx.x / 4, quad = threadIdx.x % 4, d = (t * 4 + 2) * Groups + group;
    float sum = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int i = t * 16 + 4 * quad + j, c = group * 16 + 4 * quad + j;
      float y = Conv(float(tile[i]), t ? float(tile[i - 16]) : 0.f, float(delta[d]),
                     float(delta[d + Groups]), base + 2 * H, c, t);
      B v = B(float(x[t * H + c]) + y);
      x[t * H + c] = v;
      sum += __fmul_rn(float(v), float(v));
    }
    for (int d = 2; d; d /= 2) sum += __shfl_down_sync(~0u, sum, d, 4);
    if (!quad) ss[t * Groups + group] = sum;
  }
}

__global__ void DFlash2FcQ4(const B* taps, Q4MatrixView weight, B* x, int tokens) {
  __shared__ float partial[FcWarps][128];
  Acc a{};
  int first = blockIdx.y * 8;
  taps += first * 4 * H;
  x += first * H;
  tokens = min(8, tokens - first);
  ProjectQ4<4 * H, FcWarps>(taps, weight, blockIdx.x, a, tokens);
  StoreStripe(a, partial, threadIdx.x / 32);
  __syncthreads();
  int i = threadIdx.x;
  if (i < tokens * 16) x[i / 16 * H + blockIdx.x * 16 + i % 16] = B(SumStripes(partial, i));
}

// Batched C2 (2 x 8 tokens) NF4-g16 projection: loads and dequantizes each weight tile ONCE
// and multiplies both sequence slots in registers (zero extra weight traffic or NF4 unpacks).
template <int Width, int Warps>
__device__ inline void ProjectQ4C2(const B* x0_ptr, const B* x1_ptr, Q4MatrixView w, int tile,
                                   Acc& acc0, Acc& acc1) {
  constexpr int NumBlocks = Width / kBlockK;
  int lane = threadIdx.x % 32, group = lane / 4, pair = lane % 4;
  int stripe = threadIdx.x / 32 % Warps;
  const uint32_t lut_lo = uint32_t(kNf4Bf16Bits[lane & 15]);
  const uint32_t lut_hi = lut_lo << 16;
  const B* xb0 = x0_ptr + size_t(group) * Width + pair * 16;
  const B* xb1 = x1_ptr + size_t(group) * Width + pair * 16;
  const uint4* data = static_cast<const uint4*>(w.data) + size_t(tile) * NumBlocks * 32;
  const uint4* scales = reinterpret_cast<const uint4*>(w.scale) + size_t(tile) * NumBlocks * 8;

  for (int blk = stripe; blk < NumBlocks; blk += Warps) {
    uint4 cur = LoadCs(data + blk * 32 + lane);
    uint4 sc = __ldg(scales + blk * 8 + group);
    const auto* xv0 = reinterpret_cast<const uint4*>(xb0 + blk * kBlockK);
    const auto* xv1 = reinterpret_cast<const uint4*>(xb1 + blk * kBlockK);
    uint4 a0_lo = xv0[0], a0_hi = xv0[1];
    uint4 a1_lo = xv1[0], a1_hi = xv1[1];

    {
      uint32_t w0 = UnpackNf4Pair(cur.x & 0xffu, lut_lo, lut_hi);
      uint32_t w1 = UnpackNf4Pair(cur.z & 0xffu, lut_lo, lut_hi);
      uint32_t w2 = UnpackNf4Pair((cur.x >> 8) & 0xffu, lut_lo, lut_hi);
      uint32_t w3 = UnpackNf4Pair((cur.z >> 8) & 0xffu, lut_lo, lut_hi);
      Acc s0{}, s1{};
      MmaBf16(s0, w0, w1, w2, w3, a0_lo.x, a0_lo.y);
      MmaBf16(s1, w0, w1, w2, w3, a1_lo.x, a1_lo.y);
      AccumScaled(acc0, s0, sc.x);
      AccumScaled(acc1, s1, sc.x);
    }
    {
      uint32_t w0 = UnpackNf4Pair((cur.x >> 16) & 0xffu, lut_lo, lut_hi);
      uint32_t w1 = UnpackNf4Pair((cur.z >> 16) & 0xffu, lut_lo, lut_hi);
      uint32_t w2 = UnpackNf4Pair(cur.x >> 24, lut_lo, lut_hi);
      uint32_t w3 = UnpackNf4Pair(cur.z >> 24, lut_lo, lut_hi);
      Acc s0{}, s1{};
      MmaBf16(s0, w0, w1, w2, w3, a0_lo.z, a0_lo.w);
      MmaBf16(s1, w0, w1, w2, w3, a1_lo.z, a1_lo.w);
      AccumScaled(acc0, s0, sc.y);
      AccumScaled(acc1, s1, sc.y);
    }
    {
      uint32_t w0 = UnpackNf4Pair(cur.y & 0xffu, lut_lo, lut_hi);
      uint32_t w1 = UnpackNf4Pair(cur.w & 0xffu, lut_lo, lut_hi);
      uint32_t w2 = UnpackNf4Pair((cur.y >> 8) & 0xffu, lut_lo, lut_hi);
      uint32_t w3 = UnpackNf4Pair((cur.w >> 8) & 0xffu, lut_lo, lut_hi);
      Acc s0{}, s1{};
      MmaBf16(s0, w0, w1, w2, w3, a0_hi.x, a0_hi.y);
      MmaBf16(s1, w0, w1, w2, w3, a1_hi.x, a1_hi.y);
      AccumScaled(acc0, s0, sc.z);
      AccumScaled(acc1, s1, sc.z);
    }
    {
      uint32_t w0 = UnpackNf4Pair((cur.y >> 16) & 0xffu, lut_lo, lut_hi);
      uint32_t w1 = UnpackNf4Pair((cur.w >> 16) & 0xffu, lut_lo, lut_hi);
      uint32_t w2 = UnpackNf4Pair(cur.y >> 24, lut_lo, lut_hi);
      uint32_t w3 = UnpackNf4Pair(cur.w >> 24, lut_lo, lut_hi);
      Acc s0{}, s1{};
      MmaBf16(s0, w0, w1, w2, w3, a0_hi.z, a0_hi.w);
      MmaBf16(s1, w0, w1, w2, w3, a1_hi.z, a1_hi.w);
      AccumScaled(acc0, s0, sc.w);
      AccumScaled(acc1, s1, sc.w);
    }
  }
}

template <int Warps>
__global__ void DFlash2QkvProjQ4C2(const B* h0, const B* h1, Q4MatrixView qw, Q4MatrixView kw,
                                   Q4MatrixView vw, B* q0, B* q1, B* k0, B* k1, DraftKv cache0,
                                   DraftKv cache1, const int32_t* pos0, const int32_t* pos1) {
  __shared__ float partial[2][Warps][128];
  int col = 16 * blockIdx.x;
  bool query = col < Q, value = col >= Q + K;
  col = query ? col : (col - Q) % K;
  Acc a0{}, a1{};
  ProjectQ4C2<H, Warps>(h0, h1, query ? qw : value ? vw : kw, col / 16, a0, a1);
  StoreStripe(a0, partial[0], threadIdx.x / 32);
  StoreStripe(a1, partial[1], threadIdx.x / 32);
  __syncthreads();
  int p0 = value ? *pos0 : 0;
  int p1 = value ? *pos1 : 0;
  for (int i = threadIdx.x; i < 128; i += blockDim.x) {
    int t = i / 16, c = col + i % 16;
    int r0 = value ? (p0 + t) % cache0.capacity : t;
    int r1 = value ? (p1 + t) % cache1.capacity : t;
    int stride = query ? Q : K;
    (query   ? q0
     : value ? static_cast<B*>(cache0.v)
             : k0)[r0 * stride + c] = B(SumStripes(partial[0], i));
    (query   ? q1
     : value ? static_cast<B*>(cache1.v)
             : k1)[r1 * stride + c] = B(SumStripes(partial[1], i));
  }
}

__global__ void DFlash2QkRopeWriteQ4C2(B* q0, B* q1, const B* k0, const B* k1, const B* qw,
                                       const B* kw, DraftKv cache0, DraftKv cache1,
                                       const int32_t* pos0, const int32_t* pos1) {
  int slot = blockIdx.y;
  B* q = slot ? q1 : q0;
  const B* k = slot ? k1 : k0;
  DraftKv cache = slot ? cache1 : cache0;
  const int32_t* pos = slot ? pos1 : pos0;
  int head = blockIdx.x, t = threadIdx.x / 32, p = *pos + t;
  if (head < 32) {
    B* row = q + t * Q + head * 128;
    RopeHead(row, qw, row, p);
  } else {
    int c = (head - 32) * 128;
    RopeHead(k + t * K + c, kw, static_cast<B*>(cache.k) + (p % cache.capacity) * K + c, p);
  }
}

template <int Warps>
__global__ void DFlash2GateUpQ4C2(const B* h0, const B* h1, Q4MatrixView gw, Q4MatrixView uw,
                                  B* gate0, B* gate1) {
  __shared__ float partial[2][2][Warps][128];
  int warp = threadIdx.x / 32;
  int projection = warp / Warps;
  Acc a0{}, a1{};
  ProjectQ4C2<H, Warps>(h0, h1, projection ? uw : gw, blockIdx.x, a0, a1);
  StoreStripe(a0, partial[0][projection], warp % Warps);
  StoreStripe(a1, partial[1][projection], warp % Warps);
  __syncthreads();
  for (int i = threadIdx.x; i < 128; i += blockDim.x) {
    int dst = (i / 16) * I + blockIdx.x * 16 + i % 16;
    float g0 = Round(SumStripes(partial[0][0], i)), u0 = Round(SumStripes(partial[0][1], i));
    gate0[dst] = B((g0 / (1.f + expf(-g0))) * u0);
    float g1 = Round(SumStripes(partial[1][0], i)), u1 = Round(SumStripes(partial[1][1], i));
    gate1[dst] = B((g1 / (1.f + expf(-g1))) * u1);
  }
}

template <int Width, int Warps>
__global__ void DFlash2ConvPostQ4C2(const B* in0, const B* in1, Q4MatrixView weight, const B* base,
                                    const B* delta0, const B* delta1, B* x0, B* x1, float* ss0,
                                    float* ss1) {
  __shared__ float partial[2][Warps][128];
  __shared__ B tile[2][128];
  int stripe = threadIdx.x / 32, group = blockIdx.x;
  Acc a0{}, a1{};
  ProjectQ4C2<Width, Warps>(in0, in1, weight, group, a0, a1);
  StoreStripe(a0, partial[0], stripe);
  StoreStripe(a1, partial[1], stripe);
  __syncthreads();
  if (threadIdx.x < 128) {
    tile[0][threadIdx.x] = B(SumStripes(partial[0], threadIdx.x));
    tile[1][threadIdx.x] = B(SumStripes(partial[1], threadIdx.x));
  }
  __syncthreads();
  if (threadIdx.x < 64) {
    int slot = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    const B* delta = slot ? delta1 : delta0;
    B* x = slot ? x1 : x0;
    float* ss = slot ? ss1 : ss0;
    int t = lane / 4, quad = lane % 4, d = (t * 4 + 2) * Groups + group;
    float sum = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int i = t * 16 + 4 * quad + j, c = group * 16 + 4 * quad + j;
      float y = Conv(float(tile[slot][i]), t ? float(tile[slot][i - 16]) : 0.f, float(delta[d]),
                     float(delta[d + Groups]), base + 2 * H, c, t);
      B v = B(float(x[t * H + c]) + y);
      x[t * H + c] = v;
      sum += __fmul_rn(float(v), float(v));
    }
    for (int step = 2; step; step /= 2) sum += __shfl_down_sync(~0u, sum, step, 4);
    if (!quad) ss[t * Groups + group] = sum;
  }
}

const B* Read(const void* p) { return static_cast<const B*>(p); }
B* Write(void* p) { return static_cast<B*>(p); }
}  // namespace

int flint_dflash2_store_kv_fused_q4(DFlash2Q4StoreParams p, void* stream) {
  if (p.tokens < 1 || p.tokens > 8) return cudaErrorInvalidValue;
  DFlash2StoreKvQ4<<<80, 1024, 0, static_cast<cudaStream_t>(stream)>>>(p);
  return cudaGetLastError();
}
int flint_dflash2_qkv_q4(const void* h, Q4MatrixView qw, Q4MatrixView kw, Q4MatrixView vw,
                         const void* qnorm, const void* knorm, void* q, void* k, DraftKv cache,
                         const int32_t* pos, void* stream) {
  auto s = static_cast<cudaStream_t>(stream);
  DFlash2QkvProjQ4<QkvWarps><<<(Q + 2 * K) / 16, 32 * QkvWarps, 0, s>>>(
      Read(h), qw, kw, vw, Write(q), Write(k), cache, pos);
  if (auto e = cudaGetLastError()) return e;
  DFlash2QkRopeWriteQ4<<<40, 256, 0, s>>>(Write(q), Read(k), Read(qnorm), Read(knorm), cache, pos);
  return cudaGetLastError();
}
int flint_dflash2_gate_up_q4(const void* h, Q4MatrixView gw, Q4MatrixView uw, void* gate,
                             void* stream) {
  DFlash2GateUpQ4<GateWarps><<<I / 16, 2 * 32 * GateWarps, 0, static_cast<cudaStream_t>(stream)>>>(
      Read(h), gw, uw, Write(gate));
  return cudaGetLastError();
}
int flint_dflash2_conv_post_q4(const void* input, Q4MatrixView weight, bool down, const void* base,
                               const void* delta, void* x, float* ss, void* stream) {
  auto s = static_cast<cudaStream_t>(stream);
  if (down)
    DFlash2ConvPostQ4<I, DownWarps><<<Groups, 32 * DownWarps, 0, s>>>(
        Read(input), weight, Read(base), Read(delta), Write(x), ss);
  else
    DFlash2ConvPostQ4<Q, ConvWarps><<<Groups, 32 * ConvWarps, 0, s>>>(
        Read(input), weight, Read(base), Read(delta), Write(x), ss);
  return cudaGetLastError();
}
int flint_dflash2_fc_q4(const void* taps, Q4MatrixView weight, void* x, int tokens, void* stream) {
  if (tokens < 1 || tokens > 8) return cudaErrorInvalidValue;
  DFlash2FcQ4<<<Groups, 32 * FcWarps, 0, static_cast<cudaStream_t>(stream)>>>(Read(taps), weight,
                                                                              Write(x), tokens);
  return cudaGetLastError();
}
int flint_dflash2_store_kv_prefill_q4(DFlash2Q4StoreParams p, const void* taps, Q4MatrixView fc,
                                      const void* norm, void* x, void* stream) {
  if (p.tokens < 1 || p.tokens > 128 || p.d_pos || p.d_count || p.d_error_code)
    return cudaErrorInvalidValue;
  auto s = static_cast<cudaStream_t>(stream);
  int tiles = (p.tokens + 7) / 8;
  DFlash2FcQ4<<<dim3(Groups, tiles), 32 * FcWarps, 0, s>>>(Read(taps), fc, Write(x), p.tokens);
  if (auto err = cudaGetLastError()) return err;
  if (auto err = flint_rmsnorm({x, norm, x, nullptr, p.tokens, H, FLINT_BF16, FLINT_BF16}, s))
    return err;
  p.x = x;
  DFlash2StoreKvQ4<<<dim3(80, tiles), 1024, 0, s>>>(p);
  return cudaGetLastError();
}

int flint_dflash2_qkv_q4_c2(const void* h0, const void* h1, Q4MatrixView qw, Q4MatrixView kw,
                            Q4MatrixView vw, const void* qnorm, const void* knorm, void* q0,
                            void* q1, void* k0, void* k1, DraftKv cache0, DraftKv cache1,
                            const int32_t* pos0, const int32_t* pos1, void* stream) {
  auto s = static_cast<cudaStream_t>(stream);
  DFlash2QkvProjQ4C2<QkvWarps><<<(Q + 2 * K) / 16, 32 * QkvWarps, 0, s>>>(
      Read(h0), Read(h1), qw, kw, vw, Write(q0), Write(q1), Write(k0), Write(k1), cache0, cache1,
      pos0, pos1);
  if (auto e = cudaGetLastError()) return e;
  DFlash2QkRopeWriteQ4C2<<<dim3(40, 2), 256, 0, s>>>(Write(q0), Write(q1), Read(k0), Read(k1),
                                                     Read(qnorm), Read(knorm), cache0, cache1, pos0,
                                                     pos1);
  return cudaGetLastError();
}
int flint_dflash2_gate_up_q4_c2(const void* h0, const void* h1, Q4MatrixView gw, Q4MatrixView uw,
                                void* gate0, void* gate1, void* stream) {
  DFlash2GateUpQ4C2<GateWarps>
      <<<I / 16, 2 * 32 * GateWarps, 0, static_cast<cudaStream_t>(stream)>>>(
          Read(h0), Read(h1), gw, uw, Write(gate0), Write(gate1));
  return cudaGetLastError();
}
int flint_dflash2_conv_post_q4_c2(const void* in0, const void* in1, Q4MatrixView weight, bool down,
                                  const void* base, const void* delta0, const void* delta1,
                                  void* x0, void* x1, float* ss0, float* ss1, void* stream) {
  auto s = static_cast<cudaStream_t>(stream);
  if (down)
    DFlash2ConvPostQ4C2<I, DownWarps>
        <<<Groups, 32 * DownWarps, 0, s>>>(Read(in0), Read(in1), weight, Read(base), Read(delta0),
                                           Read(delta1), Write(x0), Write(x1), ss0, ss1);
  else
    DFlash2ConvPostQ4C2<Q, ConvWarps>
        <<<Groups, 32 * ConvWarps, 0, s>>>(Read(in0), Read(in1), weight, Read(base), Read(delta0),
                                           Read(delta1), Write(x0), Write(x1), ss0, ss1);
  return cudaGetLastError();
}
