#include <cuda_bf16.h>

#include <cstring>

#include "dflash2_mma_ops.h"

namespace {
using B = __nv_bfloat16;
constexpr int ConvSplits = 9, ConvWarpsPerSplit = 3;
constexpr int H = 2304, Q = 4096, K = 1024, I = 6912, Groups = H / 16;
using Acc = float[4];

__device__ uint4 Stream(const B* p) {
  uint4 v;
  asm("ld.global.cs.v4.u32 {%0,%1,%2,%3},[%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(p));
  return v;
}
__device__ void Mma(Acc& d, unsigned a, unsigned b, unsigned c, unsigned e, unsigned x,
                    unsigned y) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a), "r"(b), "r"(c), "r"(e), "r"(x), "r"(y));
}
// Each four-lane group reads 64 contiguous bytes per weight row. Both
// operands use the same K permutation, so two MMAs consume the vectors
// directly without shared-memory staging or warp shuffles.
template <int Width>
__device__ void Panel(Acc& acc, const B* weight, uint4 x) {
  uint4 a = Stream(weight), b = Stream(weight + 8 * Width);
  Mma(acc, a.x, b.x, a.y, b.y, x.x, x.y);
  Mma(acc, a.z, b.z, a.w, b.w, x.z, x.w);
}
template <int Width, int Warps, bool Dual = false>
__device__ void Project(const B* input, const B* weight, int tile, Acc& acc, int tokens = 8,
                        const B* second = nullptr, Acc* other = nullptr) {
  int lane = threadIdx.x % 32, group = lane / 4;
  int stripe = threadIdx.x / 32 % Warps;
  int k = 32 * stripe + 8 * (lane % 4);
  weight += (tile * 16 + group) * Width + k;
  if constexpr (Dual) second += (tile * 16 + group) * Width + k;
  input += min(group, tokens - 1) * Width + k;
#pragma unroll 4
  for (int i = 0; i < Width; i += Warps * 32) {
    if (i + stripe * 32 < Width) {
      uint4 x = *reinterpret_cast<const uint4*>(input + i);
      Panel<Width>(acc, weight + i, x);
      if constexpr (Dual) Panel<Width>(*other, second + i, x);
    }
  }
}
// Warp-local accumulator element j is (channel = lane/4 + 8*(j/2),
// token = 2*(lane%4) + j%2). Sum K stripes in a fixed order.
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
// One warp per token/head. Preserve both the four-column RMS tree and
// the BF16 rounding between normalization and rotation.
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
__global__ void DFlash2StoreKv(const __grid_constant__ DFlash2StoreParams p) {
  constexpr int Warps = 4;
  __shared__ float parts[8][Warps][128];
  __shared__ B head[8][128];
  auto& l = p.layers[blockIdx.x / 16];
  bool key = blockIdx.x % 16 < 8;
  int h = blockIdx.x % 8, warp = threadIdx.x / 32, tile = warp / Warps, stripe = warp % Warps;
  Acc acc{};
  Project<H, Warps>(static_cast<const B*>(p.x), static_cast<const B*>(key ? l.k_proj : l.v_proj),
                    h * 8 + tile, acc, p.tokens);
  StoreStripe(acc, parts[tile], stripe);
  __syncthreads();
  int idx = threadIdx.x % 128, t = idx / 16, c = tile * 16 + idx % 16;
  int pos = p.d_pos ? *p.d_pos : p.pos;
  int count = p.d_count ? min(p.tokens, *p.d_count) : p.tokens;
  if (p.d_error_code) count = *p.d_error_code == 0 ? *p.d_accepted_draft + 1 : 0;
  B value = B(SumStripes(parts[tile], idx));
  if (!key) {
    if (t < count)
      static_cast<B*>(l.cache.v)[((pos + t) % l.cache.capacity) * K + h * 128 + c] = value;
    return;
  }
  head[t][c] = value;
  __syncthreads();
  if (warp < count)
    RopeHead(head[warp], static_cast<const B*>(l.k_norm),
             static_cast<B*>(l.cache.k) + ((pos + warp) % l.cache.capacity) * K + h * 128,
             pos + warp);
}
__device__ float Conv(float v, float prev, float d0, float d1, const B* base, int c, int t) {
  float y = (float(base[c]) + d0) * v;
  if (t) y += (float(base[H + c]) + d1) * prev;
  return Round(y);
}
template <bool Normalize = false>
__global__ void DFlash2ConvPre(const B* h, const B* weight, const B* base, B* delta, B* out,
                               const B* norm = nullptr, const float* ss = nullptr) {
  // Map four convolution groups from each of the four delta planes into one
  // 16-channel tile. The side-zero filter can consume the projected delta
  // immediately, while side one keeps its two planes for the post projection.
  // cuBLAS rounds each contiguous 256-channel partial to BF16.
  constexpr int Warps = ConvSplits * ConvWarpsPerSplit;
  __shared__ float partial[Warps][128];
  __shared__ B coeff[8][16];
  int lane = threadIdx.x % 32, stripe = threadIdx.x / 32, group = blockIdx.x * 4;
  int row = lane / 4,
      k = (stripe / ConvWarpsPerSplit) * 256 + 32 * (stripe % ConvWarpsPerSplit) + 8 * (lane % 4);
  __shared__ float inv[8];
  if constexpr (Normalize) {
    if (stripe < 8) {
      float sum = 0;
      for (int i = lane; i < Groups; i += 32) sum += ss[stripe * Groups + i];
      for (int d = 16; d; d /= 2) sum += __shfl_down_sync(~0u, sum, d);
      if (!lane) inv[stripe] = Inv(sum, H);
    }
    __syncthreads();
  }
  auto value = [&](int t, int c) {
    B x = h[t * H + c];
    if constexpr (Normalize) x = B(float(x) * inv[t] * float(norm[c]));
    return float(x);
  };
  auto w = weight + ((row / 4) * Groups + group + row % 4) * H;
  auto x = h + row * H;
  Acc acc{};
#pragma unroll
  for (int i = k; i < (stripe / ConvWarpsPerSplit + 1) * 256; i += 32 * ConvWarpsPerSplit) {
    uint4 a = Stream(w + i), b = Stream(w + 2 * Groups * H + i);
    uint4 v = *reinterpret_cast<const uint4*>(x + i);
    if constexpr (Normalize) {
      struct alignas(16) Vector {
        B x[8];
      };
      Vector vals;
      memcpy(&vals, &v, sizeof(vals));
      auto w = *reinterpret_cast<const Vector*>(norm + i);
#pragma unroll
      for (int j = 0; j < 8; ++j) vals.x[j] = B(float(vals.x[j]) * inv[row] * float(w.x[j]));
      memcpy(&v, &vals, sizeof(v));
    }
    Mma(acc, a.x, b.x, a.y, b.y, v.x, v.y);
    Mma(acc, a.z, b.z, a.w, b.w, v.z, v.w);
  }
  StoreStripe(acc, partial, stripe);
  __syncthreads();
  int idx = threadIdx.x;
  if (idx < 128) {
    int t = idx / 16, col = idx % 16;
    float sum = 0;
#pragma unroll
    for (int s = 0; s < ConvSplits; ++s) {
      float part = 0;
#pragma unroll
      for (int w = 0; w < ConvWarpsPerSplit; ++w) part += partial[ConvWarpsPerSplit * s + w][idx];
      sum += Round(part);
    }
    B value = B(sum);
    coeff[t][col] = value;
    delta[(t * 4 + col / 4) * Groups + group + col % 4] = value;
  }
  __syncthreads();
  if (idx < 8 * 64) {
    int t = idx / 64, c = group * 16 + idx % 64, g = idx % 64 / 16, j = t * H + c;
    out[j] = B(Conv(value(t, c), t ? value(t - 1, c) : 0.f, float(coeff[t][g]),
                    float(coeff[t][4 + g]), base, c, t));
  }
}
template <int Warps>
__global__ void DFlash2QkvProj(const B* h, const B* qw, const B* kw, const B* vw, B* q, B* k,
                               DraftKv cache, const int32_t* pos) {
  __shared__ float partial[Warps][128];
  int col = 16 * blockIdx.x;
  bool query = col < Q, value = col >= Q + K;
  col = query ? col : (col - Q) % K;
  Acc a{};
  Project<H, Warps>(h, query ? qw : value ? vw : kw, col / 16, a);
  StoreStripe(a, partial, threadIdx.x / 32);
  __syncthreads();
  for (int i = threadIdx.x; i < 128; i += blockDim.x) {
    int t = i / 16, row = value ? (*pos + t) % cache.capacity : t;
    (query   ? q
     : value ? static_cast<B*>(cache.v)
             : k)[row * (query ? Q : K) + col + i % 16] = B(SumStripes(partial, i));
  }
}
__global__ void DFlash2QkRopeWrite(B* q, const B* k, const B* qw, const B* kw, DraftKv cache,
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
__global__ void DFlash2GateUp(const B* h, const B* gw, const B* uw, B* gate) {
  __shared__ float gates[Warps][128], ups[Warps][128];
  Acc a{}, b{};
  int stripe = threadIdx.x / 32;
  Project<H, Warps, true>(h, gw, blockIdx.x, a, 8, uw, &b);
  StoreStripe(a, gates, stripe);
  StoreStripe(b, ups, stripe);
  __syncthreads();
  for (int i = threadIdx.x; i < 128; i += blockDim.x) {
    float g = Round(SumStripes(gates, i)), u = Round(SumStripes(ups, i));
    gate[(i / 16) * I + blockIdx.x * 16 + i % 16] = B((g / (1.f + expf(-g))) * u);
  }
}
template <int Width, int Warps>
__global__ void DFlash2ConvPost(const B* input, const B* weight, const B* base, const B* delta,
                                B* x, float* ss) {
  __shared__ float partial[Warps][128];
  __shared__ B tile[128];
  int stripe = threadIdx.x / 32, group = blockIdx.x;
  Acc a{};
  Project<Width, Warps>(input, weight, group, a);
  StoreStripe(a, partial, stripe);
  __syncthreads();
  if (threadIdx.x < 128) tile[threadIdx.x] = B(SumStripes(partial, threadIdx.x));
  __syncthreads();
  // A four-lane subgroup covers a complete token/group, four channels per lane.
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
__global__ void DFlash2Fc(const B* taps, const B* weight, B* x, int tokens) {
  constexpr int Warps = 16;
  __shared__ float partial[Warps][128];
  Acc a{};
  Project<4 * H, Warps>(taps, weight, blockIdx.x, a, tokens);
  StoreStripe(a, partial, threadIdx.x / 32);
  __syncthreads();
  int i = threadIdx.x;
  if (i < tokens * 16) x[i / 16 * H + blockIdx.x * 16 + i % 16] = B(SumStripes(partial, i));
}
__global__ void DFlash2ApplyNorm(const B* x, const B* w, const float* ss, B* h) {
  int lane = threadIdx.x % 32, t = blockIdx.y;
  float sum = 0;
  for (int i = lane; i < Groups; i += 32) sum += ss[t * Groups + i];
  for (int d = 16; d; d /= 2) sum += __shfl_down_sync(~0u, sum, d);
  float inv = Inv(__shfl_sync(~0u, sum, 0), H);
  int c = blockIdx.x * 128 + threadIdx.x;
  h[t * H + c] = B(float(x[t * H + c]) * inv * float(w[c]));
}
const B* Read(const void* p) { return static_cast<const B*>(p); }
B* Write(void* p) { return static_cast<B*>(p); }
}  // namespace

int flint_dflash2_store_kv_fused(DFlash2StoreParams p, void* stream) {
  if (p.tokens < 1 || p.tokens > 8) return cudaErrorInvalidValue;
  DFlash2StoreKv<<<80, 1024, 0, static_cast<cudaStream_t>(stream)>>>(p);
  return cudaGetLastError();
}
int flint_dflash2_conv_pre(const void* h, const void* weight, const void* base, void* delta,
                           void* filtered, void* stream) {
  auto s = static_cast<cudaStream_t>(stream);
  DFlash2ConvPre<false><<<Groups / 4, 32 * ConvSplits * ConvWarpsPerSplit, 0, s>>>(
      Read(h), Read(weight), Read(base), Write(delta), Write(filtered));
  return cudaGetLastError();
}
int flint_dflash2_conv_pre_norm(const void* norm, const float* ss, const void* h,
                                const void* weight, const void* base, void* delta, void* filtered,
                                void* stream) {
  auto s = static_cast<cudaStream_t>(stream);
  DFlash2ConvPre<true><<<Groups / 4, 32 * ConvSplits * ConvWarpsPerSplit, 0, s>>>(
      Read(h), Read(weight), Read(base), Write(delta), Write(filtered), Read(norm), ss);
  return cudaGetLastError();
}
int flint_dflash2_qkv(const void* h, const void* qw, const void* kw, const void* vw,
                      const void* qnorm, const void* knorm, void* q, void* k, DraftKv cache,
                      const int32_t* pos, void* stream) {
  auto s = static_cast<cudaStream_t>(stream);
  DFlash2QkvProj<16><<<(Q + 2 * K) / 16, 512, 0, s>>>(Read(h), Read(qw), Read(kw), Read(vw),
                                                      Write(q), Write(k), cache, pos);
  if (auto e = cudaGetLastError()) return e;
  DFlash2QkRopeWrite<<<40, 256, 0, s>>>(Write(q), Read(k), Read(qnorm), Read(knorm), cache, pos);
  return cudaGetLastError();
}
int flint_dflash2_gate_up(const void* h, const void* gw, const void* uw, void* gate, void* stream) {
  DFlash2GateUp<32><<<I / 16, 1024, 0, static_cast<cudaStream_t>(stream)>>>(Read(h), Read(gw),
                                                                            Read(uw), Write(gate));
  return cudaGetLastError();
}
int flint_dflash2_conv_post(const void* input, const void* weight, bool down, const void* base,
                            const void* delta, void* x, float* ss, void* stream) {
  auto s = static_cast<cudaStream_t>(stream);
  if (down)
    DFlash2ConvPost<I, 32>
        <<<Groups, 1024, 0, s>>>(Read(input), Read(weight), Read(base), Read(delta), Write(x), ss);
  else
    DFlash2ConvPost<Q, 32>
        <<<Groups, 1024, 0, s>>>(Read(input), Read(weight), Read(base), Read(delta), Write(x), ss);
  return cudaGetLastError();
}
int flint_dflash2_apply_norm(const void* x, const void* norm, const float* ss, void* h,
                             void* stream) {
  DFlash2ApplyNorm<<<dim3(H / 128, 8), 128, 0, static_cast<cudaStream_t>(stream)>>>(
      Read(x), Read(norm), ss, Write(h));
  return cudaGetLastError();
}

int flint_dflash2_fc(const void* taps, const void* weight, void* x, int tokens, void* stream) {
  DFlash2Fc<<<Groups, 512, 0, static_cast<cudaStream_t>(stream)>>>(Read(taps), Read(weight),
                                                                   Write(x), tokens);
  return cudaGetLastError();
}
