#include "dflash2_fp8_ops.h"
#include "fp8_w8a16.cuh"
#include "norm_ops.h"

namespace {
using flint::fp8::Acc;
using flint::fp8::B;
using flint::fp8::Project;
constexpr int H = 2304, Q = 4096, K = 1024, I = 6912, Groups = H / 16;
constexpr int QkvWarps = 6, GateWarps = 8, ConvWarps = 16, FcWarps = 16;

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
__global__ void DFlash2StoreKv(const __grid_constant__ DFlash2Fp8StoreParams p) {
  constexpr int Warps = 4;
  __shared__ float parts[8][Warps][128];
  __shared__ B head[8][128];
  int first = blockIdx.y * 8;
  int tokens = min(8, p.tokens - first);
  auto& l = p.layers[blockIdx.x / 16];
  bool key = blockIdx.x % 16 < 8;
  int h = blockIdx.x % 8, warp = threadIdx.x / 32, tile = warp / Warps, stripe = warp % Warps;
  Acc acc{};
  Project<H, Warps>(static_cast<const B*>(p.x) + first * H, key ? l.k_proj : l.v_proj, h * 8 + tile,
                    acc, tokens);
  StoreStripe(acc, parts[tile], stripe);
  __syncthreads();
  int idx = threadIdx.x % 128, t = idx / 16, c = tile * 16 + idx % 16;
  int pos = (p.d_pos ? *p.d_pos : p.pos) + first;
  int committed = p.d_count ? min(p.tokens, *p.d_count) : p.tokens;
  if (p.d_error_code) committed = *p.d_error_code == 0 ? min(p.tokens, *p.d_accepted_draft + 1) : 0;
  int count = min(8, committed - first);
  // Only the latest capacity rows own slots when a prefill chunk laps the ring.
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
__global__ void DFlash2QkvProj(const B* h, Fp8MatrixView qw, Fp8MatrixView kw, Fp8MatrixView vw,
                               B* q, B* k, DraftKv cache, const int32_t* pos) {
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
__global__ void DFlash2GateUp(const B* h, Fp8MatrixView gw, Fp8MatrixView uw, B* gate) {
  __shared__ float partial[2][Warps][128];
  int warp = threadIdx.x / 32;
  int projection = warp / Warps;
  Acc a{};
  Project<H, Warps>(h, projection ? uw : gw, blockIdx.x, a);
  StoreStripe(a, partial[projection], warp % Warps);
  __syncthreads();
  for (int i = threadIdx.x; i < 128; i += blockDim.x) {
    float g = Round(SumStripes(partial[0], i)), u = Round(SumStripes(partial[1], i));
    gate[(i / 16) * I + blockIdx.x * 16 + i % 16] = B((g / (1.f + expf(-g))) * u);
  }
}
template <int Width, int Warps>
__global__ void DFlash2ConvPost(const B* input, Fp8MatrixView weight, const B* base, const B* delta,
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
__global__ void DFlash2Fc(const B* taps, Fp8MatrixView weight, B* x, int tokens) {
  __shared__ float partial[FcWarps][128];
  Acc a{};
  int first = blockIdx.y * 8;
  taps += first * 4 * H;
  x += first * H;
  tokens = min(8, tokens - first);
  Project<4 * H, FcWarps>(taps, weight, blockIdx.x, a, tokens);
  StoreStripe(a, partial, threadIdx.x / 32);
  __syncthreads();
  int i = threadIdx.x;
  if (i < tokens * 16) x[i / 16 * H + blockIdx.x * 16 + i % 16] = B(SumStripes(partial, i));
}
const B* Read(const void* p) { return static_cast<const B*>(p); }
B* Write(void* p) { return static_cast<B*>(p); }
}  // namespace

int flint_dflash2_store_kv_fused_fp8(DFlash2Fp8StoreParams p, void* stream) {
  if (p.tokens < 1 || p.tokens > 8) return cudaErrorInvalidValue;
  DFlash2StoreKv<<<80, 1024, 0, static_cast<cudaStream_t>(stream)>>>(p);
  return cudaGetLastError();
}
int flint_dflash2_qkv_fp8(const void* h, Fp8MatrixView qw, Fp8MatrixView kw, Fp8MatrixView vw,
                          const void* qnorm, const void* knorm, void* q, void* k, DraftKv cache,
                          const int32_t* pos, void* stream) {
  auto s = static_cast<cudaStream_t>(stream);
  DFlash2QkvProj<QkvWarps><<<(Q + 2 * K) / 16, 32 * QkvWarps, 0, s>>>(Read(h), qw, kw, vw, Write(q),
                                                                      Write(k), cache, pos);
  if (auto e = cudaGetLastError()) return e;
  DFlash2QkRopeWrite<<<40, 256, 0, s>>>(Write(q), Read(k), Read(qnorm), Read(knorm), cache, pos);
  return cudaGetLastError();
}
int flint_dflash2_gate_up_fp8(const void* h, Fp8MatrixView gw, Fp8MatrixView uw, void* gate,
                              void* stream) {
  DFlash2GateUp<GateWarps><<<I / 16, 2 * 32 * GateWarps, 0, static_cast<cudaStream_t>(stream)>>>(
      Read(h), gw, uw, Write(gate));
  return cudaGetLastError();
}
int flint_dflash2_conv_post_fp8(const void* input, Fp8MatrixView weight, bool down,
                                const void* base, const void* delta, void* x, float* ss,
                                void* stream) {
  auto s = static_cast<cudaStream_t>(stream);
  if (down)
    DFlash2ConvPost<I, ConvWarps><<<Groups, 32 * ConvWarps, 0, s>>>(Read(input), weight, Read(base),
                                                                    Read(delta), Write(x), ss);
  else
    DFlash2ConvPost<Q, ConvWarps><<<Groups, 32 * ConvWarps, 0, s>>>(Read(input), weight, Read(base),
                                                                    Read(delta), Write(x), ss);
  return cudaGetLastError();
}
int flint_dflash2_fc_fp8(const void* taps, Fp8MatrixView weight, void* x, int tokens,
                         void* stream) {
  if (tokens < 1 || tokens > 8) return cudaErrorInvalidValue;
  DFlash2Fc<<<Groups, 32 * FcWarps, 0, static_cast<cudaStream_t>(stream)>>>(Read(taps), weight,
                                                                            Write(x), tokens);
  return cudaGetLastError();
}

int flint_dflash2_store_kv_prefill_fp8(DFlash2Fp8StoreParams p, const void* taps, Fp8MatrixView fc,
                                       const void* norm, void* x, void* stream) {
  if (p.tokens < 1 || p.tokens > 128 || p.d_pos || p.d_count || p.d_error_code)
    return cudaErrorInvalidValue;
  auto s = static_cast<cudaStream_t>(stream);
  int tiles = (p.tokens + 7) / 8;
  DFlash2Fc<<<dim3(Groups, tiles), 32 * FcWarps, 0, s>>>(Read(taps), fc, Write(x), p.tokens);
  if (auto err = cudaGetLastError()) return err;
  if (auto err = flint_rmsnorm({x, norm, x, nullptr, p.tokens, H, FLINT_BF16, FLINT_BF16}, s))
    return err;
  p.x = x;
  DFlash2StoreKv<<<dim3(80, tiles), 1024, 0, s>>>(p);
  return cudaGetLastError();
}
