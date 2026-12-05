#include <cuda_fp16.h>

#include "loop_res_common.cuh"
#include "row_reduction.cuh"

using namespace flint::loop_res_detail;

namespace {
__device__ void Write(void* y, int i, float v, FlintType type) {
  if (type == FLINT_F32)
    static_cast<float*>(y)[i] = v;
  else if (type == FLINT_F16)
    static_cast<__half*>(y)[i] = __float2half_rn(v);
  else
    static_cast<__nv_bfloat16*>(y)[i] = __float2bfloat16_rn(v);
}

__global__ void Prep(PrepParams p) {
  __shared__ float buf[512];
  int t = blockIdx.x / 2;
  const float* src = (blockIdx.x % 2 ? p.message : p.x) + t * p.width;
  float inv = flint::row::InvRms(p.width, [&](int i) { return src[i]; }, buf);
  for (int i = threadIdx.x; i < p.width; i += blockDim.x)
    Write(p.y, blockIdx.x * p.width + i, src[i] * inv, FLINT_BF16);
}
// BlockResidualApply has already reduced each FP32 mixture with the same RMS tree as Prep.
__global__ void PrepWithInv(PrepParams p, const float* x_inv, const float* msg_inv) {
  int t = blockIdx.x / 2;
  bool message = blockIdx.x % 2;
  float inv = (message ? msg_inv : x_inv)[t];
  auto* src = reinterpret_cast<const float4*>((message ? p.message : p.x) + t * p.width);
  auto* dst = static_cast<__nv_bfloat162*>(p.y) + blockIdx.x * (p.width / 2);
  for (int i = threadIdx.x; i < p.width / 4; i += blockDim.x) {
    float4 v = src[i];
    dst[i * 2] = __floats2bfloat162_rn(v.x * inv, v.y * inv);
    dst[i * 2 + 1] = __floats2bfloat162_rn(v.z * inv, v.w * inv);
  }
}
__global__ void Mix(MixParams p) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < p.count)
    p.y[i] = __fadd_rn(__fmul_rn(1.f - tanhf(p.forget[i]), p.x[i]),
                       __fmul_rn(tanhf(p.gain[i]), p.message[i]));
}

__global__ void MixNorm(MixParams p, const void* norm_weight, void* norm_out) {
  __shared__ float sums[512];
  const int t = blockIdx.x, i0 = threadIdx.x;
  const bool has1 = i0 < (kChannels / 4 - 512);
  auto mix4 = [&](int idx) -> float4 {
    const float4 xv = reinterpret_cast<const float4*>(p.x)[idx];
    const float4 mv = reinterpret_cast<const float4*>(p.message)[idx];
    const float4 fv = reinterpret_cast<const float4*>(p.forget)[idx];
    const float4 gv = reinterpret_cast<const float4*>(p.gain)[idx];
    return {
        __fadd_rn(__fmul_rn(1.f - tanhf(fv.x), xv.x), __fmul_rn(tanhf(gv.x), mv.x)),
        __fadd_rn(__fmul_rn(1.f - tanhf(fv.y), xv.y), __fmul_rn(tanhf(gv.y), mv.y)),
        __fadd_rn(__fmul_rn(1.f - tanhf(fv.z), xv.z), __fmul_rn(tanhf(gv.z), mv.z)),
        __fadd_rn(__fmul_rn(1.f - tanhf(fv.w), xv.w), __fmul_rn(tanhf(gv.w), mv.w)),
    };
  };
  const int row = t * (kChannels / 4);
  const float4 y0 = mix4(row + i0);
  const float4 y1 = has1 ? mix4(row + i0 + 512) : float4{};
  float c0 = __fadd_rn(0.f, __fmul_rn(y0.x, y0.x));
  float c1 = __fadd_rn(0.f, __fmul_rn(y0.y, y0.y));
  float c2 = __fadd_rn(0.f, __fmul_rn(y0.z, y0.z));
  float c3 = __fadd_rn(0.f, __fmul_rn(y0.w, y0.w));
  if (has1) {
    c0 = __fadd_rn(c0, __fmul_rn(y1.x, y1.x));
    c1 = __fadd_rn(c1, __fmul_rn(y1.y, y1.y));
    c2 = __fadd_rn(c2, __fmul_rn(y1.z, y1.z));
    c3 = __fadd_rn(c3, __fmul_rn(y1.w, y1.w));
  }
  sums[i0] = (((0.f + c0) + c1) + c2) + c3;
  __syncthreads();
  for (int d = 256; d; d /= 2) {
    if (i0 < d) sums[i0] += sums[i0 + d];
    __syncthreads();
  }
  const float inv = rsqrtf(__fadd_rn(__fmul_rn(sums[0], 1.f / kChannels), 1e-6f));
  auto store = [&](int i, float4 y) {
    const float4 w = LoadB4(norm_weight, i);
    auto* out = static_cast<__nv_bfloat162*>(norm_out) + 2 * (row + i);
    out[0] = __floats2bfloat162_rn(y.x * inv * w.x, y.y * inv * w.y);
    out[1] = __floats2bfloat162_rn(y.z * inv * w.z, y.w * inv * w.w);
  };
  store(i0, y0);
  if (has1) store(i0 + 512, y1);
}

// A warp projects 16 tokens onto eight forget/gain channel pairs.
__device__ void CtlMma(float (&acc)[4], uint4 a, uint2 b) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
      : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
      : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
}
__device__ __forceinline__ float FastTanh(float x) {
  float y;
  asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__global__ void PrefillCtlUpMix(const unsigned* z, const unsigned* forget, const unsigned* gain,
                                const float4* x, const void* block, const void* hidden,
                                const float2* weights, float4* mix, int tokens) {
  __shared__ unsigned inputs[16][32];
  __shared__ float2 gates[16][64];
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const int panel = blockIdx.x * 64;
  const int offset = (panel + warp * 8 + lane / 4) * 32 + lane % 4;
  uint2 wf[4], wg[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    wf[k] = {forget[offset + 8 * k], forget[offset + 8 * k + 4]};
    wg[k] = {gain[offset + 8 * k], gain[offset + 8 * k + 4]};
  }
  for (int first = blockIdx.y * 64; first < min(int(blockIdx.y + 1) * 64, tokens); first += 16) {
#pragma unroll
    for (int h = 0; h < 16; h += 8)
      inputs[warp + h][lane] = z[min(first + warp + h, tokens - 1) * 32 + lane];
    __syncthreads();
    float f[4]{}, g[4]{};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      int r = lane / 4, c = lane % 4 + 8 * k;
      uint4 a{inputs[r][c], inputs[r + 8][c], inputs[r][c + 4], inputs[r + 8][c + 4]};
      CtlMma(f, a, wf[k]);
      CtlMma(g, a, wg[k]);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j)
      gates[lane / 4 + j / 2 * 8][warp * 8 + lane % 4 * 2 + j % 2] = {f[j], g[j]};
    __syncthreads();
    int r = threadIdx.x / 16, c = (threadIdx.x % 16) * 4, row = first + r;
    if (row < tokens) {
      int i = (row * kChannels + panel + c) / 4;
      float2 w = weights[row];
      float4 a = LoadB4(block, i), b = LoadB4(hidden, i), v = x[i];
      auto apply = [&](int j, float xv, float carry, float partial) {
        float m = fmaf(w.y, partial, fmaf(w.x, carry, 0.f));
        auto fg = gates[r][c + j];
        return __fadd_rn(__fmul_rn(1.f - FastTanh(fg.x), xv), __fmul_rn(FastTanh(fg.y), m));
      };
      mix[i] = {apply(0, v.x, a.x, b.x), apply(1, v.y, a.y, b.y), apply(2, v.z, a.z, b.z),
                apply(3, v.w, a.w, b.w)};
    }
    __syncthreads();
  }
}
__global__ void PrefillScaleNorm(const float4* input, const void* norm_weight, void* norm_out) {
  __shared__ float sums[128];
  const int t = blockIdx.x, i0 = threadIdx.x;
  constexpr int threads = 128, groups = 512 / threads;
  int row = t * kChannels / 4;
  float4 mix[groups + 1];
#pragma unroll
  for (int g = 0; g <= groups; ++g)
    if (i0 + g * threads < kChannels / 4) mix[g] = input[row + i0 + g * threads];
  float inv = PrefillInvRms<threads>(mix, sums);
  auto store = [&](int i, float4 y) {
    const float4 w = LoadB4(norm_weight, i);
    auto* out = static_cast<__nv_bfloat162*>(norm_out) + 2 * (row + i);
    out[0] = __floats2bfloat162_rn(y.x * inv * w.x, y.y * inv * w.y);
    out[1] = __floats2bfloat162_rn(y.z * inv * w.z, y.w * inv * w.w);
  };
#pragma unroll
  for (int g = 0; g <= groups; ++g)
    if (i0 + g * threads < kChannels / 4) store(i0 + g * threads, mix[g]);
}
}  // namespace

int flint_message_gate_prep(PrepParams p, void* s) {
  Prep<<<p.tokens * 2, flint::row::Threads(p.width), 0, static_cast<cudaStream_t>(s)>>>(p);
  return cudaGetLastError();
}
int flint_message_gate_prep_with_inv(PrepParams p, const float* x_inv, const float* msg_inv,
                                     void* s) {
  PrepWithInv<<<p.tokens * 2, 256, 0, static_cast<cudaStream_t>(s)>>>(p, x_inv, msg_inv);
  return cudaGetLastError();
}
int flint_message_gate_mix(MixParams p, void* s) {
  Mix<<<(p.count + 255) / 256, 256, 0, static_cast<cudaStream_t>(s)>>>(p);
  return cudaGetLastError();
}

int flint_message_gate_mix_norm(MixParams p, const void* norm_weight, void* norm_out, int tokens,
                                int width, void* s) {
  if (width != kChannels || tokens <= 0 || !norm_weight || !norm_out) return cudaErrorInvalidValue;
  MixNorm<<<tokens, 512, 0, static_cast<cudaStream_t>(s)>>>(p, norm_weight, norm_out);
  return cudaGetLastError();
}

int flint_prefill_ctl_up_mix(const void* z, const void* forget, const void* gain, const float* x,
                             const void* block, const void* hidden, const float* weights,
                             float* mix, const void* norm, void* out, int tokens, void* stream) {
  auto s = static_cast<cudaStream_t>(stream);
  PrefillCtlUpMix<<<dim3(kChannels / 64, (tokens + 63) / 64), 256, 0, s>>>(
      static_cast<const unsigned*>(z), static_cast<const unsigned*>(forget),
      static_cast<const unsigned*>(gain), reinterpret_cast<const float4*>(x), block, hidden,
      reinterpret_cast<const float2*>(weights), reinterpret_cast<float4*>(mix), tokens);
  if (auto err = cudaGetLastError()) return err;
  PrefillScaleNorm<<<tokens, 128, 0, s>>>(reinterpret_cast<const float4*>(mix), norm, out);
  return cudaGetLastError();
}
