#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "sconv_ops.h"

namespace {
__device__ float Read(const void* x, int i, FlintType type) {
  if (type == FLINT_F32) return static_cast<const float*>(x)[i];
  if (type == FLINT_F16) return __half2float(static_cast<const __half*>(x)[i]);
  return __bfloat162float(static_cast<const __nv_bfloat16*>(x)[i]);
}
__device__ void Write(void* y, int i, float v, FlintType type) {
  if (type == FLINT_F32)
    static_cast<float*>(y)[i] = v;
  else if (type == FLINT_F16)
    static_cast<__half*>(y)[i] = __float2half_rn(v);
  else
    static_cast<__nv_bfloat16*>(y)[i] = __float2bfloat16_rn(v);
}

template <bool Trace>
__global__ void Conv(ConvParams p, bool dynamic) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= p.channels) return;
  float* history = p.state + 3 * c;
  float a = history[0], b = history[1], d = history[2];
  float* trace = Trace ? p.trace + c * (3 + p.tokens) : nullptr;
  if constexpr (Trace) {
    trace[0] = a;
    trace[1] = b;
    trace[2] = d;
  }
  for (int t = 0; t < p.tokens; ++t) {
    int i = t * p.channels + c;
    float x = Read(p.x, i, p.input);
    if constexpr (Trace) trace[3 + t] = x;
    float window[4] = {a, b, d, x}, sum = 0;
    for (int j = 0; j < 4; ++j) {
      int lag = dynamic ? j : 3 - j;
      float w = dynamic ? Read(p.weight, lag * p.channels + c, FLINT_BF16) +
                              Read(p.delta, (t * 8 + c / 128) * 4 + lag, FLINT_BF16)
                        : Read(p.weight, 4 * c + j, FLINT_BF16);
      sum = __fadd_rn(sum, __fmul_rn(w, window[3 - lag]));
    }
    Write(p.y, i, (sum + x) * (dynamic ? 1.f / 3.f : 1.f / 2.2360679775f), p.output);
    a = b;
    b = d;
    d = x;
  }
  // Verification visits each convolution once. Keep its committed state live
  // until the caller selects a prefix of this trace.
  if constexpr (Trace) return;
  history[0] = a;
  history[1] = b;
  history[2] = d;
}
int Launch(ConvParams p, void* s, bool dynamic) {
  auto stream = static_cast<cudaStream_t>(s);
  auto blocks = (p.channels + 255) / 256;
  if (p.trace)
    Conv<true><<<blocks, 256, 0, stream>>>(p, dynamic);
  else
    Conv<false><<<blocks, 256, 0, stream>>>(p, dynamic);
  return cudaGetLastError();
}
}  // namespace
int flint_static_sconv(ConvParams p, void* s) { return Launch(p, s, false); }
int flint_dynamic_sconv(ConvParams p, void* s) {
  if (p.channels != 1024) return cudaErrorInvalidValue;
  return Launch(p, s, true);
}

namespace {
using B = __nv_bfloat16;
struct alignas(8) B4 {
  B x[4];
};
constexpr int kTimeTile = 8;

// Each time tile has immutable inputs. Only tile zero reads or commits the
// persistent history. Later tiles take their three preceding samples from x.
struct History {
  float a, b, d;
  __device__ void Advance(float x) {
    a = b;
    b = d;
    d = x;
  }
};
__device__ History StartHistory(const ConvParams& p, int c, int first) {
  const B* x = static_cast<const B*>(p.x) + c;
  if (first == 2) return {p.state[3 * c + 2], float(x[0]), float(x[p.channels])};
  if (first)
    return {float(x[(first - 3) * p.channels]), float(x[(first - 2) * p.channels]),
            float(x[(first - 1) * p.channels])};
  float* state = p.state + 3 * c;
  if (p.trace) {
    float* dst = p.trace + c * (3 + p.tokens);
    for (int j = 0; j < 3; ++j) dst[j] = state[j];
  }
  return {state[0], state[1], state[2]};
}
__device__ void FinishHistory(const ConvParams& p, int c, int first, History h, int local_rows) {
  if (first || p.trace) return;
  if (p.tokens > local_rows) {
    const B* x = static_cast<const B*>(p.x) + (p.tokens - 3) * p.channels + c;
    h = {float(x[0]), float(x[p.channels]), float(x[2 * p.channels])};
  }
  float* state = p.state + 3 * c;
  state[0] = h.a;
  state[1] = h.b;
  state[2] = h.d;
}
__device__ B Convolve(History& h, float x, const float (&w)[4], bool dynamic) {
  float window[] = {h.a, h.b, h.d, x};
  float sum = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) sum = __fadd_rn(sum, __fmul_rn(w[j], window[dynamic ? 3 - j : j]));
  h.Advance(x);
  return __float2bfloat16_rn((sum + x) * (dynamic ? 1.f / 3.f : 1.f / 2.2360679775f));
}
__device__ float SumSquares(const float (&x)[4]) {
  float sum = 0;
#pragma unroll
  for (float v : x) sum = __fadd_rn(sum, __fmul_rn(v, v));
  for (int d = 16; d; d /= 2) sum += __shfl_down_sync(0xffffffff, sum, d);
  return __shfl_sync(0xffffffff, sum, 0);
}
__device__ float ClipScale(float ss) {
  return fminf(1.f, 22.627416997969522f * __frcp_rn(sqrtf(ss) + 1e-6f));
}
__device__ float Delta(const FusedQkvPrepParams& p, int kv, int t, int head, int j) {
  int idx = (t * 8 + head) * 4 + j;
  if (!p.delta_parts) return float(static_cast<const B*>(p.kv[kv].delta)[idx]);
  float sum = 0;
  int stride = p.kv[kv].tokens * 32;
  for (int split = 0; split < p.delta_splits; ++split)
    sum += p.delta_parts[(kv * p.delta_splits + split) * stride + idx];
  return float(__float2bfloat16_rn(sum));
}
__global__ void FusedQkvPrep(FusedQkvPrepParams p) {
  int tokens = p.kv[0].tokens, tiles = (tokens + kTimeTile - 1) / kTimeTile;
  int lane = threadIdx.x % 32;
  if (blockIdx.x >= 16 * tiles) {
    int row = (blockIdx.x - 16 * tiles) * 4 + threadIdx.x / 32;
    if (row >= tokens * 24) return;
    int idx = row * 32 + lane;
    auto* q = static_cast<B4*>(p.q);
    B4 a = q[idx], w = static_cast<const B4*>(p.q_scale)[idx % (24 * 32)];
    float x[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) x[j] = float(a.x[j]) * float(w.x[j]);
    float clip = ClipScale(SumSquares(x)), scale = 1.f;
    if (p.full) {
      int pos = p.d_pos ? *p.d_pos + p.pos_offset : p.position;
      scale += 0.1f * logf(fmaxf(1.f, (pos + row / 24 + 1) / 8192.f));
    }
#pragma unroll
    for (int j = 0; j < 4; ++j)
      a.x[j] = __float2bfloat16_rn(float(__float2bfloat16_rn(x[j] * clip)) * scale);
    q[idx] = a;
    return;
  }
  int head = blockIdx.x % 8, kv = blockIdx.x / 8 % 2,
      first = (blockIdx.x / 16) * kTimeTile + 2 * (threadIdx.x / 32);
  const auto& conv = p.kv[kv];
  int c = head * 128 + 4 * lane;
  History h[4];
  float weight[4][4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    if (first < tokens) h[j] = StartHistory(conv, c + j, first);
#pragma unroll
    for (int tap = 0; tap < 4; ++tap)
      weight[j][tap] = float(
          static_cast<const B*>(conv.weight)[p.full ? tap * 1024 + c + j : 4 * (c + j) + tap]);
  }
  __syncthreads();  // The second warp reads state before the first warp can commit it.
  if (first >= tokens) return;
  for (int t = first; t < min(first + 2, tokens); ++t) {
    int idx = t * 256 + c / 4;
    B4 a = static_cast<const B4*>(conv.x)[idx];
    float delta[4] = {};
    if (p.full) {
#pragma unroll
      for (int j = 0; j < 4; ++j) delta[j] = Delta(p, kv, t, head, j);
    }
    float x[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float raw = float(a.x[j]);
      if (conv.trace) conv.trace[(c + j) * (3 + tokens) + 3 + t] = raw;
      float w[4];
#pragma unroll
      for (int tap = 0; tap < 4; ++tap)
        w[tap] = p.full ? weight[j][tap] + delta[tap] : weight[j][tap];
      x[j] = float(Convolve(h[j], raw, w, p.full));
    }
    float ss = SumSquares(x);
    float scale = kv ? rsqrtf(__fadd_rn(ss * (1.f / 128.f), 1e-6f)) : ClipScale(ss);
#pragma unroll
    for (int j = 0; j < 4; ++j) a.x[j] = __float2bfloat16_rn(x[j] * scale);
    static_cast<B4*>(conv.y)[idx] = a;
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) FinishHistory(conv, c + j, first, h[j], 2);
}
__global__ void FusedSublayerSconv(FusedSublayerSconvParams p) {
  const auto& conv = p.conv;
  int c = blockIdx.x * blockDim.x + threadIdx.x, first = blockIdx.y * kTimeTile;
  if (c >= conv.channels) return;
  History h = StartHistory(conv, c, first);
  float w[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) w[j] = float(static_cast<const B*>(conv.weight)[4 * c + j]);
  for (int t = first; t < min(first + kTimeTile, conv.tokens); ++t) {
    int i = t * conv.channels + c;
    float x = float(static_cast<const B*>(conv.x)[i]);
    if (conv.trace) conv.trace[c * (3 + conv.tokens) + 3 + t] = x;
    float y = float(Convolve(h, x, w, false));
    auto* hidden = static_cast<B*>(p.hidden);
    if (p.mlp)
      hidden[i] = __float2bfloat16_rn(p.partial[i] + y);
    else if (p.saved_block) {
      static_cast<B*>(p.saved_block)[i] = hidden[i];
      p.partial[i] = y;
    } else
      p.partial[i] = y + float(hidden[i]);
  }
  FinishHistory(conv, c, first, h, kTimeTile);
}
}  // namespace
int flint_fused_qkv_prep(FusedQkvPrepParams p, void* s) {
  int t = p.kv[0].tokens;
  if (t <= 0 || !p.q || !p.q_scale || (p.delta_parts && p.delta_splits <= 0))
    return cudaErrorInvalidValue;
  for (const auto& kv : p.kv)
    if (kv.tokens != t || kv.channels != 1024 || kv.x == kv.y || kv.input != FLINT_BF16 ||
        kv.output != FLINT_BF16 || (p.full && !p.delta_parts && !kv.delta))
      return cudaErrorInvalidValue;
  int blocks = 16 * ((t + kTimeTile - 1) / kTimeTile) + 6 * t;
  FusedQkvPrep<<<blocks, 128, 0, static_cast<cudaStream_t>(s)>>>(p);
  return cudaGetLastError();
}
int flint_fused_sublayer_sconv(FusedSublayerSconvParams p, void* s) {
  dim3 grid((p.conv.channels + 31) / 32, (p.conv.tokens + kTimeTile - 1) / kTimeTile);
  FusedSublayerSconv<<<grid, 32, 0, static_cast<cudaStream_t>(s)>>>(p);
  return cudaGetLastError();
}
