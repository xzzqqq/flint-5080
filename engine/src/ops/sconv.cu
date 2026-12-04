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
  float* history = p.state + c;
  float a = history[0], b = history[p.channels], d = history[2 * p.channels];
  float* trace = Trace ? p.trace + c : nullptr;
  if constexpr (Trace) {
    trace[0] = a;
    trace[p.channels] = b;
    trace[2 * p.channels] = d;
  }
  for (int t = 0; t < p.tokens; ++t) {
    int i = t * p.channels + c;
    float x = Read(p.x, i, p.input);
    if constexpr (Trace) trace[(3 + t) * p.channels] = x;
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
  history[p.channels] = b;
  history[2 * p.channels] = d;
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
constexpr int kSublayerTimeTile = 4;

// A row reads its three preceding samples from persistent state and/or the immutable input.
template <typename V>
struct History {
  V a, b, d;
  __device__ void Advance(V x) {
    a = b;
    b = d;
    d = x;
  }
};
__device__ float Expand(B x) { return float(x); }
__device__ float4 Expand(B4 x) {
  return make_float4(float(x.x[0]), float(x.x[1]), float(x.x[2]), float(x.x[3]));
}

// c and stride count packs (one channel in the sublayer, four in QKV).
template <typename V, typename Input>
__device__ History<V> StartHistory(const Input* x, const V* state, V* trace, int stride, int c,
                                   int first) {
  if (first == 1) return {state[stride + c], state[2 * stride + c], Expand(x[c])};
  if (first == 2) return {state[2 * stride + c], Expand(x[c]), Expand(x[stride + c])};
  if (first) {
    x += (first - 3) * stride;
    return {Expand(x[c]), Expand(x[stride + c]), Expand(x[2 * stride + c])};
  }
  History<V> h{state[c], state[stride + c], state[2 * stride + c]};
  if (trace) {
    trace[c] = h.a;
    trace[stride + c] = h.b;
    trace[2 * stride + c] = h.d;
  }
  return h;
}
template <typename V, typename Input>
__device__ void FinishHistory(const Input* x, V* state, int stride, int c, int tokens,
                              int local_rows, History<V> h) {
  if (tokens > local_rows) {
    x += (tokens - 3) * stride;
    h = {Expand(x[c]), Expand(x[stride + c]), Expand(x[2 * stride + c])};
  }
  state[c] = h.a;
  state[stride + c] = h.b;
  state[2 * stride + c] = h.d;
}
__device__ B Convolve(History<float> h, float x, const float (&w)[4], bool dynamic) {
  float window[] = {h.a, h.b, h.d, x};
  float sum = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) sum = __fadd_rn(sum, __fmul_rn(w[j], window[dynamic ? 3 - j : j]));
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
  constexpr int stride = 1024 / 4;
  int pack = c / 4;
  auto* input = static_cast<const B4*>(conv.x);
  auto* state = reinterpret_cast<float4*>(conv.state);
  auto* trace = reinterpret_cast<float4*>(conv.trace);
  History<float4> h{};
  if (first < tokens) h = StartHistory(input, state, trace, stride, pack, first);
  float weight[4][4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
#pragma unroll
    for (int tap = 0; tap < 4; ++tap)
      weight[j][tap] = float(
          static_cast<const B*>(conv.weight)[p.full ? tap * 1024 + c + j : 4 * (c + j) + tap]);
  }
  __syncthreads();  // The second warp reads state before the first warp can commit it.
  if (first >= tokens) return;
  for (int t = first; t < min(first + 2, tokens); ++t) {
    int idx = t * stride + pack;
    B4 a = input[idx];
    float4 raw = Expand(a);
    if (trace) trace[(3 + t) * stride + pack] = raw;
    History<float> histories[] = {
        {h.a.x, h.b.x, h.d.x}, {h.a.y, h.b.y, h.d.y}, {h.a.z, h.b.z, h.d.z}, {h.a.w, h.b.w, h.d.w}};
    h.Advance(raw);
    float delta[4] = {};
    if (p.full) {
#pragma unroll
      for (int j = 0; j < 4; ++j) delta[j] = Delta(p, kv, t, head, j);
    }
    float x[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float w[4];
#pragma unroll
      for (int tap = 0; tap < 4; ++tap)
        w[tap] = p.full ? weight[j][tap] + delta[tap] : weight[j][tap];
      x[j] = float(Convolve(histories[j], float(a.x[j]), w, p.full));
    }
    float ss = SumSquares(x);
    float scale = kv ? rsqrtf(__fadd_rn(ss * (1.f / 128.f), 1e-6f)) : ClipScale(ss);
#pragma unroll
    for (int j = 0; j < 4; ++j) a.x[j] = __float2bfloat16_rn(x[j] * scale);
    static_cast<B4*>(conv.y)[idx] = a;
  }
  if (!first && !trace) FinishHistory(input, state, stride, pack, tokens, 2, h);
}
__global__ void FusedSublayerSconv(FusedSublayerSconvParams p, int rows) {
  const auto& conv = p.conv;
  int c = blockIdx.x * blockDim.x + threadIdx.x, first = blockIdx.y * rows;
  if (c >= conv.channels) return;
  auto* input = static_cast<const B*>(conv.x);
  auto h = StartHistory(input, conv.state, conv.trace, conv.channels, c, first);
  B4 taps = static_cast<const B4*>(conv.weight)[c];
  float w[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) w[j] = float(taps.x[j]);
  for (int t = first; t < min(first + rows, conv.tokens); ++t) {
    int i = t * conv.channels + c;
    float x = float(input[i]);
    if (conv.trace) conv.trace[(3 + t) * conv.channels + c] = x;
    float y = float(Convolve(h, x, w, false));
    h.Advance(x);
    auto* hidden = static_cast<B*>(p.hidden);
    if (p.mlp)
      hidden[i] = __float2bfloat16_rn(p.partial[i] + y);
    else if (p.saved_block) {
      static_cast<B*>(p.saved_block)[i] = hidden[i];
      p.partial[i] = y;
    } else
      p.partial[i] = y + float(hidden[i]);
  }
  if (!first && !conv.trace)
    FinishHistory(input, conv.state, conv.channels, c, conv.tokens, rows, h);
}
__global__ void FusedSublayerSconvPrefill(FusedSublayerSconvParams p, int rows) {
  const auto& conv = p.conv;
  const int pack = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = conv.channels / 4;
  if (pack >= stride) return;
  const int first = blockIdx.y * rows;
  auto* input = static_cast<const B4*>(conv.x);
  auto* state = reinterpret_cast<float4*>(conv.state);
  auto h = StartHistory(input, state, static_cast<float4*>(nullptr), stride, pack, first);
  float w[4][4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    B4 taps = static_cast<const B4*>(conv.weight)[pack * 4 + j];
#pragma unroll
    for (int tap = 0; tap < 4; ++tap) w[j][tap] = float(taps.x[tap]);
  }
  auto* hidden = static_cast<B4*>(p.hidden);
  auto* partial = reinterpret_cast<float4*>(p.partial);
  auto* saved = static_cast<B4*>(p.saved_block);
  for (int t = first; t < min(first + rows, conv.tokens); ++t) {
    const int idx = t * stride + pack;
    const B4 in = input[idx];
    const float4 raw = Expand(in);
    const History<float> hs[4] = {
        {h.a.x, h.b.x, h.d.x}, {h.a.y, h.b.y, h.d.y}, {h.a.z, h.b.z, h.d.z}, {h.a.w, h.b.w, h.d.w}};
    h.Advance(raw);
    float y[4];
    const float xvals[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) y[j] = float(Convolve(hs[j], xvals[j], w[j], false));
    if (p.mlp) {
      const float4 part = partial[idx];
      B4 out;
      out.x[0] = __float2bfloat16_rn(part.x + y[0]);
      out.x[1] = __float2bfloat16_rn(part.y + y[1]);
      out.x[2] = __float2bfloat16_rn(part.z + y[2]);
      out.x[3] = __float2bfloat16_rn(part.w + y[3]);
      hidden[idx] = out;
    } else if (saved) {
      saved[idx] = hidden[idx];
      partial[idx] = make_float4(y[0], y[1], y[2], y[3]);
    } else {
      const float4 hid = Expand(hidden[idx]);
      partial[idx] = make_float4(y[0] + hid.x, y[1] + hid.y, y[2] + hid.z, y[3] + hid.w);
    }
  }
  if (!first) FinishHistory(input, state, stride, pack, conv.tokens, rows, h);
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
  // Trace mode leaves state immutable, so each token can process its window independently.
  if (!p.conv.trace && p.conv.tokens > 16 && (p.conv.channels % 4) == 0) {
    constexpr int rows = 16;
    const int packs = p.conv.channels / 4;
    dim3 grid((packs + 63) / 64, (p.conv.tokens + rows - 1) / rows);
    FusedSublayerSconvPrefill<<<grid, 64, 0, static_cast<cudaStream_t>(s)>>>(p, rows);
    return cudaGetLastError();
  }
  int rows = p.conv.trace ? 1 : kSublayerTimeTile;
  dim3 grid((p.conv.channels + 31) / 32, (p.conv.tokens + rows - 1) / rows);
  FusedSublayerSconv<<<grid, 32, 0, static_cast<cudaStream_t>(s)>>>(p, rows);
  return cudaGetLastError();
}
