#include <cuda_bf16.h>

#include <type_traits>

#include "row_reduction.cuh"
#include "small_bf16_ops.h"

namespace {
using B = __nv_bfloat16;
constexpr int Hidden = 2304, Rank = 64, Rel = 384, Heads = 24, Extent = 1024;
constexpr int T1DownSplits = 15, BatchedDownSplits = 18, RelSplits = 9, GateTile = 64,
              GateTiles = Hidden / GateTile;
__host__ __device__ constexpr bool UseFastDown(int t) { return t == 4 || t == 8; }
__host__ __device__ constexpr int DownSplits(int t) {
  return UseFastDown(t) ? BatchedDownSplits : T1DownSplits;
}
__host__ __device__ constexpr int RelativeSplits(int t) { return RelSplits; }
struct alignas(16) B8 {
  B v[8];
};
constexpr unsigned FullWarp = 0xffffffff;
using Acc = float[4];
struct Fragment {
  unsigned a, b, c, d;
};
struct Pair {
  unsigned a, b;
};

__device__ void Mma(Acc& acc, Fragment a, Pair b) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
      : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
      : "r"(a.a), "r"(a.b), "r"(a.c), "r"(a.d), "r"(b.a), "r"(b.b));
}
__device__ unsigned Packed(const B* p) { return *reinterpret_cast<const unsigned*>(p); }
__device__ unsigned Pack(float a, float b) {
  unsigned packed;
  asm("cvt.rn.bf16x2.f32 %0,%2,%1;" : "=r"(packed) : "f"(a), "f"(b));
  return packed;
}

// A warp stages a 16-output by 32-channel weight panel. Each global
// transaction covers four adjacent 128-bit vectors in the same weight row.
struct alignas(16) Panel {
  B row[16][40];
  __device__ void Load(const B* weight, int stride, int lane, int rows) {
    int group = lane / 4;
#pragma unroll
    for (int r = group; r < 16; r += 8) {
      uint4 data{};
      if (r < rows) data = *reinterpret_cast<const uint4*>(weight + r * stride + 8 * (lane % 4));
      reinterpret_cast<uint4*>(row[r])[lane % 4] = data;
    }
    __syncwarp();
  }
  __device__ Fragment Get(int lane, int step) const {
    const int r = lane % 16, k = step + 8 * (lane / 16);
    const auto address = static_cast<unsigned>(__cvta_generic_to_shared(row[r] + k));
    Fragment f;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(f.a), "=r"(f.b), "=r"(f.c), "=r"(f.d)
                 : "r"(address)
                 : "memory");
    return f;
  }
};
struct BfRows {
  const B* x;
  int stride;
  __device__ Pair Get(int row, int k) const {
    auto ptr = x + row * stride + k;
    return {Packed(ptr), Packed(ptr + 8)};
  }
};
struct GateRows {
  const SmallMessageGate& g;
  __device__ Pair Get(int row, int k) const {
    bool msg = k >= Hidden;
    float inv = (msg ? g.inv_rms_msg : g.inv_rms_x)[row];
    const float* ptr = (msg ? g.msg : g.x) + row * Hidden + (msg ? k - Hidden : k);
    float2 lo = *reinterpret_cast<const float2*>(ptr),
           hi = *reinterpret_cast<const float2*>(ptr + 8);
    return {Pack(lo.x * inv, lo.y * inv), Pack(hi.x * inv, hi.y * inv)};
  }
};

// Four warps cover disjoint K slices. The output layout is shared by all
// three projections: [split, token, channel]. The last sink tile has eight rows.
template <int K, int Splits, class Rows, class Out>
__device__ void Project(Rows rows, const void* weights, Out* parts, int tokens, int width,
                        int out) {
  constexpr int panels_per_split = (K / 32 + Splits - 1) / Splits;
  static_assert(K % 32 == 0);
  __shared__ Panel panels[4];
  __shared__ float partials[4][16][16];
  int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  int count = min(16, width - out);
  Acc lo{}, hi{};
  int first = blockIdx.y * panels_per_split;
  int count_k = min(panels_per_split, K / 32 - first);
  int begin = warp * count_k / 4, end = (warp + 1) * count_k / 4;
  auto tile_ptr = [&](int panel) {
    return static_cast<const B*>(weights) + out * K + (first + panel) * 32;
  };
  for (int panel = begin; panel < end; ++panel) {
    auto& current = panels[warp];
    int k = (first + panel) * 32;
    current.Load(tile_ptr(panel), K, lane, count);
#pragma unroll
    for (int step = 0; step < 32; step += 16) {
      Fragment w = current.Get(lane, step);
      int c = k + step + 2 * (lane % 4);
      Mma(lo, w, rows.Get(min(lane / 4, tokens - 1), c));
      if (tokens > 8) Mma(hi, w, rows.Get(min(8 + lane / 4, tokens - 1), c));
    }
    __syncwarp();
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    int t = 2 * (lane % 4) + j % 2, c = lane / 4 + 8 * (j / 2);
    partials[warp][t][c] = lo[j];
    if (tokens > 8) partials[warp][8 + t][c] = hi[j];
  }
  __syncthreads();
  for (int i = threadIdx.x; i < tokens * count; i += blockDim.x) {
    int t = i / count, c = i % count;
    float sum = 0;
#pragma unroll
    for (int w = 0; w < 4; ++w) sum += partials[w][t][c];
    auto index = (blockIdx.y * tokens + t) * width + out + c;
    if constexpr (std::is_same_v<Out, B>)
      parts[index] = __float2bfloat16_rn(sum);
    else
      parts[index] = sum;
  }
}
__device__ __forceinline__ uint4 LoadCsU4(const void* ptr) {
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

// Direct register-only BF16 MMA for MessageGate down projection [Rank=64, 2*Hidden=4608] (tokens >=
// 2). Even split count (12 = 6 on x + 6 on msg) reads exclusively from x or msg with 128-bit float4
// loads and zero smem weight staging.
__global__ void MsgGateDownSplitFast(MessageGateFusedParams p, float* z) {
  constexpr int kWarps = 4;
  constexpr int kHalfSplits = BatchedDownSplits / 2;            // 6
  constexpr int kChunksPerSplit = (Hidden / kHalfSplits) / 32;  // 12
  constexpr int kChunksPerWarp = kChunksPerSplit / kWarps;      // 3
  static_assert(BatchedDownSplits % 2 == 0);
  static_assert(Hidden % (kHalfSplits * kWarps * 32) == 0);

  __shared__ float partials[kWarps][16][16];
  const int g = blockIdx.z;
  const int out = 16 * blockIdx.x;
  const int split = blockIdx.y;
  const bool is_msg = split >= kHalfSplits;
  const int half_split = is_msg ? (split - kHalfSplits) : split;
  const int tokens = p.tokens;
  const int lane = threadIdx.x % 32;
  const int warp = threadIdx.x / 32;
  const int group = lane / 4;
  const int pair = lane % 4;

  const auto& gate = p.gates[g];
  const int k_local = (half_split * kChunksPerSplit + warp * kChunksPerWarp) * 32 + 8 * pair;
  const int k_weight = (is_msg ? Hidden : 0) + k_local;
  const B* w_base = static_cast<const B*>(gate.down_weight);
  const B* w_r0 = w_base + size_t(out + group) * (2 * Hidden) + k_weight;
  const B* w_r1 = w_base + size_t(out + group + 8) * (2 * Hidden) + k_weight;

  const int t0 = min(group, tokens - 1);
  const float* src_base = is_msg ? gate.msg : gate.x;
  const float inv0 = (is_msg ? gate.inv_rms_msg : gate.inv_rms_x)[t0];
  const float* x_lo = src_base + size_t(t0) * Hidden + k_local;
  const int t1 = tokens > 8 ? min(8 + group, tokens - 1) : 0;
  const float inv1 = tokens > 8 ? (is_msg ? gate.inv_rms_msg : gate.inv_rms_x)[t1] : 0.f;
  const float* x_hi = tokens > 8 ? src_base + size_t(t1) * Hidden + k_local : nullptr;

  uint4 w0[kChunksPerWarp], w1[kChunksPerWarp];
  uint4 a0[kChunksPerWarp], a1[kChunksPerWarp];
  auto load_act = [](const float* ptr, float inv) -> uint4 {
    float4 f0 = *reinterpret_cast<const float4*>(ptr);
    float4 f1 = *reinterpret_cast<const float4*>(ptr + 4);
    return {Pack(f0.x * inv, f0.y * inv), Pack(f0.z * inv, f0.w * inv),
            Pack(f1.x * inv, f1.y * inv), Pack(f1.z * inv, f1.w * inv)};
  };
#pragma unroll
  for (int c = 0; c < kChunksPerWarp; ++c) {
    w0[c] = LoadCsU4(w_r0 + c * 32);
    w1[c] = LoadCsU4(w_r1 + c * 32);
    a0[c] = load_act(x_lo + c * 32, inv0);
    if (tokens > 8) a1[c] = load_act(x_hi + c * 32, inv1);
  }

  Acc lo{}, hi{};
#pragma unroll
  for (int c = 0; c < kChunksPerWarp; ++c) {
    Mma(lo, {w0[c].x, w1[c].x, w0[c].y, w1[c].y}, {a0[c].x, a0[c].y});
    Mma(lo, {w0[c].z, w1[c].z, w0[c].w, w1[c].w}, {a0[c].z, a0[c].w});
    if (tokens > 8) {
      Mma(hi, {w0[c].x, w1[c].x, w0[c].y, w1[c].y}, {a1[c].x, a1[c].y});
      Mma(hi, {w0[c].z, w1[c].z, w0[c].w, w1[c].w}, {a1[c].z, a1[c].w});
    }
  }

#pragma unroll
  for (int j = 0; j < 4; ++j) {
    int t = 2 * pair + (j & 1);
    int c = group + 8 * (j >> 1);
    partials[warp][t][c] = lo[j];
    if (tokens > 8) partials[warp][8 + t][c] = hi[j];
  }
  __syncthreads();

  B* dst = reinterpret_cast<B*>(z) + size_t(g * BatchedDownSplits + split) * tokens * Rank;
  for (int i = threadIdx.x; i < tokens * 16; i += blockDim.x) {
    int t = i / 16, c = i % 16;
    float sum = partials[0][t][c] + partials[1][t][c] + partials[2][t][c] + partials[3][t][c];
    dst[t * Rank + out + c] = __float2bfloat16_rn(sum);
  }
}

// Direct register-only BF16 MMA for wr_du (384x2304) and sink_proj (24x2304) (tokens >= 2).
__global__ void WrDuSinkSplitFast(AttnRelSinkParams p, float* rel, float* sink) {
  constexpr int kWarps = 4;
  constexpr int kChunksPerSplit = (Hidden / RelSplits) / 32;  // 8
  constexpr int kChunksPerWarp = kChunksPerSplit / kWarps;    // 2
  static_assert(Hidden % (RelSplits * kWarps * 32) == 0);

  __shared__ float partials[kWarps][16][16];
  const bool is_sink = blockIdx.x >= Rel / 16;
  const int width = is_sink ? Heads : Rel;
  const int out = 16 * blockIdx.x - (is_sink ? Rel : 0);
  const int count = min(16, width - out);
  const int tokens = p.tokens;
  const int lane = threadIdx.x % 32;
  const int warp = threadIdx.x / 32;
  const int group = lane / 4;
  const int pair = lane % 4;
  const int k_base = (blockIdx.y * kChunksPerSplit + warp * kChunksPerWarp) * 32 + 8 * pair;

  const B* w_base = static_cast<const B*>(is_sink ? p.sink_proj : p.wr_du);
  const B* w_r0 = w_base + size_t(out + group) * Hidden + k_base;
  const bool has_r1 = (group + 8) < count;
  const B* w_r1 = w_base + size_t(out + (has_r1 ? group + 8 : group)) * Hidden + k_base;
  const B* q_lo = static_cast<const B*>(p.q) + size_t(min(group, tokens - 1)) * Hidden + k_base;
  const B* q_hi =
      tokens > 8 ? static_cast<const B*>(p.q) + size_t(min(8 + group, tokens - 1)) * Hidden + k_base
                 : nullptr;

  uint4 w0[kChunksPerWarp], w1[kChunksPerWarp];
  uint4 x0[kChunksPerWarp], x1[kChunksPerWarp];
#pragma unroll
  for (int c = 0; c < kChunksPerWarp; ++c) {
    w0[c] = LoadCsU4(w_r0 + c * 32);
    w1[c] = has_r1 ? LoadCsU4(w_r1 + c * 32) : make_uint4(0, 0, 0, 0);
    x0[c] = *reinterpret_cast<const uint4*>(q_lo + c * 32);
    if (tokens > 8) x1[c] = *reinterpret_cast<const uint4*>(q_hi + c * 32);
  }

  Acc lo{}, hi{};
#pragma unroll
  for (int c = 0; c < kChunksPerWarp; ++c) {
    Mma(lo, {w0[c].x, w1[c].x, w0[c].y, w1[c].y}, {x0[c].x, x0[c].y});
    Mma(lo, {w0[c].z, w1[c].z, w0[c].w, w1[c].w}, {x0[c].z, x0[c].w});
    if (tokens > 8) {
      Mma(hi, {w0[c].x, w1[c].x, w0[c].y, w1[c].y}, {x1[c].x, x1[c].y});
      Mma(hi, {w0[c].z, w1[c].z, w0[c].w, w1[c].w}, {x1[c].z, x1[c].w});
    }
  }

#pragma unroll
  for (int j = 0; j < 4; ++j) {
    int t = 2 * pair + (j & 1);
    int c = group + 8 * (j >> 1);
    partials[warp][t][c] = lo[j];
    if (tokens > 8) partials[warp][8 + t][c] = hi[j];
  }
  __syncthreads();

  float* dst = is_sink ? sink : rel;
  for (int i = threadIdx.x; i < tokens * count; i += blockDim.x) {
    int t = i / count, c = i % count;
    float sum = partials[0][t][c] + partials[1][t][c] + partials[2][t][c] + partials[3][t][c];
    dst[(blockIdx.y * tokens + t) * width + out + c] = sum;
  }
}

__global__ void MsgGateDownSplitT1(MessageGateFusedParams p, float* z) {
  int g = blockIdx.z;
  Project<2 * Hidden, T1DownSplits>(GateRows{p.gates[g]}, p.gates[g].down_weight,
                                    z + g * T1DownSplits * p.tokens * Rank, p.tokens, Rank,
                                    16 * blockIdx.x);
}
__global__ void KvWeightProjSplit(const __grid_constant__ KvWeightProjParams p) {
  int j = blockIdx.z;
  Project<Hidden, FLINT_KV_WEIGHT_SPLITS>(
      BfRows{static_cast<const B*>(p.input[j]), Hidden}, p.weight[j],
      p.delta_parts + j * (FLINT_KV_WEIGHT_SPLITS)*p.tokens * 32, p.tokens, 32, 16 * blockIdx.x);
}
__global__ void WrDuSinkSplit(AttnRelSinkParams p, float* rel, float* sink) {
  bool is_sink = blockIdx.x >= Rel / 16;
  Project<Hidden, RelSplits>(BfRows{static_cast<const B*>(p.q), Hidden},
                             is_sink ? p.sink_proj : p.wr_du, is_sink ? sink : rel, p.tokens,
                             is_sink ? Heads : Rel, 16 * blockIdx.x - (is_sink ? Rel : 0));
}

__global__ void MsgGateUpMix(MessageGateFusedParams p, const float* parts, float* tmp) {
  __shared__ __align__(16) B z[16][Rank + 8];
  constexpr int warps = GateTile / 8;
  __shared__ float projection[2][16][GateTile + 4];
  int g = blockIdx.y, warp = threadIdx.x / 32, lane = threadIdx.x % 32, tokens = p.tokens;
  const auto& gate = p.gates[g];
  if (!UseFastDown(tokens)) {
    for (int i = threadIdx.x; i < tokens * Rank; i += blockDim.x) {
      float sum = 0.f;
      bool singleton = (tokens % 8 == 1 && i / Rank == tokens - 1);
      for (int s = 0; s < T1DownSplits; ++s) {
        float part = parts[(g * T1DownSplits + s) * tokens * Rank + i];
        sum += singleton ? part : float(__float2bfloat16_rn(part));
      }
      z[i / Rank][i % Rank] = __float2bfloat16_rn(sum);
    }
  } else {
    const auto* parts_b2 = reinterpret_cast<const __nv_bfloat162*>(parts) +
                           size_t(g * BatchedDownSplits) * tokens * (Rank / 2);
    for (int i = threadIdx.x; i < tokens * (Rank / 2); i += blockDim.x) {
      float2 sum{};
#pragma unroll
      for (int split = 0; split < BatchedDownSplits; ++split) {
        auto val = __bfloat1622float2(parts_b2[split * tokens * (Rank / 2) + i]);
        sum.x += val.x;
        sum.y += val.y;
      }
      reinterpret_cast<__nv_bfloat162*>(z[i / (Rank / 2)])[i % (Rank / 2)] =
          __floats2bfloat162_rn(sum.x, sum.y);
    }
  }
  __syncthreads();
  // The two warp groups share z and compute forget and gain concurrently.
  if (tokens == 1) {
    int group = threadIdx.x / 8, k0 = 8 * (lane % 8);
    auto a = *reinterpret_cast<const B8*>(z[0] + k0);
    for (int c = group; c < GateTile; c += blockDim.x / 8) {
      int i = blockIdx.x * GateTile + c;
      auto f =
          *reinterpret_cast<const B8*>(static_cast<const B*>(gate.forget_weight) + i * Rank + k0);
      auto b =
          *reinterpret_cast<const B8*>(static_cast<const B*>(gate.gain_weight) + i * Rank + k0);
      float forget = 0, gain = 0;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        forget = fmaf(float(a.v[j]), float(f.v[j]), forget);
        gain = fmaf(float(a.v[j]), float(b.v[j]), gain);
      }
      for (int d = 4; d; d /= 2) {
        forget += __shfl_down_sync(FullWarp, forget, d, 8);
        gain += __shfl_down_sync(FullWarp, gain, d, 8);
      }
      if (!(lane % 8))
        tmp[g * Hidden + i] = __fadd_rn(__fmul_rn(1.f - tanhf(forget), gate.x[i]),
                                        __fmul_rn(tanhf(gain), gate.msg[i]));
    }
    return;
  }
  const int side = warp / (warps / 2), column = (warp % (warps / 2)) * 16;
  const int first = blockIdx.x * GateTile + column;
  const int group = lane / 4, pair = lane % 4;
  const B* w = static_cast<const B*>(side ? gate.gain_weight : gate.forget_weight);
  const B* w_r0 = w + size_t(first + group) * Rank + 8 * pair;
  const B* w_r1 = w + size_t(first + group + 8) * Rank + 8 * pair;

  // Rank == 64 is only two 32-element chunks: prefetch both into registers with zero smem staging.
  uint4 w0_0 = LoadCsU4(w_r0), w0_1 = LoadCsU4(w_r0 + 32);
  uint4 w1_0 = LoadCsU4(w_r1), w1_1 = LoadCsU4(w_r1 + 32);

  const B* z_lo = z[min(group, tokens - 1)] + 8 * pair;
  uint4 a0_0 = *reinterpret_cast<const uint4*>(z_lo);
  uint4 a0_1 = *reinterpret_cast<const uint4*>(z_lo + 32);
  Acc accum[2]{};
  Mma(accum[0], {w0_0.x, w1_0.x, w0_0.y, w1_0.y}, {a0_0.x, a0_0.y});
  Mma(accum[0], {w0_0.z, w1_0.z, w0_0.w, w1_0.w}, {a0_0.z, a0_0.w});
  Mma(accum[0], {w0_1.x, w1_1.x, w0_1.y, w1_1.y}, {a0_1.x, a0_1.y});
  Mma(accum[0], {w0_1.z, w1_1.z, w0_1.w, w1_1.w}, {a0_1.z, a0_1.w});
  if (tokens > 8) {
    const B* z_hi = z[min(8 + group, tokens - 1)] + 8 * pair;
    uint4 a1_0 = *reinterpret_cast<const uint4*>(z_hi);
    uint4 a1_1 = *reinterpret_cast<const uint4*>(z_hi + 32);
    Mma(accum[1], {w0_0.x, w1_0.x, w0_0.y, w1_0.y}, {a1_0.x, a1_0.y});
    Mma(accum[1], {w0_0.z, w1_0.z, w0_0.w, w1_0.w}, {a1_0.z, a1_0.w});
    Mma(accum[1], {w0_1.x, w1_1.x, w0_1.y, w1_1.y}, {a1_1.x, a1_1.y});
    Mma(accum[1], {w0_1.z, w1_1.z, w0_1.w, w1_1.w}, {a1_1.z, a1_1.w});
  }
#pragma unroll
  for (int batch = 0; batch < 2; ++batch) {
    if (batch && tokens <= 8) break;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int t = batch * 8 + 2 * pair + (j & 1);
      if (t < tokens) projection[side][t][column + group + 8 * (j >> 1)] = accum[batch][j];
    }
  }
  __syncthreads();
  for (int t = warp; t < tokens; t += warps) {
#pragma unroll
    for (int c = lane; c < GateTile; c += 32) {
      int i = t * Hidden + blockIdx.x * GateTile + c;
      float y = __fadd_rn(__fmul_rn(1.f - tanhf(projection[0][t][c]), gate.x[i]),
                          __fmul_rn(tanhf(projection[1][t][c]), gate.msg[i]));
      tmp[g * tokens * Hidden + i] = y;
      if (blockIdx.x >= 4 && blockIdx.x < 32) {
        float sq = __fmul_rn(y, y);
        float b = __shfl_sync(FullWarp, sq, 1, 4);
        float c2 = __shfl_sync(FullWarp, sq, 2, 4);
        float d = __shfl_sync(FullWarp, sq, 3, 4);
        if (lane % 4 == 0) {
          auto* sums = tmp + p.num_gates * tokens * Hidden + (g * tokens + t) * 448;
          sums[(blockIdx.x * GateTile + c) / 4 - 64] = ((sq + b) + c2) + d;
        }
      }
    }
  }
}
__global__ void MsgGateApplyNorm(MessageGateFusedParams p, const float* tmp) {
  __shared__ float buf[512];
  int g = blockIdx.y, t = blockIdx.x;
  const float* row = tmp + (g * p.tokens + t) * Hidden;
  float inv = flint::row::InvRms(Hidden, [&](int c) { return row[c]; }, buf);
  auto* out = static_cast<B*>(p.gates[g].y_bf16) + t * Hidden;
  auto* w = static_cast<const B*>(p.gates[g].norm_weight);
  for (int c = threadIdx.x; c < Hidden; c += blockDim.x)
    out[c] = __float2bfloat16_rn(row[c] * inv * float(w[c]));
}
// Each entry is one lane of the 512-thread InvRms tree. Its first 64
// lanes accumulate a second quad component-wise before folding the quad.
__device__ float GateQuadSquares(float4 a, float4 b = {}) {
  auto pair = [](float x, float y) { return __fmul_rn(x, x) + __fmul_rn(y, y); };
  return ((pair(a.x, b.x) + pair(a.y, b.y)) + pair(a.z, b.z)) + pair(a.w, b.w);
}

__global__ void MsgGateApplyNormSplit(const __grid_constant__ MessageGateFusedParams p,
                                      const float4* tmp, const float* roots) {
  int t = blockIdx.y, g = blockIdx.z, row = g * p.tokens + t;
  int i = blockIdx.x * 192 + threadIdx.x;
  const int tid = threadIdx.x;
  __shared__ float half[32];
  __shared__ float s_inv;
  float my_ss = 0.f;
  if (tid < 64) {
    const auto* x = tmp + row * (Hidden / 4);
    const auto* tail = roots + row * 448 + tid;
    float a = GateQuadSquares(x[tid], x[512 + tid]) + tail[192];
    float b = tail[64] + tail[320];
    float c = tail[0] + tail[256];
    float d = tail[128] + tail[384];
    my_ss = (a + b) + (c + d);
    if (tid >= 32) half[tid - 32] = my_ss;
  }
  __syncthreads();
  if (tid < 32) {
    float ss = my_ss + half[tid];
    for (int d = 16; d; d /= 2) ss += __shfl_down_sync(FullWarp, ss, d);
    if (!tid) s_inv = rsqrtf(__fadd_rn(__fmul_rn(ss, 1.f / Hidden), 1e-6f));
  }
  __syncthreads();
  float inv = s_inv;
  struct alignas(8) B4 {
    __nv_bfloat162 lo, hi;
  };
  auto w = static_cast<const B4*>(p.gates[g].norm_weight)[i];
  auto lo = __bfloat1622float2(w.lo), hi = __bfloat1622float2(w.hi);
  auto y = tmp[row * (Hidden / 4) + i];
  static_cast<B4*>(p.gates[g].y_bf16)[t * (Hidden / 4) + i] = {
      __floats2bfloat162_rn(y.x * inv * lo.x, y.y * inv * lo.y),
      __floats2bfloat162_rn(y.z * inv * hi.x, y.w * inv * hi.y)};
}
__global__ void RelReduceClip(AttnRelSinkParams p, const float* __restrict__ rel,
                              const float* __restrict__ sink, B* __restrict__ clipped) {
  int t = blockIdx.y;
  int h_group = blockIdx.x;  // 0..5, 4 heads per CTA = 64 active channels (2 full warps)
  int tid = threadIdx.x;
  if (h_group == 0 && tid < Heads) {
    float sum = 0.f;
#pragma unroll
    for (int s = 0; s < RelSplits; ++s) sum += sink[(s * p.tokens + t) * Heads + tid];
    static_cast<B*>(p.sink)[t * Heads + tid] = __float2bfloat16_rn(sum);
  }
  int head = h_group * 4 + (tid >> 4);
  int lane16 = tid & 15;
  int chan = head * 16 + lane16;
  float sum = 0.f;
#pragma unroll
  for (int s = 0; s < RelSplits; ++s)
    sum += float(__float2bfloat16_rn(rel[(s * p.tokens + t) * Rel + chan]));
  float value = float(__float2bfloat16_rn(sum)) * float(static_cast<const B*>(p.clip_scale)[chan]);
  float ss = __fmul_rn(value, value);
  for (int d = 8; d; d >>= 1) ss += __shfl_down_sync(FullWarp, ss, d, 16);
  ss = __shfl_sync(FullWarp, ss, 0, 16);
  float v = float(__float2bfloat16_rn(value * fminf(1.f, 8.f * __frcp_rn(sqrtf(ss) + 1e-6f))));
  if (p.full) {
    int pos = p.d_pos ? *p.d_pos + p.pos_offset : p.position;
    int d = p.tree ? int(p.tree->depth[t]) : t;
    v *= 1.f + 0.1f * logf(fmaxf(1.f, (pos + d + 1) / 8192.f));
  }
  clipped[(t * Heads + head) * 16 + lane16] = __float2bfloat16_rn(v);
}

__global__ void RelProjectBias(AttnRelSinkParams p, const B* __restrict__ clipped) {
  __shared__ __align__(16) B weights[16][24];
  int first = blockIdx.x * 16;
  int warp = threadIdx.x / 32;
  int lane = threadIdx.x % 32;
  if (threadIdx.x < 32) {
    int k = threadIdx.x >> 1;
    int c = (threadIdx.x & 1) * 8;
    *reinterpret_cast<uint4*>(weights[k] + c) = *reinterpret_cast<const uint4*>(
        static_cast<const B*>(p.rel_logits_proj) + k * Extent + first + c);
  }
  __syncthreads();

  unsigned addr0 = static_cast<unsigned>(__cvta_generic_to_shared(weights[lane % 16]));
  unsigned addr1 = static_cast<unsigned>(__cvta_generic_to_shared(weights[lane % 16] + 8));
  Pair b0, b1;
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
               : "=r"(b0.a), "=r"(b0.b)
               : "r"(addr0)
               : "memory");
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
               : "=r"(b1.a), "=r"(b1.b)
               : "r"(addr1)
               : "memory");

  const int total_rows = p.tokens * Heads;
  const int group = lane / 4;
  const int pair = lane % 4;
  const int k_off = 2 * pair;
  for (int row_base = warp * 16; row_base < total_rows; row_base += 4 * 16) {
    int r0 = min(row_base + group, total_rows - 1);
    int r1 = min(row_base + group + 8, total_rows - 1);
    const B* p0 = clipped + r0 * 16 + k_off;
    const B* p1 = clipped + r1 * 16 + k_off;
    Fragment a = {Packed(p0), Packed(p1), Packed(p0 + 8), Packed(p1 + 8)};
    Acc acc0{}, acc1{};
    Mma(acc0, a, b0);
    Mma(acc1, a, b1);
    int row0 = row_base + group;
    int row1 = row_base + group + 8;
    if (row0 < total_rows) {
      B* dst0 = static_cast<B*>(p.bias) + size_t(row0) * Extent + first + k_off;
      *reinterpret_cast<unsigned*>(dst0) = Pack(acc0[0], acc0[1]);
      *reinterpret_cast<unsigned*>(dst0 + 8) = Pack(acc1[0], acc1[1]);
    }
    if (row1 < total_rows) {
      B* dst1 = static_cast<B*>(p.bias) + size_t(row1) * Extent + first + k_off;
      *reinterpret_cast<unsigned*>(dst1) = Pack(acc0[2], acc0[3]);
      *reinterpret_cast<unsigned*>(dst1 + 8) = Pack(acc1[2], acc1[3]);
    }
  }
}
}  // namespace
size_t flint_message_gate_scratch_bytes(int gates, int tokens) {
  return size_t(gates) * tokens * (DownSplits(tokens) * Rank + Hidden + (tokens == 1 ? 0 : 448)) *
         sizeof(float);
}
int flint_message_gate_fused(MessageGateFusedParams p, void* scratch, void* stream) {
  if ((p.num_gates != 1 && p.num_gates != 3) || p.tokens < 1 || p.tokens > 16 || !scratch)
    return cudaErrorInvalidValue;
  auto s = static_cast<cudaStream_t>(stream);
  auto z = static_cast<float*>(scratch),
       tmp = z + p.num_gates * DownSplits(p.tokens) * p.tokens * Rank;
  if (UseFastDown(p.tokens))
    MsgGateDownSplitFast<<<dim3(Rank / 16, BatchedDownSplits, p.num_gates), 128, 0, s>>>(p, z);
  else
    MsgGateDownSplitT1<<<dim3(Rank / 16, T1DownSplits, p.num_gates), 128, 0, s>>>(p, z);
  if (auto e = cudaGetLastError()) return e;
  dim3 grid(GateTiles, p.num_gates);
  MsgGateUpMix<<<grid, GateTile * 4, 0, s>>>(p, z, tmp);
  if (auto e = cudaGetLastError()) return e;
  if (p.tokens == 1) {
    MsgGateApplyNorm<<<dim3(1, p.num_gates), 512, 0, s>>>(p, tmp);
  } else {
    auto* mixed = reinterpret_cast<const float4*>(tmp);
    auto* roots = tmp + p.num_gates * p.tokens * Hidden;
    MsgGateApplyNormSplit<<<dim3(3, p.tokens, p.num_gates), 192, 0, s>>>(p, mixed, roots);
  }
  return cudaGetLastError();
}
size_t flint_attn_rel_sink_scratch_bytes(int tokens) {
  return size_t(tokens) * RelativeSplits(tokens) * (Rel + Heads) * sizeof(float) +
         size_t(tokens) * Rel * sizeof(B);
}
int flint_attn_rel_sink_fused(AttnRelSinkParams p, void* scratch, void* stream) {
  if (p.tokens < 1 || p.tokens > 16 || !scratch) return cudaErrorInvalidValue;
  auto s = static_cast<cudaStream_t>(stream);
  auto* rel = static_cast<float*>(scratch);
  auto* sink = rel + RelativeSplits(p.tokens) * p.tokens * Rel;
  auto* clipped = reinterpret_cast<B*>(sink + RelativeSplits(p.tokens) * p.tokens * Heads);
  if (p.tokens == 1)
    WrDuSinkSplit<<<dim3(26, RelativeSplits(p.tokens)), 128, 0, s>>>(p, rel, sink);
  else
    WrDuSinkSplitFast<<<dim3(26, RelativeSplits(p.tokens)), 128, 0, s>>>(p, rel, sink);
  if (auto e = cudaGetLastError()) return e;
  RelReduceClip<<<dim3(6, p.tokens), 64, 0, s>>>(p, rel, sink, clipped);
  if (auto e = cudaGetLastError()) return e;
  RelProjectBias<<<64, 128, 0, s>>>(p, clipped);
  return cudaGetLastError();
}
int flint_kv_weight_splits(int tokens) {
  (void)tokens;
  return FLINT_KV_WEIGHT_SPLITS;
}
int flint_kv_weight_proj_fused(KvWeightProjParams p, void* stream) {
  if (p.tokens < 1 || p.tokens > 16 || !p.delta_parts) return cudaErrorInvalidValue;
  KvWeightProjSplit<<<dim3(2, flint_kv_weight_splits(p.tokens), 2), 128, 0,
                      static_cast<cudaStream_t>(stream)>>>(p);
  return cudaGetLastError();
}
