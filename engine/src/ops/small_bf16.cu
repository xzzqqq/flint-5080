#include <cuda_bf16.h>

#include <type_traits>

#include "row_reduction.cuh"
#include "small_bf16_ops.h"

namespace {
using B = __nv_bfloat16;
constexpr int Hidden = 2304, Rank = 64, Rel = 384, Heads = 24, Extent = 1024;
constexpr int BatchedDownSplits = 15, RelSplits = 9, GateTile = 64, GateTiles = Hidden / GateTile;
__host__ __device__ constexpr int DownSplits(int t) { return t == 1 ? 1 : BatchedDownSplits; }
__host__ __device__ constexpr int RelativeSplits(int t) { return t == 1 ? 1 : RelSplits; }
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
  __device__ void Stage(const B* weight, int stride, int lane, int rows) {
#pragma unroll
    for (int r = lane / 4; r < 16; r += 8) {
      int valid = r < rows ? 16 : 0;
      auto src = weight + (r < rows ? r : 0) * stride + 8 * (lane % 4);
      auto dst = uint32_t(__cvta_generic_to_shared(&row[r][8 * (lane % 4)]));
      asm volatile("cp.async.cg.shared.global [%0],[%1],16,%2;" ::"r"(dst), "l"(src), "r"(valid)
                   : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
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
  __device__ float Single(int k) const { return float(x[k]); }
  __device__ Pair Get(int row, int k) const {
    auto ptr = x + row * stride + k;
    return {Packed(ptr), Packed(ptr + 8)};
  }
};
struct GateRows {
  const SmallMessageGate& g;
  __device__ float Single(int k) const {
    const bool message = k >= Hidden;
    float x = message ? g.msg[k - Hidden] : g.x[k];
    return float(__float2bfloat16_rn(x * (message ? *g.inv_rms_msg : *g.inv_rms_x)));
  }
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
template <int K, int Splits, bool Pipeline = false, class Rows, class Out>
__device__ void Project(Rows rows, const void* weights, Out* parts, int tokens, int width,
                        int out) {
  // The BF16-output GEMV accumulates every 32nd channel before the warp tree.
  if (tokens == 1) {
    int lane = threadIdx.x % 32, c = out + threadIdx.x / 32;
    float dot = 0;
    for (int k = lane; k < K; k += 32)
      dot = fmaf(rows.Single(k), float(static_cast<const B*>(weights)[c * K + k]), dot);
    for (int d = 16; d; d /= 2) dot += __shfl_down_sync(FullWarp, dot, d);
    if (!lane) parts[c] = dot;
    return;
  }
  constexpr int panels_per_split = (K / 32 + Splits - 1) / Splits;
  static_assert(K % 32 == 0);
  __shared__ Panel panels[Pipeline ? 8 : 4];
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
  if constexpr (Pipeline) {
    if (begin < end) panels[warp].Stage(tile_ptr(begin), K, lane, count);
  }
  for (int panel = begin, stage = 0; panel < end; ++panel, stage ^= 1) {
    auto& current = panels[warp + (Pipeline ? stage * 4 : 0)];
    int k = (first + panel) * 32;
    if constexpr (Pipeline) {
      asm volatile("cp.async.wait_group 0;" ::: "memory");
      __syncwarp();
      if (panel + 1 < end)
        panels[warp + 4 * (stage ^ 1)].Stage(tile_ptr(panel + 1), K, lane, count);
    } else {
      current.Load(tile_ptr(panel), K, lane, count);
    }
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
__global__ void MsgGateDownSplit(MessageGateFusedParams p, float* z) {
  int g = blockIdx.z;
  if (p.tokens == 8) {
    Project<2 * Hidden, BatchedDownSplits, true>(
        GateRows{p.gates[g]}, p.gates[g].down_weight,
        reinterpret_cast<B*>(z) + g * BatchedDownSplits * 8 * Rank, 8, Rank, 16 * blockIdx.x);
    return;
  }
  Project<2 * Hidden, BatchedDownSplits>(GateRows{p.gates[g]}, p.gates[g].down_weight,
                                         z + g * DownSplits(p.tokens) * p.tokens * Rank, p.tokens,
                                         Rank, (p.tokens == 1 ? 4 : 16) * blockIdx.x);
}
__global__ void KvWeightProjSplit(const __grid_constant__ KvWeightProjParams p) {
  int j = blockIdx.z;
  Project<Hidden, FLINT_KV_WEIGHT_SPLITS>(
      BfRows{static_cast<const B*>(p.input[j]), Hidden}, p.weight[j],
      p.delta_parts + j * (p.tokens == 1 ? 1 : FLINT_KV_WEIGHT_SPLITS) * p.tokens * 32, p.tokens,
      32, (p.tokens == 1 ? 4 : 16) * blockIdx.x);
}
__global__ void WrDuSinkSplit(AttnRelSinkParams p, float* rel, float* sink) {
  bool is_sink = blockIdx.x >= Rel / (p.tokens == 1 ? 4 : 16);
  Project<Hidden, RelSplits>(BfRows{static_cast<const B*>(p.q), Hidden},
                             is_sink ? p.sink_proj : p.wr_du, is_sink ? sink : rel, p.tokens,
                             is_sink ? Heads : Rel,
                             (p.tokens == 1 ? 4 : 16) * blockIdx.x - (is_sink ? Rel : 0));
}

__global__ void MsgGateUpMix(MessageGateFusedParams p, const float* parts, float* tmp) {
  __shared__ __align__(16) B z[16][Rank + 8];
  constexpr int warps = GateTile / 8;
  __shared__ Panel weights[warps];
  __shared__ float projection[2][16][GateTile + 4];
  int g = blockIdx.y, warp = threadIdx.x / 32, lane = threadIdx.x % 32, tokens = p.tokens;
  const auto& gate = p.gates[g];
  if (tokens == 8) {
    for (int i = threadIdx.x; i < 8 * Rank / 2; i += blockDim.x) {
      float2 sum{};
#pragma unroll
      for (int split = 0; split < BatchedDownSplits; ++split) {
        auto val = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(
            parts)[(g * BatchedDownSplits + split) * 8 * Rank / 2 + i]);
        sum.x += val.x;
        sum.y += val.y;
      }
      reinterpret_cast<__nv_bfloat162*>(z[i / (Rank / 2)])[i % (Rank / 2)] =
          __floats2bfloat162_rn(sum.x, sum.y);
    }
  } else
    for (int i = threadIdx.x; i < tokens * Rank; i += blockDim.x) {
      float sum = 0;
      // Match the BF16 cuBLAS split epilogue for batched down projections.
      // RunParityRowMatmul dispatches a terminal singleton as a separate GEMV.
      bool singleton = (tokens % 8 == 1 && i / Rank == tokens - 1);
      for (int s = 0; s < DownSplits(tokens); ++s) {
        float part = parts[(g * DownSplits(tokens) + s) * tokens * Rank + i];
        sum += singleton ? part : float(__float2bfloat16_rn(part));
      }
      z[i / Rank][i % Rank] = __float2bfloat16_rn(sum);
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
  int side = warp / (warps / 2), column = (warp % (warps / 2)) * 16;
  int first = blockIdx.x * GateTile + column;
  auto* w = static_cast<const B*>(side ? gate.gain_weight : gate.forget_weight);
  Acc accum[2]{};
#pragma unroll
  for (int k = 0; k < Rank; k += 32) {
    weights[warp].Load(w + first * Rank + k, Rank, lane, 16);
#pragma unroll
    for (int step = 0; step < 32; step += 16) {
      auto a = weights[warp].Get(lane, step);
      int c = k + step + 2 * (lane % 4);
#pragma unroll
      for (int batch = 0; batch < 2; ++batch) {
        if (batch && tokens <= 8) break;
        auto row = z[min(batch * 8 + lane / 4, tokens - 1)];
        Mma(accum[batch], a, {Packed(row + c), Packed(row + c + 8)});
      }
    }
    __syncwarp();
  }
#pragma unroll
  for (int batch = 0; batch < 2; ++batch) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int t = batch * 8 + 2 * (lane % 4) + j % 2;
      if (t < tokens) projection[side][t][column + lane / 4 + 8 * (j / 2)] = accum[batch][j];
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
  int i = blockIdx.x * 64 + threadIdx.x;
  const int lane = threadIdx.x;
  const auto* x = tmp + row * (Hidden / 4);
  const auto* tail = roots + row * 448 + lane;
  // Fold tree strides 256, 128 and 64 independently in each of 64 lanes.
  float a = GateQuadSquares(x[lane], x[512 + lane]) + tail[192];
  float b = tail[64] + tail[320];
  float c = tail[0] + tail[256];
  float d = tail[128] + tail[384];
  __shared__ float half[32];
  float ss = (a + b) + (c + d);
  if (lane >= 32) half[lane - 32] = ss;
  __syncthreads();
  if (lane < 32) ss += half[lane];

  for (int d = 16; d; d /= 2) ss += __shfl_down_sync(FullWarp, ss, d);
  if (!lane) half[0] = ss;
  __syncthreads();
  ss = half[0];
  float inv = rsqrtf(__fadd_rn(__fmul_rn(ss, 1.f / Hidden), 1e-6f));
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
__global__ void RelClipLogits(AttnRelSinkParams p, const float* rel, const float* sink) {
  __shared__ __align__(16) B clipped[Heads][16];
  __shared__ __align__(16) B weights[16][64];
  int t = blockIdx.y, lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  int tile = blockDim.x / 4, first = blockIdx.x * tile;
  if (!blockIdx.x && threadIdx.x < Heads) {
    float sum = 0;
    for (int s = 0; s < RelativeSplits(p.tokens); ++s)
      sum += sink[(s * p.tokens + t) * Heads + threadIdx.x];
    static_cast<B*>(p.sink)[t * Heads + threadIdx.x] = __float2bfloat16_rn(sum);
  }
  for (int i = threadIdx.x; i < 16 * tile / 8; i += blockDim.x) {
    int k = i / (tile / 8), c = i % (tile / 8) * 8;
    *reinterpret_cast<uint4*>(weights[k] + c) = *reinterpret_cast<const uint4*>(
        static_cast<const B*>(p.rel_logits_proj) + k * Extent + first + c);
  }
  for (int i = threadIdx.x; i < Rel; i += blockDim.x) {
    float sum = 0;
    // The batched BF16 GEMM rounds each 256-channel split before its FP32 reduction.
    for (int s = 0; s < RelativeSplits(p.tokens); ++s) {
      float part = rel[(s * p.tokens + t) * Rel + i];
      sum += p.tokens == 1 ? part : float(__float2bfloat16_rn(part));
    }
    float value = float(__float2bfloat16_rn(sum)) * float(static_cast<const B*>(p.clip_scale)[i]);
    float ss = __fmul_rn(value, value);
    for (int d = 8; d; d /= 2) ss += __shfl_down_sync(FullWarp, ss, d, 16);
    ss = __shfl_sync(FullWarp, ss, 0, 16);
    float v = float(__float2bfloat16_rn(value * fminf(1.f, 8.f * __frcp_rn(sqrtf(ss) + 1e-6f))));
    if (p.full) {
      int pos = p.d_pos ? *p.d_pos + p.pos_offset : p.position;
      int d = p.tree ? int(p.tree->depth[t]) : t;
      v *= 1.f + 0.1f * logf(fmaxf(1.f, (pos + d + 1) / 8192.f));
    }
    clipped[i / 16][i % 16] = __float2bfloat16_rn(v);
  }
  __syncthreads();
  int k = 2 * (lane % 4);
  // Load the two 8x8 K panels transposed into the col-major MMA operand.
  unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(weights[lane % 16] + warp * 8));
  Pair b;
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
               : "=r"(b.a), "=r"(b.b)
               : "r"(address)
               : "memory");
#pragma unroll
  for (int base = 0; base < Heads; base += 16) {
    int h = base + lane / 4;
    Fragment a = {Packed(clipped[h] + k), Packed(clipped[base ? h : h + 8] + k),
                  Packed(clipped[h] + k + 8), Packed(clipped[base ? h : h + 8] + k + 8)};
    Acc result{};
    Mma(result, a, b);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      int head = h + 8 * i;
      if (head < Heads) {
        auto* dst = static_cast<B*>(p.bias) + (t * Heads + head) * Extent + first + warp * 8 + k;
        *reinterpret_cast<unsigned*>(dst) = Pack(result[2 * i], result[2 * i + 1]);
      }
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
  MsgGateDownSplit<<<dim3(Rank / (p.tokens == 1 ? 4 : 16), DownSplits(p.tokens), p.num_gates), 128,
                     0, s>>>(p, z);
  if (auto e = cudaGetLastError()) return e;
  dim3 grid(GateTiles, p.num_gates);
  MsgGateUpMix<<<grid, GateTile * 4, 0, s>>>(p, z, tmp);
  if (auto e = cudaGetLastError()) return e;
  if (p.tokens == 1) {
    MsgGateApplyNorm<<<dim3(1, p.num_gates), 512, 0, s>>>(p, tmp);
  } else {
    auto* mixed = reinterpret_cast<const float4*>(tmp);
    auto* roots = tmp + p.num_gates * p.tokens * Hidden;
    MsgGateApplyNormSplit<<<dim3(9, p.tokens, p.num_gates), 64, 0, s>>>(p, mixed, roots);
  }
  return cudaGetLastError();
}
size_t flint_attn_rel_sink_scratch_bytes(int tokens) {
  return size_t(tokens) * RelativeSplits(tokens) * (Rel + Heads) * sizeof(float);
}
int flint_attn_rel_sink_fused(AttnRelSinkParams p, void* scratch, void* stream) {
  if (p.tokens < 1 || p.tokens > 16 || !scratch) return cudaErrorInvalidValue;
  auto s = static_cast<cudaStream_t>(stream);
  auto rel = static_cast<float*>(scratch), sink = rel + RelativeSplits(p.tokens) * p.tokens * Rel;
  WrDuSinkSplit<<<dim3(p.tokens == 1 ? (Rel + Heads) / 4 : 26, RelativeSplits(p.tokens)), 128, 0,
                  s>>>(p, rel, sink);
  if (auto e = cudaGetLastError()) return e;
  int tile = p.tokens <= 3 ? 32 : 64;
  RelClipLogits<<<dim3(Extent / tile, p.tokens), tile * 4, 0, s>>>(p, rel, sink);
  return cudaGetLastError();
}
int flint_kv_weight_splits(int tokens) { return tokens == 1 ? 1 : FLINT_KV_WEIGHT_SPLITS; }
int flint_kv_weight_proj_fused(KvWeightProjParams p, void* stream) {
  if (p.tokens < 1 || p.tokens > 16 || !p.delta_parts) return cudaErrorInvalidValue;
  KvWeightProjSplit<<<dim3(p.tokens == 1 ? 8 : 2, flint_kv_weight_splits(p.tokens), 2), 128, 0,
                      static_cast<cudaStream_t>(stream)>>>(p);
  return cudaGetLastError();
}
