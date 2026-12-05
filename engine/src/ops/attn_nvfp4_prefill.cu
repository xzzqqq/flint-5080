#include <math_constants.h>

#include "attn_common.cuh"

namespace {
__device__ FragA MakeQueryFragment(Nvfp4AttentionParams p, int row, int pair, int k) {
  FragA a;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    int r = row + (i % 2) * 8, c = k * 16 + (i / 2) * 8 + pair * 2, at = QueryIndex(r) * 128 + c;
    float2 values = r < p.tokens * 3
                        ? __bfloat1622float2(static_cast<const __nv_bfloat162*>(p.q)[at / 2])
                        : make_float2(0.f, 0.f);
    a.x[i] = HalfPair(values.x, values.y);
  }
  return a;
}

__device__ FragA QueryFragment(const uint4& src) {
  FragA a;
  asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
               : "=r"(a.x[0]), "=r"(a.x[1]), "=r"(a.x[2]), "=r"(a.x[3])
               : "r"(uint32_t(__cvta_generic_to_shared(&src))));
  return a;
}

template <int lanes>
__device__ void StageQueries(uint4 (&dst)[8][lanes], Nvfp4AttentionParams p, int row, int pair,
                             int lane) {
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    FragA a = MakeQueryFragment(p, row, pair, k);
    dst[k][lane] = make_uint4(a.x[0], a.x[1], a.x[2], a.x[3]);
  }
}

// One warp owns sixteen GQA rows for the entire reduction. The CTA double-buffers packed
// K/V. Each lane owns four FP32 output channels per eight-channel panel.
template <bool Project, bool HalfAccum>
__global__ __maxnreg__(208) void Nvfp4PrefillMma(Nvfp4AttentionParams p,
                                                 const void* table = nullptr,
                                                 const void* rel_scale = nullptr) {
  __shared__ PackedTile tiles[2];
  int base = Position(p.position, p.d_pos, p.pos_offset);
  int splits = LiveSplits(p, base, gridDim.z), split = blockIdx.z;
  if (split >= splits) return;
  int first = (gridDim.y - 1 - blockIdx.y) * 64, lane = threadIdx.x % 32, group = lane / 4,
      pair = lane % 4;
  int row = first + (threadIdx.x / 32) * 16 + group;
  int end = base + min(p.tokens, (first + 63) / 3 + 1);
  __shared__ uint4 queries[8][128];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    FragA q = MakeQueryFragment(p, row, pair, k);
    if constexpr (HalfAccum) {
      // Scale Q by 1/8 before half accumulation. K retains its dequantized FP16 value.
#pragma unroll
      for (auto& x : q.x) asm("mul.rn.f16x2 %0,%0,%1;" : "+r"(x) : "r"(0x30003000u));
    }
    queries[k][threadIdx.x] = make_uint4(q.x[0], q.x[1], q.x[2], q.x[3]);
  }
  int query[2];
  // Keep the persistent peak and denominator per query row in shared memory.
  // Only the four lanes of that row use them; reductions stay within their warp.
  __shared__ volatile float state[2][64];
  auto peak = state[0] + (row - first);
  auto denom = state[1] + (row - first);
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    int qr = row + 8 * r;
    query[r] = qr < p.tokens * 3 ? QueryIndex(qr) : -1;
    bool sink = !split && query[r] >= 0;
    if (!pair) peak[8 * r] = sink ? Get(p.sink, query[r]) * kLog2e : -CUDART_INF_F;
    if (!pair) denom[8 * r] = sink ? 1.f : 0.f;
  }
  __syncwarp();
  constexpr int tile_keys = 64;
  B* bias_tile = nullptr;
  if constexpr (Project) bias_tile = WarpBias<tile_keys>();
  FragA rq{};
  if constexpr (Project) rq = RelativeQuery<true>(p.rel, rel_scale, row, p.tokens, base);
  const int last_pos = base + (first + threadIdx.x / 32 * 16 + 15) / 3;
  FragC acc[16]{};
  int start = 64 * split, stride = 64 * splits, stage = 0;
  if (start < end) StageTile<128>(tiles[0], p, start, end);
  enum class Bias { None, Interior, Boundary };
  auto attend = [&]<Bias bias>(int stop) {
    for (; start < stop; start += stride, stage ^= 1) {
      asm volatile("cp.async.wait_group 0;" ::: "memory");
      __syncthreads();
      if (start + stride < end) StageTile<128>(tiles[stage ^ 1], p, start + stride, end);
      const auto& t = tiles[stage];
      unsigned dots[8][2]{};
      FragC scores[8];
      if constexpr (!HalfAccum) {
#pragma unroll
        for (auto& score : scores) score = {};
      }
#pragma unroll 1
      for (int k = 0; k < 8; ++k) {
        FragA q = QueryFragment(queries[k][threadIdx.x]);
#pragma unroll
        for (int n = 0; n < 8; ++n) {
          int key = n * 8 + group;
          FragB b = KeyFragment(t, key, k, pair);
          if constexpr (HalfAccum)
            MmaHalf(dots[n], q, b);
          else
            Mma(scores[n], q, b);
        }
      }
      if constexpr (HalfAccum) {
#pragma unroll
        for (int n = 0; n < 8; ++n)
#pragma unroll
          for (int r = 0; r < 2; ++r) {
            auto v = UnpackHalf(dots[n][r]);
            scores[n].x[2 * r] = v.x;
            scores[n].x[2 * r + 1] = v.y;
          }
      }
      if constexpr (Project && bias != Bias::None)
        RelativeTile<tile_keys>(rq, table, last_pos - start, bias_tile);
      FragA prob[4];
      float old[2];
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        float next = peak[8 * r];
#pragma unroll
        for (int n = 0; n < 8; ++n) {
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            float& s = scores[n].x[2 * r + j];
            s *= HalfAccum ? 8.f * kDotScale : kDotScale;
            if constexpr (bias == Bias::Interior) {
              int dist = base + (row + 8 * r) / 3 - (start + n * 8 + pair * 2 + j);
              s += (Project ? float(bias_tile[(lane / 4 + 8 * r) * (tile_keys + 8) + last_pos -
                                              start - dist])
                            : Get(p.rel, query[r] * 1024 + dist)) *
                   kLog2e;
            } else if constexpr (bias == Bias::Boundary) {
              int dist = base + (row + 8 * r) / 3 - (start + n * 8 + pair * 2 + j);
              if (dist < 0 || query[r] < 0)
                s = -CUDART_INF_F;
              else if (dist < 1024)
                s += (Project ? float(bias_tile[(lane / 4 + 8 * r) * (tile_keys + 8) + last_pos -
                                                start - dist])
                              : Get(p.rel, query[r] * 1024 + dist)) *
                     kLog2e;
            }
            next = fmaxf(next, s);
          }
        }
        next = fmaxf(next, __shfl_xor_sync(~0u, next, 1));
        next = fmaxf(next, __shfl_xor_sync(~0u, next, 2));
        float safe = next == -CUDART_INF_F ? 0.f : next;
        old[r] = exp2f(peak[8 * r] - safe);
        __syncwarp();
        if (!pair) peak[8 * r] = next;
        float sum = 0.f;
#pragma unroll
        for (int n = 0; n < 8; ++n) {
          float a = exp2f(scores[n].x[2 * r] - safe), b = exp2f(scores[n].x[2 * r + 1] - safe);
          sum += a + b;
          // 64 * max(E2M1) * max(E4M3) exceeds FP16. A power-of-two
          // factor keeps even the worst-case inner-tile PV sum finite.
          prob[n / 2].x[2 * (n % 2) + r] = HalfPair(0.25f * a, 0.25f * b);
        }
        sum += __shfl_xor_sync(~0u, sum, 1);
        sum += __shfl_xor_sync(~0u, sum, 2);
        if (!pair) denom[8 * r] = fmaf(denom[8 * r], old[r], sum);
      }
      AccumulatePV(acc, prob, t, 0, pair, group, old);
    }
  };
  // Distant keys have no relative bias. Only edge tiles need per-score bounds checks.
  attend.template operator()<Bias::None>(base + first / 3 - 1023 - 63);
  attend.template operator()<Bias::Boundary>(
      min(end, base + min(p.tokens - 1, (first + 63) / 3) - 1023));
  if (first + 63 < p.tokens * 3)
    attend.template operator()<Bias::Interior>(base + first / 3 - 63 + 1);
  attend.template operator()<Bias::Boundary>(end);
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    if (query[r] < 0) continue;
#pragma unroll
    for (int n = 0; n < 16; ++n)
      StorePair(p, splits, query[r], n * 8 + pair * 2, peak[8 * r], denom[8 * r],
                make_float2(acc[n].x[2 * r], acc[n].x[2 * r + 1]));
  }
}

// One half of a physical 64-token KV block. A 32-aligned start never crosses heads.
struct alignas(16) RawPrefillTile {
  unsigned k[32][16], v[32][16];
  uint8_t sk[32][8], sv[32][8];
};
__device__ void StageWide(RawPrefillTile& tile, Nvfp4AttentionParams p, int start, int end) {
  int tid = threadIdx.x;
  size_t base = PackedHead(start, blockIdx.x);
  if (tid < 128) {
    int row = tid / 4, col = tid % 4 * 4;
    auto offset = (base + row) * 16 + col;
    int bytes = start + row < end ? 16 : 0;
    CopyAsync(&tile.k[row][col], static_cast<const unsigned*>(p.cache_k) + offset, bytes);
    CopyAsync(&tile.v[row][col], static_cast<const unsigned*>(p.cache_v) + offset, bytes);
  }
  if (tid < 32) {
    int row = (tid % 16) * 2;
    auto src = static_cast<const uint8_t*>(tid < 16 ? p.scale_k : p.scale_v);
    CopyAsync(tid < 16 ? tile.sk[row] : tile.sv[row], src + (base + row) * 8,
              min(2, max(0, end - start - row)) * 8);
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
}
__device__ uint4 ExpandVector(unsigned packed, uint8_t scale) {
  unsigned h = ScalePair(scale);
  return make_uint4(HalfDequant(packed, h), HalfDequant(packed >> 8, h),
                    HalfDequant(packed >> 16, h), HalfDequant(packed >> 24, h));
}
template <bool Project>
__global__ void Nvfp4PrefillMmaWide(Nvfp4AttentionParams p, const void* table = nullptr,
                                    const void* rel_scale = nullptr) {
  constexpr int Rows = 64;
  __shared__ RawPrefillTile tiles[2];
  __shared__ PrefillKvTile<32> expanded;
  int base = Position(p.position, p.d_pos, p.pos_offset);
  int splits = LiveSplits(p, base, gridDim.z), split = blockIdx.z;
  if (split >= splits) return;
  int first = (gridDim.y - 1 - blockIdx.y) * Rows, lane = threadIdx.x % 32, group = lane / 4,
      pair = lane % 4;
  int row = first + (threadIdx.x / 32) * 16 + group;
  int end = base + min(p.tokens, (first + Rows - 1) / 3 + 1);
  FragA queries[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    FragA q = MakeQueryFragment(p, row, pair, k);
    // Scale Q by 1/8 before half accumulation. K retains its dequantized FP16 value.
#pragma unroll
    for (auto& x : q.x) asm("mul.rn.f16x2 %0,%0,%1;" : "+r"(x) : "r"(0x30003000u));
    queries[k] = q;
  }
  int query[2];
  float peak[2], denom[2];
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    int qr = row + 8 * r;
    query[r] = qr < p.tokens * 3 ? QueryIndex(qr) : -1;
    bool sink = !split && query[r] >= 0;
    peak[r] = sink ? Get(p.sink, query[r]) * kLog2e : -CUDART_INF_F;
    denom[r] = sink ? 1.f : 0.f;
  }
  constexpr int tile_keys = 32;
  B* bias_tile = nullptr;
  if constexpr (Project) bias_tile = WarpBias<tile_keys>();
  FragA rq{};
  if constexpr (Project) rq = RelativeQuery<true>(p.rel, rel_scale, row, p.tokens, base);
  const int last_pos = base + (first + threadIdx.x / 32 * 16 + 15) / 3;
  FragC acc[16]{};
  int start = 32 * split, stride = 32 * splits, stage = 0;
  if (start < end) StageWide(tiles[0], p, start, end);
  for (; start < end; start += stride, stage ^= 1) {
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    if (start + stride < end) StageWide(tiles[stage ^ 1], p, start + stride, end);
    const auto& t = tiles[stage];
#pragma unroll
    for (int i = threadIdx.x; i < 32 * 16; i += 128) {
      int row = i / 16, col = i % 16, dst = expanded.Column(row, col);
      expanded.keys[row][dst] = ExpandVector(t.k[row][col], t.sk[row][col / 2]);
      expanded.values[row][dst] = ExpandVector(t.v[row][col], t.sv[row][col / 2]);
    }
    __syncthreads();
    FragC scores[4]{};
    WideQK<true>(scores, queries, expanded);
    // The oldest query and newest key give the smallest distance in this CTA.
    bool near = start + tile_keys - 1 >= base + first / 3 - 1023;
    if constexpr (Project) {
      if (near) RelativeTile<tile_keys>(rq, table, last_pos - start, bias_tile);
    }
    bool interior = first + Rows <= p.tokens * 3 && start >= base + (first + Rows - 1) / 3 - 1023 &&
                    start + tile_keys - 1 <= base + first / 3;
    if (near) {
#pragma unroll
      for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int n = 0; n < 4; ++n)
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            auto& s = scores[n].x[2 * r + j];
            s *= 8.f * kDotScale;
            int dist = base + (row + 8 * r) / 3 - (start + n * 8 + pair * 2 + j);
            if (!interior && (dist < 0 || query[r] < 0))
              s = -CUDART_INF_F;
            else if (interior || dist < 1024)
              s +=
                  (Project
                       ? float(
                             bias_tile[(group + 8 * r) * (tile_keys + 8) + last_pos - start - dist])
                       : Get(p.rel, query[r] * 1024 + dist)) *
                  kLog2e;
          }
    } else {
#pragma unroll
      for (auto& score : scores)
#pragma unroll
        for (auto& x : score.x) x *= 8.f * kDotScale;
    }
    FragA prob[2];
    float old[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      float next = peak[r];
#pragma unroll
      for (int n = 0; n < 4; ++n) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          float& s = scores[n].x[2 * r + j];
          next = fmaxf(next, s);
        }
      }
      next = fmaxf(next, __shfl_xor_sync(~0u, next, 1));
      next = fmaxf(next, __shfl_xor_sync(~0u, next, 2));
      float safe = next == -CUDART_INF_F ? 0.f : next;
      old[r] = PrefillExp2(peak[r] - safe);
      peak[r] = next;
      float sum = 0.f;
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        float a = PrefillExp2(scores[n].x[2 * r] - safe),
              b = PrefillExp2(scores[n].x[2 * r + 1] - safe);
        sum += a + b;
        // Keep the FP16 PV sum finite and undo the scale once at the output.
        prob[n / 2].x[2 * (n % 2) + r] = HalfPair(0.25f * a, 0.25f * b);
      }
      sum += __shfl_xor_sync(~0u, sum, 1);
      sum += __shfl_xor_sync(~0u, sum, 2);
      denom[r] = fmaf(denom[r], old[r], sum);
    }
    WidePV(acc, prob, expanded, old);
  }
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    if (query[r] < 0) continue;
#pragma unroll
    for (int n = 0; n < 16; ++n)
      StorePair(p, splits, query[r], n * 8 + pair * 2, peak[r], denom[r],
                make_float2(4.f * acc[n].x[2 * r], 4.f * acc[n].x[2 * r + 1]));
  }
}
}  // namespace

namespace flint::attn_detail {
void LaunchNvfp4Prefill(Nvfp4AttentionParams p, int splits, cudaStream_t stream, const void* table,
                        const void* rel_scale) {
  if (table)
    Nvfp4PrefillMmaWide<true>
        <<<dim3(8, (3 * p.tokens + 63) / 64, splits), 128, 0, stream>>>(p, table, rel_scale);
  else if (p.tokens > kMaxExactPrefillTokens)
    Nvfp4PrefillMmaWide<false><<<dim3(8, (3 * p.tokens + 63) / 64, splits), 128, 0, stream>>>(p);
  else
    Nvfp4PrefillMma<false, false><<<dim3(8, (3 * p.tokens + 63) / 64, splits), 128, 0, stream>>>(p);
}
}  // namespace flint::attn_detail

int flint_nvfp4_prefill_relative(Nvfp4AttentionParams p, const void* table, const void* rel_scale,
                                 void* stream) {
  if (p.tokens <= kMaxExactPrefillTokens || !table || !rel_scale) return cudaErrorInvalidValue;
  return flint::attn_detail::ForwardNvfp4(p, {}, stream, table, rel_scale);
}
