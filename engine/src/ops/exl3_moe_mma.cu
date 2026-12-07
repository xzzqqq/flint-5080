#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <type_traits>

#include "exl3_fragment.cuh"
#include "exl3_moe_ops.h"
#include "moe_group.cuh"
#include "sconv_math.cuh"

namespace {
using B = __nv_bfloat16;
using flint::exl3::kMoeGroupsPerSegment;
using flint::exl3::kMoeSegments;

constexpr int kHiddenWidth = 2304;
constexpr int kIntermediateWidth = kHiddenWidth / 2;
constexpr int kHadamardWidth = 128;
constexpr float kHadamardNorm = 0.0883883461356163f;  // 1/sqrt(128)
constexpr float kResidualScale = 4096.f;
constexpr int kHiddenPanels = kHiddenWidth / kHadamardWidth;
constexpr int kIntermediatePanels = kIntermediateWidth / kHadamardWidth;
constexpr int kBlockThreads = 128;
constexpr int kWarpsPerBlock = kBlockThreads / 32;
constexpr int kMmaTile = 16;
constexpr int kPanelColumns = kWarpsPerBlock * kMmaTile;
constexpr int kPersistentBlocks = 84 * 8;  // Eight blocks per RTX 5080 SM.
static_assert(kHiddenWidth % kPanelColumns == 0 && kIntermediateWidth % kHadamardWidth == 0);
static_assert(kHadamardWidth == 4 * 32);

using flint::exl3::ApplyMma;
using flint::exl3::FragmentOffset;

// One warp owns a full 128-element Hadamard vector (four floats per lane).
__device__ void Hadamard(float (&v)[4]) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    v[i] *= kHadamardNorm;
#pragma unroll
    for (int d = 1; d < 32; d *= 2) {
      float other = __shfl_xor_sync(0xffffffff, v[i], d);
      v[i] = threadIdx.x & d ? other - v[i] : v[i] + other;
    }
  }
#pragma unroll
  for (int d = 1; d <= 2; d *= 2) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      if (i & d) continue;
      float lo = v[i], hi = v[i + d];
      v[i] = lo + hi;
      v[i + d] = lo - hi;
    }
  }
}

__device__ void StoreCompensated(__half* dst, int row, int k, int col, float x) {
  __half hi = __float2half_rn(x);
  dst[FragmentOffset(row, k, col, 0)] = hi;
  dst[FragmentOffset(row, k, col, 1)] = __float2half_rn((x - __half2float(hi)) * kResidualScale);
}

__global__ void PrepareMoeInput(MoeMmaParams p, __half* dst, int rows, MoeGroupParams g) {
  if (blockIdx.x == 0) {
    flint::BuildMoeGroups<true>(g);
    return;
  }
  const size_t task = (size_t(blockIdx.x - 1) * blockDim.x + threadIdx.x) / 32;
  const int row = task / kHiddenPanels, panel = task % kHiddenPanels, lane = threadIdx.x % 32;
  if (row >= rows) return;
  const int src = row / 8, e = g.ids[row];
  auto scale = static_cast<const __half*>(p.table[e].suh);
  float x[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    int c = panel * kHadamardWidth + j * 32 + lane;
    x[j] = __bfloat162float(static_cast<const B*>(p.input)[size_t(src) * p.k + c]) *
           __half2float(scale[c]);
  }
  Hadamard(x);
#pragma unroll
  for (int j = 0; j < 4; ++j)
    StoreCompensated(dst, row, p.k, panel * kHadamardWidth + j * 32 + lane, x[j]);
}
template <int K2, int K, int RowGroups>
__device__ void Project(MoeMmaParams p, ExpertProjection expert, unsigned begin, int rows,
                        int panel) {
  constexpr int pack = K / flint::exl3::kMoePackChannels;
  constexpr int tiles = kMoeGroupsPerSegment * pack;
  static_assert(K == kHiddenWidth || K == kIntermediateWidth);
  static_assert(kMoeSegments * tiles * kMmaTile == K && tiles % 2 == 0);
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int tile = panel * kWarpsPerBlock + warp;
  const uint4* fragments[RowGroups];
  auto* output = p.projected + size_t(begin) * kHiddenWidth;
#pragma unroll
  for (int g = 0; g < RowGroups; ++g) {
    unsigned row = begin + min(4 * g + lane / 4 % 4, rows - 1);
    if constexpr (K == kHiddenWidth) row = p.source_rows[row];
    // Each lane loads eight adjacent FP16 values from its high or residual plane.
    fragments[g] = static_cast<const uint4*>(p.input) + size_t(row) * (2 * K / 8) +
                   ((lane / 16) * (K / 8) + lane % 4);
  }
  auto load = [&](int segment, int group, unsigned (&words)[pack]) {
    flint::exl3::LoadSegmentedTrellis<K2, pack>(expert.trellis, segment, tile,
                                                kHiddenWidth / kMmaTile, group, words);
  };
  // Keep the next segment in registers while the MMA instructions consume the current one.
  unsigned next[kMoeGroupsPerSegment][pack] = {};
#pragma unroll
  for (int group = 0; group < kMoeGroupsPerSegment; ++group) load(0, group, next[group]);
  float sum[RowGroups][4] = {};
#pragma unroll 1
  for (int seg = 0; seg < kMoeSegments; ++seg) {
    int begin_tile = seg * tiles;
    uint4 input[RowGroups][tiles / 2];
#pragma unroll
    for (int g = 0; g < RowGroups; ++g) {
#pragma unroll
      for (int j = 0; j < tiles / 2; ++j) {
        const auto* x = fragments[g] + (begin_tile * kMmaTile + j * 32) / 8;
        auto& v = input[g][j];
        asm volatile("ld.global.ca.v4.u32 {%0,%1,%2,%3},[%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "l"(x));
      }
    }
    unsigned current[kMoeGroupsPerSegment][pack];
#pragma unroll
    for (int group = 0; group < kMoeGroupsPerSegment; ++group) {
#pragma unroll
      for (int i = 0; i < pack; ++i) current[group][i] = next[group][i];
      load(seg + 1, group, next[group]);
    }
    float chunk[RowGroups][4] = {}, acc[RowGroups][4] = {};
#pragma unroll
    for (int t = 0; t < tiles; ++t) {
      unsigned word = current[t / pack][t % pack];
      unsigned a[4];
      flint::exl3::DecodeFragment<K2>(word, a);
#pragma unroll
      for (int g = 0; g < RowGroups; ++g) {
        auto v = input[g][t / 2];
        unsigned b[2] = {t % 2 ? v.z : v.x, t % 2 ? v.w : v.y};
        ApplyMma(a, b, chunk[g]);
        if (t % 8 == 7 || t == tiles - 1) {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            acc[g][j] += chunk[g][j];
            chunk[g][j] = 0;
          }
        }
      }
    }
#pragma unroll
    for (int g = 0; g < RowGroups; ++g) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float lo = __shfl_xor_sync(0xffffffff, acc[g][j], 2);
        sum[g][j] += fmaf(lo, 1.f / kResidualScale, acc[g][j]);
      }
    }
  }
#pragma unroll
  for (int g = 0; g < RowGroups; ++g) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int r = lane % 4 * 2 + j % 2, col = tile * kMmaTile + lane / 4 + j / 2 * 8;
      if ((RowGroups == 1 || r < 4) && 4 * g + r < rows)
        output[(4 * g + r) * kHiddenWidth + col] = sum[g][j];
    }
  }
}

template <int K, int RowGroups>
__global__ void __launch_bounds__(kBlockThreads, RowGroups == 1 ? 8 : 3)
    GroupedMoeMma(MoeMmaParams p) {
  const int panels = kHiddenWidth / kPanelColumns, jobs = *p.num_tiles * panels;
  for (int job = blockIdx.x; job < jobs; job += kPersistentBlocks) {
    const int tile = job / panels, begin = p.tile_begin[tile], rows = p.tile_end[tile] - begin;
    ExpertProjection expert = p.table[p.tile_expert[tile]];
    if (expert.k2 == 6)
      Project<6, K, RowGroups>(p, expert, begin, rows, job % panels);
    else
      Project<7, K, RowGroups>(p, expert, begin, rows, job % panels);
  }
}

// Each lane needs the preceding 16 trellis bits and up to 4*K2 more.
// Three-bit weights fit in two words at every lane offset. At 3.5 bits a
// window can reach a third word, already loaded by another lane.
template <int K2>
__device__ void DecodePrefill(unsigned prev, unsigned cur, int next_lane, unsigned (&a)[4]) {
  int shift = (threadIdx.x % 32 * (4 * K2) + 16) % 32;
  unsigned first = __funnelshift_l(cur, prev, shift);
  unsigned last;
  if constexpr (K2 == 6) {
    last = cur << shift;
  } else {
    unsigned next = __shfl_sync(0xffffffff, cur, next_lane);
    last = __funnelshift_l(next, cur, shift);
  }
#pragma unroll
  for (int pair = 0; pair < 4; ++pair) {
    unsigned bits[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      int advance = (2 * pair + i + 1) * K2 / 2;
      unsigned code =
          advance <= 16 ? first >> (16 - advance) : __funnelshift_l(last, first, advance - 16);
      bits[i] = __dp4a((code & 0xffff) * 0x83DCD12Du, 0x01010101u, 0x6400u);
    }
    unsigned sums = __byte_perm(bits[0], bits[1], 0x5410);
    asm("fma.rn.f16x2 %0,%1,%2,%3;"
        : "=r"(a[pair])
        : "r"(sums), "r"(0x1eee1eeeu), "r"(0xc931c931u));
  }
}

// Dynamic-scaled FP8 (E4M3, f16acc) prefill for sm_120a.
// EXL3 weights are scaled 2x during FP16 decode (0x22ee, 0xcd31 -> [-6.91, +6.90],
// max quantized |E4M3| = 7.0):
//   Gate/Up (192 products): 192 * 7.0 * 48.0 = 64,512 < 65,504 (zero FP16 overflow)
//   Down    (128 products): 128 * 7.0 * 64.0 = 57,344 < 65,504 (zero FP16 overflow)
constexpr float kGateUpFp8Peak = 48.f;
constexpr float kDownFp8Peak = 64.f;
constexpr float kFp8MinSafeAmax = 1e-30f;

__device__ __forceinline__ uint32_t PackFp16x2PairToE4m3x4(unsigned h0, unsigned h1) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(lo) : "r"(h0));
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(hi) : "r"(h1));
  return uint32_t(lo) | (uint32_t(hi) << 16);
}

template <int K2>
__device__ __forceinline__ void DecodePrefillScaled2(unsigned prev, unsigned cur, int next_lane,
                                                     unsigned (&a)[4]) {
  int shift = (threadIdx.x % 32 * (4 * K2) + 16) % 32;
  unsigned first = __funnelshift_l(cur, prev, shift);
  unsigned last;
  if constexpr (K2 == 6) {
    last = cur << shift;
  } else {
    unsigned next = __shfl_sync(0xffffffff, cur, next_lane);
    last = __funnelshift_l(next, cur, shift);
  }
#pragma unroll
  for (int pair = 0; pair < 4; ++pair) {
    unsigned bits[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      int advance = (2 * pair + i + 1) * K2 / 2;
      unsigned code =
          advance <= 16 ? first >> (16 - advance) : __funnelshift_l(last, first, advance - 16);
      bits[i] = __dp4a((code & 0xffff) * 0x83DCD12Du, 0x01010101u, 0x6400u);
    }
    unsigned sums = __byte_perm(bits[0], bits[1], 0x5410);
    asm("fma.rn.f16x2 %0,%1,%2,%3;"
        : "=r"(a[pair])
        : "r"(sums), "r"(0x22ee22eeu), "r"(0xcd31cd31u));
  }
}

__device__ __forceinline__ void ApplyMmaFp8Half(const unsigned (&a)[4], const unsigned (&b)[2],
                                                unsigned (&acc)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
      "{%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};"
      : "+r"(acc[0]), "+r"(acc[1])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void DrainMmaHalfScaled(unsigned (&chunk)[2], float2 scale,
                                                   float (&acc)[4]) {
  __half2_raw p0{static_cast<unsigned short>(chunk[0]),
                 static_cast<unsigned short>(chunk[0] >> 16)};
  __half2_raw p1{static_cast<unsigned short>(chunk[1]),
                 static_cast<unsigned short>(chunk[1] >> 16)};
  float2 v0 = __half22float2(p0), v1 = __half22float2(p1);
  acc[0] = fmaf(v0.x, scale.x, acc[0]);
  acc[1] = fmaf(v0.y, scale.y, acc[1]);
  acc[2] = fmaf(v1.x, scale.x, acc[2]);
  acc[3] = fmaf(v1.y, scale.y, acc[3]);
  chunk[0] = 0;
  chunk[1] = 0;
}

template <int Pack>
struct alignas(Pack * sizeof(unsigned)) TrellisWords {
  unsigned v[Pack];
};

// Within each block of eight routed rows, pack B as [K tile][row][four uint2 lanes].
// A warp reads eight neighboring expert rows for each B operand.
constexpr int kFragmentRows = kMoePrefillFragmentRows;
constexpr int kFragmentStride = kFragmentRows * 4;

template <int K>
__device__ int PrefillInputOffset(int row, int k_tile, int lane) {
  return (row / kFragmentRows * (K / 16) + k_tile) * kFragmentStride + row % kFragmentRows * 4 +
         lane;
}

__device__ __forceinline__ float FastTanh(float x) {
  float y;
  asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float FastSigmoid(float x) {
  float e;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(-x * 1.4426950408889634f));
  return __frcp_rn(1.f + e);
}

// The two halves of each MMA B operand come from columns eight apart.
template <int K>
__device__ __forceinline__ void StorePanelFp8(void* dst, int row, int col, const float (&v)[4],
                                              float inv_scale) {
  int lane = threadIdx.x % 32;
  float s0 = inv_scale != 0.f ? v[0] * inv_scale : 0.f;
  float s1 = inv_scale != 0.f ? v[1] * inv_scale : 0.f;
  float s2 = inv_scale != 0.f ? v[2] * inv_scale : 0.f;
  float s3 = inv_scale != 0.f ? v[3] * inv_scale : 0.f;
  uint16_t e0, e1;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e0) : "f"(s1), "f"(s0));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e1) : "f"(s3), "f"(s2));
  uint32_t w0 = e0, w1 = e1;
  uint32_t lo = __shfl_xor_sync(0xffffffffu, w0, 2);
  uint32_t hi = __shfl_xor_sync(0xffffffffu, w1, 2);
  uint32_t word16 = (lane & 2) ? (hi | (w1 << 16)) : (w0 | (lo << 16));
  uint32_t peer = __shfl_xor_sync(0xffffffffu, word16, 4);
  if ((lane & 4) == 0) {
    int k32_tile = col / 32;
    int pair_id = 2 * (lane & 1) + ((lane >> 1) & 1);
    int offset = (row / kFragmentRows * (K / 32) + k32_tile) * kFragmentStride +
                 (row % kFragmentRows) * 4 + pair_id;
    uint2 pair = make_uint2(word16, peer);
    if constexpr (K == kHiddenWidth)
      __stcs(static_cast<uint2*>(dst) + offset, pair);
    else
      static_cast<uint2*>(dst)[offset] = pair;
  }
}

template <int K, bool Fp8 = false>
__device__ void StorePrefillFragments(void* dst, float* scales, int row, int col, float (&v)[4]) {
  int lane = threadIdx.x % 32;
  if constexpr (Fp8) {
    constexpr int kPanels = K / kHadamardWidth;
    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
    for (int d = 16; d; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, d));
    const bool valid_scale = (amax > kFp8MinSafeAmax) && isfinite(amax);
    float inv_scale = valid_scale ? (kDownFp8Peak / amax) : 0.f;
    if (lane == 0) {
      int frag_blk = row / kFragmentRows;
      int r_in_blk = row % kFragmentRows;
      scales[(frag_blk * kPanels + col / kHadamardWidth) * kFragmentRows + r_in_blk] =
          valid_scale ? amax * (0.5f / kDownFp8Peak) : 0.f;
    }
    StorePanelFp8<K>(dst, row, col, v, inv_scale);
  } else {
    (void)scales;
    unsigned words[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      auto h =
          __hmul2(flint::exl3::PackPrefillHalf(v[2 * i], v[2 * i + 1]), __float2half2_rn(0.5f));
      words[i] = __float_as_uint(reinterpret_cast<const float&>(h));
    }
    unsigned lo = __shfl_xor_sync(0xffffffff, words[0], 2);
    unsigned hi = __shfl_xor_sync(0xffffffff, words[1], 2);
    uint2 pair = lane & 2 ? make_uint2(hi, words[1]) : make_uint2(words[0], lo);
    int offset = PrefillInputOffset<K>(row, col / 16, 2 * (lane & 1) + ((lane >> 1) & 1));
    if constexpr (K == kHiddenWidth)
      __stcs(static_cast<uint2*>(dst) + offset, pair);
    else
      static_cast<uint2*>(dst)[offset] = pair;
  }
}

template <int Pack>
__device__ TrellisWords<Pack> LoadPrefillWords(const TrellisWords<Pack>* ptr) {
  // Use streaming loads for trellis words; activation fragments are reused across panels.
  if constexpr (Pack == 4) {
    uint4 v = __ldcs(reinterpret_cast<const uint4*>(ptr));
    return {{v.x, v.y, v.z, v.w}};
  } else {
    static_assert(Pack == 2);
    uint2 v = __ldcs(reinterpret_cast<const uint2*>(ptr));
    return {{v.x, v.y}};
  }
}

// Four adjacent elements per lane keep WHT input, scale and output vectorized.
__device__ void PanelWht(float (&v)[4]) {
  // Round normalization before the first butterfly, as in canonical WHT.
#pragma unroll
  for (float& x : v) x = __fmul_rn(x, kHadamardNorm);
#pragma unroll
  for (int stride = 1; stride <= 2; stride *= 2) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (j & stride) continue;
      float a = v[j], b = v[j + stride];
      v[j] = a + b;
      v[j + stride] = a - b;
    }
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
#pragma unroll
    for (int d = 1; d < 32; d *= 2) {
      float peer = __shfl_xor_sync(0xffffffff, v[j], d);
      v[j] = threadIdx.x & d ? peer - v[j] : v[j] + peer;
    }
  }
}

template <class T>
struct alignas(8) Quad {
  T v[4];
};

struct PrefillOutputTile {
  int begin, rows;
  Quad<__half> scales[32];
};
struct GateUpTile : PrefillOutputTile {
  volatile int fragment, panel;
  const short* volatile trellis;
  Quad<__half> up_scale[32], down_scale[32];
};
constexpr int kEpilogueRows = 8;

template <int K2, int K, int TileRows, bool Up = false, bool Fp8 = false, class Tile>
__device__ void ProjectPrefill(MoeMmaParams p, const float* input_scales, ExpertProjection expert,
                               int begin, int tile, float (*panel)[kHadamardWidth],
                               const Tile& output_tile, Quad<B>* gate) {
  constexpr int row_groups = TileRows / 8;
  constexpr int pack = K / flint::exl3::kMoePackChannels;
  constexpr int words = 4 * K2;
  const int lane = threadIdx.x % 32, word = (lane * words + 16) / 32;
  const int next_lane = (((word + 1) * 32 - 16 + words - 1) / words) % 32;
  if constexpr (K == kHiddenWidth) {
    tile = (output_tile.panel + (Up ? kIntermediatePanels : 0)) * 8 + threadIdx.x / 32;
    expert.trellis = output_tile.trellis;
  }
  int fragment;
  if constexpr (K == kHiddenWidth)
    fragment = output_tile.fragment;
  else
    fragment = p.source_rows[begin];
  float sum[row_groups][4] = {};
  if constexpr (Fp8 && K == kHiddenWidth) {
    // Per-192-segment dynamic scale: zero inner-loop branches, 12 clean segment drains.
    constexpr int pack32 = pack / 2;
    const int first = fragment * (K / 8) + lane;
    const int frag_blk0 = fragment / kFragmentRows;
    const int pair_idx = lane % 4;
#pragma unroll 1
    for (int seg = 0; seg < kMoeSegments; ++seg) {
      unsigned chunk[row_groups][2] = {};
#pragma unroll
      for (int k = 0; k < kMoeGroupsPerSegment; ++k) {
        const auto* weights =
            reinterpret_cast<const TrellisWords<pack>*>(expert.trellis) +
            ((seg * (kHiddenWidth / 16) + tile) * kMoeGroupsPerSegment + k) * words;
        auto cur = LoadPrefillWords(weights + word);
        auto prev = LoadPrefillWords(weights + (word ? word - 1 : words - 1));
#pragma unroll
        for (int t = 0; t < pack32; ++t) {
          unsigned a[4], a8[4];
          DecodePrefillScaled2<K2>(prev.v[2 * t], cur.v[2 * t], next_lane, a);
          a8[0] = PackFp16x2PairToE4m3x4(a[0], a[1]);
          a8[1] = PackFp16x2PairToE4m3x4(a[2], a[3]);
          DecodePrefillScaled2<K2>(prev.v[2 * t + 1], cur.v[2 * t + 1], next_lane, a);
          a8[2] = PackFp16x2PairToE4m3x4(a[0], a[1]);
          a8[3] = PackFp16x2PairToE4m3x4(a[2], a[3]);
          const int kt32 = (seg * kMoeGroupsPerSegment + k) * pack32 + t;
#pragma unroll
          for (int g = 0; g < row_groups; ++g) {
            uint2 v = __ldca(static_cast<const uint2*>(p.input) + first +
                             g * (kFragmentRows * K / 8) + kt32 * kFragmentStride);
            unsigned b[2] = {v.x, v.y};
            ApplyMmaFp8Half(a8, b, chunk[g]);
          }
        }
      }
#pragma unroll
      for (int g = 0; g < row_groups; ++g) {
        float2 sc =
            __ldca(reinterpret_cast<const float2*>(
                       input_scales + ((frag_blk0 + g) * kMoeSegments + seg) * kFragmentRows) +
                   pair_idx);
        DrainMmaHalfScaled(chunk[g], sc, sum[g]);
      }
    }
  } else if constexpr (Fp8) {
    // Down (K=1152): per-128-panel dynamic scale (9 panels, 0 B spills via __noinline__ DownPass).
    constexpr int kPanels = K / kHadamardWidth;
    const int first = fragment * (K / 8) + lane;
    const int frag_blk0 = fragment / kFragmentRows;
    const int pair_idx = lane % 4;
    unsigned chunk[row_groups][2] = {};
#pragma unroll 1
    for (int seg = 0; seg < kMoeSegments; ++seg) {
#pragma unroll
      for (int k = 0; k < kMoeGroupsPerSegment; ++k) {
        const auto* weights =
            reinterpret_cast<const TrellisWords<pack>*>(expert.trellis) +
            ((seg * (kHiddenWidth / 16) + tile) * kMoeGroupsPerSegment + k) * words;
        auto cur = LoadPrefillWords(weights + word);
        auto prev = LoadPrefillWords(weights + (word ? word - 1 : words - 1));
        unsigned a[4], a8[4];
        DecodePrefillScaled2<K2>(prev.v[0], cur.v[0], next_lane, a);
        a8[0] = PackFp16x2PairToE4m3x4(a[0], a[1]);
        a8[1] = PackFp16x2PairToE4m3x4(a[2], a[3]);
        DecodePrefillScaled2<K2>(prev.v[1], cur.v[1], next_lane, a);
        a8[2] = PackFp16x2PairToE4m3x4(a[0], a[1]);
        a8[3] = PackFp16x2PairToE4m3x4(a[2], a[3]);
        const int kt32 = seg * kMoeGroupsPerSegment + k;
#pragma unroll
        for (int g = 0; g < row_groups; ++g) {
          uint2 v = __ldca(static_cast<const uint2*>(p.input) + first +
                           g * (kFragmentRows * K / 8) + kt32 * kFragmentStride);
          unsigned b[2] = {v.x, v.y};
          ApplyMmaFp8Half(a8, b, chunk[g]);
        }
        if ((kt32 & 3) == 3) {
          const int p_idx = kt32 >> 2;
#pragma unroll
          for (int g = 0; g < row_groups; ++g) {
            float2 sc =
                __ldca(reinterpret_cast<const float2*>(
                           input_scales + ((frag_blk0 + g) * kPanels + p_idx) * kFragmentRows) +
                       pair_idx);
            DrainMmaHalfScaled(chunk[g], sc, sum[g]);
          }
        }
      }
    }
  } else {
    (void)input_scales;
    const int first = fragment * (K / 4) + lane;
#pragma unroll 1
    for (int seg = 0; seg < kMoeSegments; ++seg) {
      unsigned chunk[row_groups][2] = {};
#pragma unroll
      for (int k = 0; k < kMoeGroupsPerSegment; ++k) {
        const auto* weights =
            reinterpret_cast<const TrellisWords<pack>*>(expert.trellis) +
            ((seg * (kHiddenWidth / 16) + tile) * kMoeGroupsPerSegment + k) * words;
        auto cur = LoadPrefillWords(weights + word);
        auto prev = LoadPrefillWords(weights + (word ? word - 1 : words - 1));
#pragma unroll
        for (int t = 0; t < pack; ++t) {
          unsigned a[4];
          DecodePrefill<K2>(prev.v[t], cur.v[t], next_lane, a);
#pragma unroll
          for (int g = 0; g < row_groups; ++g) {
            int kt = (seg * kMoeGroupsPerSegment + k) * pack + t;
            uint2 v = __ldca(static_cast<const uint2*>(p.input) + first +
                             g * (kFragmentRows * K / 4) + kt * kFragmentStride);
            unsigned b[2] = {v.x, v.y};
            flint::exl3::ApplyMmaHalf(a, b, chunk[g]);
          }
        }
      }
#pragma unroll
      for (int g = 0; g < row_groups; ++g) flint::exl3::DrainMmaHalf(chunk[g], sum[g]);
    }
  }
  constexpr int slab = kEpilogueRows;
  // Gather one 128-channel Hadamard panel across the eight projection warps.
  const int warp = threadIdx.x / 32, panel_col = (tile - warp) * 16;

#pragma unroll
  for (int start = 0; start < TileRows; start += slab) {
#pragma unroll
    for (int i = 0; i < slab / 8; ++i) {
      int g = start / 8 + i;
      if (g >= row_groups) break;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        int r = i * 8 + lane % 4 * 2 + j % 2, col = warp * 16 + lane / 4 + j / 2 * 8;
        panel[r][col ^ ((r % 8) * 4)] = Fp8 ? sum[g][j] : 2.f * sum[g][j];
      }
    }
    __syncthreads();
#pragma unroll
    for (int rr = 0; rr < slab / 8; ++rr) {
      int r = rr * 8 + warp;
      if (start + r >= output_tile.rows) continue;
      auto scales = output_tile.scales[lane];
      if constexpr (Up) scales = output_tile.up_scale[lane];
      int col = lane * 4;
      auto input = *reinterpret_cast<const float4*>(&panel[r][col ^ ((r % 8) * 4)]);
      float v[4] = {input.x, input.y, input.z, input.w};
      PanelWht(v);

      Quad<B> output;
#pragma unroll
      for (int j = 0; j < 4; ++j) output.v[j] = __float2bfloat16_rn(v[j] * float(scales.v[j]));
      if constexpr (K == kHiddenWidth) {
        int idx = (start + r) * 32 + lane;
        if constexpr (!Up) {
          gate[idx] = output;
        } else {
          auto gates = gate[idx];
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            float x = float(gates.v[j]), u = float(output.v[j]);
            float act =
                (4.f * FastTanh(x / 4.f)) * FastSigmoid(x) * (25.f * FastTanh(u * (1.f / 25.f)));
            output.v[j] = __float2bfloat16_rn(act);
          }
          gate[idx] = output;
        }
      } else {
        reinterpret_cast<Quad<B>*>(
            p.projected)[(size_t(output_tile.begin + start + r) * kHiddenWidth + panel_col + col) /
                         4] = output;
      }
    }
    if (start + slab < TileRows) __syncthreads();
  }
}

template <int K2, int TileRows, bool Up, bool Fp8>
__device__ __noinline__ void GateUpPass(const MoeMmaParams& p, const float* input_scales,
                                        float (*panel)[kHadamardWidth], const GateUpTile& tile,
                                        Quad<B>* gate) {
  ProjectPrefill<K2, kHiddenWidth, TileRows, Up, Fp8>(p, input_scales, {}, 0, 0, panel, tile, gate);
}

template <int K2, int TileRows, bool Fp8>
__device__ __noinline__ void DownPass(const MoeMmaParams& p, const float* input_scales,
                                      ExpertProjection expert, int begin, int tile,
                                      float (*panel)[kHadamardWidth],
                                      const PrefillOutputTile& output_tile) {
  ProjectPrefill<K2, kIntermediateWidth, TileRows, false, Fp8>(p, input_scales, expert, begin, tile,
                                                               panel, output_tile, nullptr);
}

constexpr int kPrefillWarps = 8;
constexpr int kPrefillThreads = kPrefillWarps * 32;
constexpr int kJobStripe = 32;
constexpr int kOutputPanels = kHiddenWidth / (16 * kPrefillWarps);
template <int K, bool Fp8 = false>
__global__ void __launch_bounds__(kPrefillThreads, 2)
    GroupedMoePrefill(const __grid_constant__ MoeMmaParams p, const float* input_scales,
                      float* down_scales, const ExpertProjection* down) {
  constexpr int panels = K == kHiddenWidth ? kIntermediatePanels : kOutputPanels;
  __shared__ Quad<B> gate[K == kHiddenWidth ? kMoeMmaPrefillRows * 32 : 1];

  // Finish all output panels for a stripe of expert tiles while its activations fit in L2.
  __shared__ __align__(16) float panel[kEpilogueRows][kHadamardWidth];
  const int job = blockIdx.x / (kJobStripe * panels) * kJobStripe + blockIdx.x % kJobStripe;
  if (job >= *p.num_tiles) return;
  int begin = p.tile_begin[job], rows = p.tile_end[job] - begin;
  ExpertProjection expert = p.table[p.tile_expert[job]];
  int tile = (blockIdx.x / kJobStripe % panels) * kPrefillWarps + threadIdx.x / 32;
  // The first epilogue barrier publishes the scales and bounds to every warp.
  __shared__ std::conditional_t<K == kHiddenWidth, GateUpTile, PrefillOutputTile> output_tile;
  if (threadIdx.x < 32) {
    int q = tile * 4 + threadIdx.x;
    auto svh = static_cast<const Quad<__half>*>(expert.svh);
    output_tile.scales[threadIdx.x] = svh[q];
    if constexpr (K == kHiddenWidth) {
      output_tile.up_scale[threadIdx.x] = svh[q + kIntermediatePanels * 32];
      output_tile.down_scale[threadIdx.x] =
          static_cast<const Quad<__half>*>(down[p.tile_expert[job]].suh)[q];
    }
  }
  if (!threadIdx.x) {
    output_tile.begin = begin;
    output_tile.rows = rows;
    if constexpr (K == kHiddenWidth) {
      output_tile.fragment = p.source_rows[begin];
      output_tile.panel = tile / kPrefillWarps;
      output_tile.trellis = expert.trellis;
    }
  }
  if constexpr (K == kHiddenWidth) __syncthreads();
  auto project = [&]<int K2>() {
    auto run = [&]<int R>() {
      if constexpr (K == kHiddenWidth) {
        GateUpPass<K2, R, false, Fp8>(p, input_scales, panel, output_tile, gate);
        __syncthreads();
        GateUpPass<K2, R, true, Fp8>(p, input_scales, panel, output_tile, gate);
      } else {
        DownPass<K2, R, Fp8>(p, input_scales, expert, begin, tile, panel, output_tile);
      }
    };
    if (rows <= 8)
      run.template operator()<8>();
    else if (rows <= 16)
      run.template operator()<16>();
    else if (rows <= 24)
      run.template operator()<24>();
    else if (rows <= 32)
      run.template operator()<32>();
    else if (rows <= 40)
      run.template operator()<40>();
    else if (rows <= 48)
      run.template operator()<48>();
    else if (rows <= 56)
      run.template operator()<56>();
    else if (rows <= 64)
      run.template operator()<64>();
    else if (rows <= 72)
      run.template operator()<72>();
    else if (rows <= 80)
      run.template operator()<80>();
    else if (rows <= 88)
      run.template operator()<88>();
    else
      run.template operator()<kMoeMmaPrefillRows>();
  };
  if (expert.k2 == 6)
    project.template operator()<6>();
  else
    project.template operator()<7>();

  if constexpr (K == kHiddenWidth) {
    // Each lane consumes the same rows and columns it produced in the Up pass.
    int lane = threadIdx.x % 32, col = output_tile.panel * kHadamardWidth + lane * 4;
    auto scale = output_tile.down_scale[lane];
    int fragment = output_tile.fragment;
    for (int r = threadIdx.x / 32; r < output_tile.rows; r += kPrefillWarps) {
      auto act = gate[r * 32 + lane];
      float v[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) v[j] = float(act.v[j]) * float(scale.v[j]);
      PanelWht(v);
      StorePrefillFragments<kIntermediateWidth, Fp8>(p.projected, down_scales, fragment + r, col,
                                                     v);
    }
  }
}

template <int K>
void LaunchProjection(MoeMmaParams p, MoeGroupParams group, cudaStream_t stream,
                      bool fp8_prefill = false, const float* input_scales = nullptr,
                      float* down_scales = nullptr, const ExpertProjection* down = nullptr) {
  if (group.tile_rows == 4) {
    GroupedMoeMma<K, 1><<<kPersistentBlocks, kBlockThreads, 0, stream>>>(p);
  } else {
    int max_tiles = group.tokens * 8 / group.tile_rows + 128;
    static_assert(kHiddenWidth % (16 * kPrefillWarps) == 0);
    dim3 grid(((max_tiles + kJobStripe - 1) / kJobStripe) * kJobStripe *
              (K == kHiddenWidth ? kIntermediatePanels : kOutputPanels));
    if (fp8_prefill)
      GroupedMoePrefill<K, true>
          <<<grid, kPrefillThreads, 0, stream>>>(p, input_scales, down_scales, down);
    else
      GroupedMoePrefill<K, false>
          <<<grid, kPrefillThreads, 0, stream>>>(p, input_scales, down_scales, down);
  }
}

// Round each expert output to BF16 before SwiGLU or routing weight multiplication.
__device__ void FinishPanel(MoeMmaParams p, int row, int panel, const __half* scale,
                            float (&v)[4]) {
  int lane = threadIdx.x % 32;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    int col = panel * kHadamardWidth + j * 32 + lane;
    v[j] = p.projected[size_t(row) * p.n + col];
  }
  Hadamard(v);
#pragma unroll
  for (int j = 0; j < 4; ++j)
    v[j] = __bfloat162float(
        __float2bfloat16_rn(v[j] * __half2float(scale[panel * kHadamardWidth + j * 32 + lane])));
}
__global__ void ActivatePrepare(MoeMmaParams p, const ExpertProjection* down, const int* expert_ids,
                                __half* rotated, int rows) {
  const size_t task = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const int row = task / kIntermediatePanels, panel = task % kIntermediatePanels,
            lane = threadIdx.x % 32, k = p.n / 2;
  if (row >= rows) return;
  int e = expert_ids[row];
  auto scale = static_cast<const __half*>(p.table[e].svh);
  float g[4], u[4];
  FinishPanel(p, row, panel, scale, g);
  FinishPanel(p, row, panel + k / kHadamardWidth, scale, u);
  auto suh = static_cast<const __half*>(down[e].suh);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float x = g[j];
    float act =
        (4.f * tanhf(x / 4.f)) * (1.f / (1.f + expf(-x))) * (25.f * tanhf(u[j] * (1.f / 25.f)));
    g[j] = __bfloat162float(__float2bfloat16_rn(act)) *
           __half2float(suh[panel * kHadamardWidth + j * 32 + lane]);
  }
  Hadamard(g);
#pragma unroll
  for (int j = 0; j < 4; ++j)
    StoreCompensated(rotated, row, k, panel * kHadamardWidth + j * 32 + lane, g[j]);
}
__device__ B AccumulatePanel(MoeMmaParams p, const int* ids, const int* map, const float* weights,
                             int token, int panel) {
  int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const size_t slot = token * 8 + warp;
  int e = ids[slot], row = map[slot];
  float v[4];
  FinishPanel(p, row, panel, static_cast<const __half*>(p.table[e].svh), v);
  __shared__ float values[8][kHadamardWidth];
  int order = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) order += ids[token * 8 + i] < e;
#pragma unroll
  for (int j = 0; j < 4; ++j) values[order][32 * j + lane] = __fmul_rn(weights[slot], v[j]);
  __syncthreads();
  if (threadIdx.x < kHadamardWidth) {
    float sum = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) sum = __fadd_rn(sum, values[i][threadIdx.x]);
    return __float2bfloat16_rn(sum);
  }
  return __float2bfloat16_rn(0.f);
}
// Each lane reduces four channels in the same expert-ID order as AccumulatePanel.
__device__ Quad<B> ReducePrefill(MoeMmaParams p, const int* ids, const int* map,
                                 const float* weights, int token, int col) {
  int lane = threadIdx.x % 32;
  int slot = token * 8 + lane % 8, e = ids[slot], row = map[slot], rank = 0;
  float weight = weights[slot];
#pragma unroll
  for (int i = 0; i < 8; ++i) rank += __shfl_sync(~0u, e, i) < e;
  const auto* projected = reinterpret_cast<const Quad<B>*>(p.projected);
  float acc[4]{};
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    // Every eight-lane group contains the same routes. Select the first matching lane.
    int from = __ffs(__ballot_sync(~0u, rank == i)) - 1;
    int src = __shfl_sync(~0u, row, from);
    float w = __shfl_sync(~0u, weight, from);
    auto x = projected[(size_t(src) * kHiddenWidth + col) / 4];
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = __fadd_rn(acc[j], __fmul_rn(w, float(x.v[j])));
  }
  Quad<B> out;
#pragma unroll
  for (int j = 0; j < 4; ++j) out.v[j] = __float2bfloat16_rn(acc[j]);
  return out;
}
__global__ void FinishAccumPrefill(MoeMmaParams p, const int* ids, const int* map,
                                   const float* weights) {
  int token = blockIdx.y, col = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
  if (col >= kHiddenWidth) return;
  auto out = ReducePrefill(p, ids, map, weights, token, col);
  static_cast<Quad<B>*>(p.output)[(size_t(token) * kHiddenWidth + col) / 4] = out;
}
constexpr int kConvPrefillRows = 64;
__global__ void FinishAccumConvPrefill(MoeMmaParams p, const int* ids, const int* map,
                                       const float* weights, int tokens, MoeConvParams conv) {
  const int col = blockIdx.x * 128 + threadIdx.x % 32 * 4;
  auto finish = [&](int row) { return ReducePrefill(p, ids, map, weights, row, col); };
  auto store = [&](int idx, const float (&y)[4]) {
    auto part = reinterpret_cast<const float4*>(conv.partial)[idx];
    static_cast<Quad<B>*>(conv.hidden)[idx] = {
        {__float2bfloat16_rn(part.x + y[0]), __float2bfloat16_rn(part.y + y[1]),
         __float2bfloat16_rn(part.z + y[2]), __float2bfloat16_rn(part.w + y[3])}};
  };
  flint::sconv::FinishPrefillTile<kConvPrefillRows, kHiddenWidth>(tokens, conv.weight, conv.state,
                                                                  finish, store);
}
__global__ void FinishAccum(MoeMmaParams p, const int* ids, const int* map, const float* weights) {
  int token = blockIdx.x / kHiddenPanels, panel = blockIdx.x % kHiddenPanels;
  B result = AccumulatePanel(p, ids, map, weights, token, panel);
  if (threadIdx.x < kHadamardWidth)
    static_cast<B*>(p.output)[token * p.n + panel * kHadamardWidth + threadIdx.x] = result;
}
__global__ void __cluster_dims__(8, 1, 1) FinishConv(MoeMmaParams p, const int* ids, const int* map,
                                                     const float* weights, MoeConvParams conv) {
  auto cluster = cooperative_groups::this_cluster();
  int token = cluster.block_rank(), panel = blockIdx.x / 8, lane = threadIdx.x;
  int channel = panel * kHadamardWidth + lane;
  __shared__ B sample[kHadamardWidth];
  B result = AccumulatePanel(p, ids, map, weights, token, panel);
  if (lane < kHadamardWidth) sample[lane] = result;
  cluster.sync();
  if (lane < kHadamardWidth) {
    // One CTA per token. All eight rounded samples remain live across the cluster.
    float history[3], w[4];
#pragma unroll
    for (int tap = 0; tap < 3; ++tap) {
      int row = conv.tree ? int(conv.tree->anc[token][tap]) : token - 3 + tap;
      history[tap] = row < 0 ? conv.state[(3 + row) * p.n + channel]
                             : float(cluster.map_shared_rank(sample, row)[lane]);
    }
#pragma unroll
    for (int tap = 0; tap < 4; ++tap)
      w[tap] = float(static_cast<const B*>(conv.weight)[channel * 4 + tap]);
    if (token < 3) conv.trace[token * p.n + channel] = conv.state[token * p.n + channel];
    float x = float(result);
    conv.trace[(3 + token) * p.n + channel] = x;
    float y = float(flint::sconv::Convolve({history[0], history[1], history[2]}, x, w, false));
    int i = token * p.n + channel;
    static_cast<B*>(conv.hidden)[i] = __float2bfloat16_rn(conv.partial[i] + y);
  }
  // Complete every remote read before any CTA releases its shared memory.
  cluster.sync();
}

__device__ void FinishPrefillPanel(MoeMmaParams p, int row, int col, const Quad<__half>* scale,
                                   float (&v)[4]) {
  float4 x = *reinterpret_cast<const float4*>(p.projected + size_t(row) * p.n + col);
  v[0] = x.x;
  v[1] = x.y;
  v[2] = x.z;
  v[3] = x.w;
  PanelWht(v);
  Quad<__half> svh = scale[col / 4];
#pragma unroll
  for (int j = 0; j < 4; ++j)
    v[j] = __bfloat162float(__float2bfloat16_rn(v[j] * __half2float(svh.v[j])));
}

// One warp owns one full 2304-channel routed row across all 18 Hadamard panels.
// Pass 1 computes PanelWht(128) into 18KB smem; Pass 2 computes exact per-192-segment
// dynamic amax (12 segments matching the EXL3 trellis segments) and packs FP8 B-fragments.
__global__ void PrepareFragmentsFp8Seg(MoeMmaParams p, MoeGroupParams group, void* rotated,
                                       float* seg_scales) {
  constexpr int kWarps = kWarpsPerBlock;  // 4 warps -> 4 * 2304 * 2B = 18432 B smem
  __shared__ Quad<__half> smem[kWarps][kHiddenWidth / 4];
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int row = blockIdx.x * kWarps + warp;
  if (row >= group.tokens * 8) return;
  const int token = reinterpret_cast<const int*>(p.projected)[row];
  const int expert = group.grouped_expert[row];
  const int dst_row = group.grouped_source[row];
  const auto* x_row = static_cast<const Quad<B>*>(p.input) + size_t(token) * (kHiddenWidth / 4);
  const auto* suh = static_cast<const Quad<__half>*>(p.table[expert].suh);
#pragma unroll 1
  for (int panel = 0; panel < kHiddenPanels; ++panel) {
    int col = panel * kHadamardWidth + lane * 4;
    auto x = x_row[col / 4];
    auto sc = suh[col / 4];
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = __bfloat162float(x.v[j]) * __half2float(sc.v[j]);
    PanelWht(v);
    Quad<__half> hq;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float vf = isfinite(v[j]) ? fminf(fmaxf(v[j], -65504.f), 65504.f) : 0.f;
      hq.v[j] = __float2half_rn(vf);
    }
    smem[warp][col / 4] = hq;
  }
  __syncwarp();
  const int frag_blk = dst_row / kFragmentRows;
  const int r_in_blk = dst_row % kFragmentRows;
  // Single smem read pass per 192-element segment: lanes 0..31 load first 128 elements (v0),
  // lanes 0..15 load remaining 64 elements (v1), compute exact amax in registers, then pack.
#pragma unroll 1
  for (int seg = 0; seg < kMoeSegments; ++seg) {
    const int seg_base = seg * 192;
    const int col0 = seg_base + lane * 4;
    auto hq0 = smem[warp][col0 / 4];
    float v0[4] = {__half2float(hq0.v[0]), __half2float(hq0.v[1]), __half2float(hq0.v[2]),
                   __half2float(hq0.v[3])};
    float amax = fmaxf(fmaxf(fabsf(v0[0]), fabsf(v0[1])), fmaxf(fabsf(v0[2]), fabsf(v0[3])));
    const int col1 = seg_base + 128 + (lane & 15) * 4;
    float v1[4] = {};
    if (lane < 16) {
      auto hq1 = smem[warp][col1 / 4];
      v1[0] = __half2float(hq1.v[0]);
      v1[1] = __half2float(hq1.v[1]);
      v1[2] = __half2float(hq1.v[2]);
      v1[3] = __half2float(hq1.v[3]);
      amax =
          fmaxf(amax, fmaxf(fmaxf(fabsf(v1[0]), fabsf(v1[1])), fmaxf(fabsf(v1[2]), fabsf(v1[3]))));
    }
#pragma unroll
    for (int d = 16; d; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, d));
    const bool valid_scale = (amax > kFp8MinSafeAmax) && isfinite(amax);
    const float inv_scale = valid_scale ? (kGateUpFp8Peak / amax) : 0.f;
    if (lane == 0) {
      seg_scales[(frag_blk * kMoeSegments + seg) * kFragmentRows + r_in_blk] =
          valid_scale ? amax * (0.5f / kGateUpFp8Peak) : 0.f;
    }
    StorePanelFp8<kHiddenWidth>(rotated, dst_row, col0, v0, inv_scale);
    {
      float s0 = valid_scale ? v1[0] * inv_scale : 0.f;
      float s1 = valid_scale ? v1[1] * inv_scale : 0.f;
      float s2 = valid_scale ? v1[2] * inv_scale : 0.f;
      float s3 = valid_scale ? v1[3] * inv_scale : 0.f;
      uint16_t e0, e1;
      asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e0) : "f"(s1), "f"(s0));
      asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e1) : "f"(s3), "f"(s2));
      uint32_t w0 = e0, w1 = e1;
      uint32_t lo = __shfl_xor_sync(0xffffffffu, w0, 2);
      uint32_t hi = __shfl_xor_sync(0xffffffffu, w1, 2);
      uint32_t word16 = (lane & 2) ? (hi | (w1 << 16)) : (w0 | (lo << 16));
      uint32_t peer = __shfl_xor_sync(0xffffffffu, word16, 4);
      if (lane < 16 && (lane & 4) == 0) {
        int k32_tile = col1 / 32;
        int pair_id = 2 * (lane & 1) + ((lane >> 1) & 1);
        int offset = (dst_row / kFragmentRows * (kHiddenWidth / 32) + k32_tile) * kFragmentStride +
                     (dst_row % kFragmentRows) * 4 + pair_id;
        __stcs(static_cast<uint2*>(rotated) + offset, make_uint2(word16, peer));
      }
    }
  }
}

template <int K, bool Compensated = false>
__global__ void PrepareFragments(MoeMmaParams p, MoeGroupParams group, const ExpertProjection* down,
                                 __half* rotated, float* prefill_scales = nullptr) {
  constexpr int panels = K / kHadamardWidth;
  int block = blockIdx.x;
  if constexpr (K == kHiddenWidth && Compensated) {
    if (block == 0) {
      flint::BuildMoeGroups<true, Compensated>(group);
      return;
    }
    --block;
  }
  int task = block * kWarpsPerBlock + threadIdx.x / 32;
  int row = task / panels;
  if (row >= group.tokens * 8) return;
  int col = task % panels * kHadamardWidth + threadIdx.x % 32 * 4;
  float v[4];
  if constexpr (K == kHiddenWidth) {
    int token = Compensated ? row / 8 : reinterpret_cast<const int*>(p.projected)[row];
    int expert = Compensated ? group.ids[row] : group.grouped_expert[row];
    auto x = static_cast<const Quad<B>*>(p.input)[(size_t(token) * K + col) / 4];
    auto scale = static_cast<const Quad<__half>*>(p.table[expert].suh)[col / 4];
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = __bfloat162float(x.v[j]) * __half2float(scale.v[j]);
  } else {
    int e = group.grouped_expert[row];
    float u[4];
    static_assert(Compensated);
    const auto* scale = static_cast<const Quad<__half>*>(p.table[e].svh);
    FinishPrefillPanel(p, row, col, scale, v);
    FinishPrefillPanel(p, row, K + col, scale, u);
    auto suh = static_cast<const Quad<__half>*>(down[e].suh)[col / 4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float x = v[j];
      float act =
          (4.f * tanhf(x / 4.f)) * (1.f / (1.f + expf(-x))) * (25.f * tanhf(u[j] * (1.f / 25.f)));
      v[j] = __bfloat162float(__float2bfloat16_rn(act)) * __half2float(suh.v[j]);
    }
  }
  PanelWht(v);
  if constexpr (!Compensated) {
    StorePrefillFragments<K>(rotated, prefill_scales, group.grouped_source[row], col, v);
  } else {
#pragma unroll
    for (int j = 0; j < 4; j += 2) {
      __half2 hi = __floats2half2_rn(v[j], v[j + 1]);
      float2 rounded = __half22float2(hi);
      __half2 lo = __floats2half2_rn((v[j] - rounded.x) * kResidualScale,
                                     (v[j + 1] - rounded.y) * kResidualScale);
      *reinterpret_cast<__half2*>(rotated + FragmentOffset(row, K, col + j, 0)) = hi;
      *reinterpret_cast<__half2*>(rotated + FragmentOffset(row, K, col + j, 1)) = lo;
    }
  }
}
}  // namespace
int flint_moe_mma_layout(MoeMmaParams p, const ExpertProjection* down, const float* weights,
                         void* rotated, MoeGroupParams group, void* stream,
                         const MoeConvParams* conv, bool fp8_prefill) {
  if (p.k != kHiddenWidth || p.n != kHiddenWidth || group.tokens < 1 ||
      (group.tile_rows != 4 && group.tile_rows != kMoeMmaPrefillRows))
    return cudaErrorInvalidValue;
  if (conv && ((conv->trace ? group.tokens != 8 : group.tokens <= 32) || !conv->weight ||
               !conv->state || !conv->partial || !conv->hidden))
    return cudaErrorInvalidValue;
  const int rows = group.tokens * 8;
  auto s = static_cast<cudaStream_t>(stream);
  auto blocks = [rows](int panels) {
    return (size_t(rows) * panels + kWarpsPerBlock - 1) / kWarpsPerBlock;
  };
  auto* fragments = static_cast<__half*>(rotated);
  float* hidden_scales = nullptr;
  float* down_scales = nullptr;
  if (group.tile_rows == kMoeMmaPrefillRows) {
    const size_t frag_rows = flint_moe_fragment_rows(rows, 128, group.tile_rows);
    hidden_scales =
        reinterpret_cast<float*>(static_cast<uint8_t*>(rotated) + frag_rows * kHiddenWidth);
    down_scales = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(p.projected) +
                                           frag_rows * kIntermediateWidth);
    // Reuse projection scratch until the Gate/Up kernel starts.
    constexpr int threads = flint::kPrefillGroupThreads;
    int nblocks = (rows + threads - 1) / threads;
    auto* tokens = reinterpret_cast<int*>(p.projected);
    auto* padding = tokens + rows;
    auto* hist = padding + 128;
    flint::HistogramPrefill<<<nblocks, threads, 0, s>>>(group, hist);
    flint::BuildPrefillTiles<kFragmentRows><<<1, 128, 0, s>>>(group, nblocks, hist, padding);
    flint::ScatterPrefill<<<nblocks, threads, 0, s>>>(group, hist, padding, tokens);
    if (fp8_prefill) {
      PrepareFragmentsFp8Seg<<<(rows + kWarpsPerBlock - 1) / kWarpsPerBlock, kBlockThreads, 0, s>>>(
          p, group, rotated, hidden_scales);
    } else {
      PrepareFragments<kHiddenWidth><<<blocks(kHiddenPanels), kBlockThreads, 0, s>>>(
          p, group, down, fragments, hidden_scales);
    }
  } else if (group.tokens == 8)
    PrepareFragments<kHiddenWidth, true>
        <<<1 + blocks(kHiddenPanels), kBlockThreads, 0, s>>>(p, group, down, fragments);
  else
    PrepareMoeInput<<<1 + blocks(kHiddenPanels), kBlockThreads, 0, s>>>(p, fragments, rows, group);
  if (auto error = cudaGetLastError(); error != cudaSuccess) return error;
  p.input = fragments;
  LaunchProjection<kHiddenWidth>(p, group, s, fp8_prefill, hidden_scales, down_scales, down);
  if (auto error = cudaGetLastError(); error != cudaSuccess) return error;
  if (group.tile_rows == kMoeMmaPrefillRows) {
    p.input = p.projected;
    p.projected = static_cast<float*>(rotated);
  } else if (group.tokens == 8)
    PrepareFragments<kIntermediateWidth, true>
        <<<blocks(kIntermediatePanels), kBlockThreads, 0, s>>>(p, group, down, fragments);
  else
    ActivatePrepare<<<blocks(kIntermediatePanels), kBlockThreads, 0, s>>>(
        p, down, group.grouped_expert, fragments, rows);
  if (auto error = cudaGetLastError(); error != cudaSuccess) return error;
  p.k = kIntermediateWidth;
  p.table = down;
  LaunchProjection<kIntermediateWidth>(p, group, s, fp8_prefill, down_scales);
  if (auto error = cudaGetLastError(); error != cudaSuccess) return error;
  if (conv) {
    if (group.tokens > 32)
      FinishAccumConvPrefill<<<dim3(kHiddenWidth / 128,
                                    (group.tokens + kConvPrefillRows - 1) / kConvPrefillRows),
                               256, 0, s>>>(p, group.ids, group.slot_to_grouped, weights,
                                            group.tokens, *conv);
    else
      FinishConv<<<8 * kHiddenPanels, 256, 0, s>>>(p, group.ids, group.slot_to_grouped, weights,
                                                   *conv);
    return cudaGetLastError();
  }
  if (group.tile_rows == kMoeMmaPrefillRows) {
    constexpr int threads = 4 * 32;
    FinishAccumPrefill<<<dim3((kHiddenWidth / 4 + threads - 1) / threads, group.tokens), threads, 0,
                         s>>>(p, group.ids, group.slot_to_grouped, weights);
    return cudaGetLastError();
  }
  FinishAccum<<<size_t(group.tokens) * kHiddenPanels, 256, 0, s>>>(p, group.ids,
                                                                   group.slot_to_grouped, weights);
  return cudaGetLastError();
}
