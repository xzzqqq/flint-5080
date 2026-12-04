#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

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
constexpr int kEpilogueRows = 8;

template <int K2, int K, int TileRows>
__device__ void ProjectPrefill(MoeMmaParams p, ExpertProjection expert, int begin, int tile,
                               float (*panel)[kHadamardWidth],
                               const PrefillOutputTile& output_tile) {
  constexpr int row_groups = TileRows / 8;
  constexpr int pack = K / flint::exl3::kMoePackChannels;
  constexpr int words = 4 * K2;
  constexpr int tiles = kMoeGroupsPerSegment * pack;
  static_assert(tiles <= 12);
  const int lane = threadIdx.x % 32, word = (lane * words + 16) / 32;
  // First lane whose current word follows ours, wrapping at the trellis boundary.
  const int next_lane = (((word + 1) * 32 - 16 + words - 1) / words) % 32;
  // Expert fragments start on an eight-row boundary. Each warp therefore reads
  // one aligned group of eight rows, including the padded final group.
  const int first = p.source_rows[begin] * (K / 4) + lane;
  float sum[row_groups][4] = {};
#pragma unroll 1
  for (int seg = 0; seg < kMoeSegments; ++seg) {
    unsigned chunk[row_groups][2] = {};
#pragma unroll
    for (int k = 0; k < kMoeGroupsPerSegment; ++k) {
      const auto* weights = reinterpret_cast<const TrellisWords<pack>*>(expert.trellis) +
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
        // Undo the power-of-two input scale before the canonical WHT.
        panel[r][col ^ ((r % 8) * 4)] = 2.f * sum[g][j];
      }
    }
    __syncthreads();
#pragma unroll
    for (int rr = 0; rr < slab / 8; ++rr) {
      int r = rr * 8 + warp;
      if (start + r >= output_tile.rows) continue;
      const auto scales = output_tile.scales[lane];
      int col = lane * 4;
      auto input = *reinterpret_cast<const float4*>(&panel[r][col ^ ((r % 8) * 4)]);
      float v[4] = {input.x, input.y, input.z, input.w};
      PanelWht(v);

      Quad<B> output;
#pragma unroll
      for (int j = 0; j < 4; ++j) output.v[j] = __float2bfloat16_rn(v[j] * float(scales.v[j]));
      reinterpret_cast<Quad<B>*>(
          p.projected)[(size_t(output_tile.begin + start + r) * kHiddenWidth + panel_col + col) /
                       4] = output;
    }
    if (start + slab < TileRows) __syncthreads();
  }
}

constexpr int kPrefillWarps = 8;
constexpr int kPrefillThreads = kPrefillWarps * 32;
constexpr int kJobStripe = 32;
constexpr int kOutputPanels = kHiddenWidth / (16 * kPrefillWarps);
template <int K>
__global__ void __launch_bounds__(kPrefillThreads, 2) GroupedMoePrefill(MoeMmaParams p) {
  // Finish all output panels for a stripe of expert tiles while its activations fit in L2.
  __shared__ __align__(16) float panel[kEpilogueRows][kHadamardWidth];
  const int job = blockIdx.x / (kJobStripe * kOutputPanels) * kJobStripe + blockIdx.x % kJobStripe;
  if (job >= *p.num_tiles) return;
  int begin = p.tile_begin[job], rows = p.tile_end[job] - begin;
  ExpertProjection expert = p.table[p.tile_expert[job]];
  int tile = (blockIdx.x / kJobStripe % kOutputPanels) * kPrefillWarps + threadIdx.x / 32;
  // The first epilogue barrier publishes the scales and bounds to every warp.
  __shared__ PrefillOutputTile output_tile;
  if (threadIdx.x < 32)
    output_tile.scales[threadIdx.x] =
        static_cast<const Quad<__half>*>(expert.svh)[(tile * 16) / 4 + threadIdx.x];
  if (!threadIdx.x) {
    output_tile.begin = begin;
    output_tile.rows = rows;
  }
  auto project = [&]<int K2>() {
    if (rows <= 8)
      ProjectPrefill<K2, K, 8>(p, expert, begin, tile, panel, output_tile);
    else if (rows <= 16)
      ProjectPrefill<K2, K, 16>(p, expert, begin, tile, panel, output_tile);
    else if (rows <= 24)
      ProjectPrefill<K2, K, 24>(p, expert, begin, tile, panel, output_tile);
    else if (rows <= 32)
      ProjectPrefill<K2, K, 32>(p, expert, begin, tile, panel, output_tile);
    else if (rows <= 40)
      ProjectPrefill<K2, K, 40>(p, expert, begin, tile, panel, output_tile);
    else if (rows <= 48)
      ProjectPrefill<K2, K, 48>(p, expert, begin, tile, panel, output_tile);
    else if (rows <= 56)
      ProjectPrefill<K2, K, 56>(p, expert, begin, tile, panel, output_tile);
    else if (rows <= 64)
      ProjectPrefill<K2, K, 64>(p, expert, begin, tile, panel, output_tile);
    else if (rows <= 72)
      ProjectPrefill<K2, K, 72>(p, expert, begin, tile, panel, output_tile);
    else if (rows <= 80)
      ProjectPrefill<K2, K, 80>(p, expert, begin, tile, panel, output_tile);
    else if (rows <= 88)
      ProjectPrefill<K2, K, 88>(p, expert, begin, tile, panel, output_tile);
    else
      ProjectPrefill<K2, K, kMoeMmaPrefillRows>(p, expert, begin, tile, panel, output_tile);
  };
  if (expert.k2 == 6)
    project.template operator()<6>();
  else
    project.template operator()<7>();
}

template <int K>
void LaunchProjection(MoeMmaParams p, MoeGroupParams group, cudaStream_t stream) {
  if (group.tile_rows == 4) {
    GroupedMoeMma<K, 1><<<kPersistentBlocks, kBlockThreads, 0, stream>>>(p);
  } else {
    int max_tiles = group.tokens * 8 / group.tile_rows + 128;
    static_assert(kHiddenWidth % (16 * kPrefillWarps) == 0);
    dim3 grid(((max_tiles + kJobStripe - 1) / kJobStripe) * kJobStripe * kOutputPanels);
    GroupedMoePrefill<K><<<grid, kPrefillThreads, 0, stream>>>(p);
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
__global__ void FinishAccumPrefill(MoeMmaParams p, const int* ids, const int* map,
                                   const float* weights) {
  int token = blockIdx.y, lane = threadIdx.x % 32;
  int col = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
  if (col >= kHiddenWidth) return;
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
  static_cast<Quad<B>*>(p.output)[(size_t(token) * kHiddenWidth + col) / 4] = out;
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
      int row = token - 3 + tap;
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

__global__ void GroupPrefill(MoeGroupParams group) {
  flint::BuildMoeGroups<true, false, kMoePrefillFragmentRows>(group);
}

template <int K, bool Compensated = false>
__global__ void PrepareFragments(MoeMmaParams p, MoeGroupParams group, const ExpertProjection* down,
                                 __half* rotated) {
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
    auto x = static_cast<const Quad<B>*>(p.input)[(size_t(row / 8) * K + col) / 4];
    auto scale = static_cast<const Quad<__half>*>(p.table[group.ids[row]].suh)[col / 4];
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = __bfloat162float(x.v[j]) * __half2float(scale.v[j]);
  } else {
    int e = group.grouped_expert[row];
    float u[4];
    if constexpr (Compensated) {
      const auto* scale = static_cast<const Quad<__half>*>(p.table[e].svh);
      FinishPrefillPanel(p, row, col, scale, v);
      FinishPrefillPanel(p, row, K + col, scale, u);
    } else {
      auto* projected = reinterpret_cast<const Quad<B>*>(p.projected) + size_t(row) * p.n / 4;
      auto gate = projected[col / 4], up = projected[(K + col) / 4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        v[j] = float(gate.v[j]);
        u[j] = float(up.v[j]);
      }
    }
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
#pragma unroll
  for (int j = 0; j < 4; j += 2) {
    if constexpr (Compensated) {
      __half2 hi = __floats2half2_rn(v[j], v[j + 1]);
      float2 rounded = __half22float2(hi);
      __half2 lo = __floats2half2_rn((v[j] - rounded.x) * kResidualScale,
                                     (v[j + 1] - rounded.y) * kResidualScale);
      *reinterpret_cast<__half2*>(rotated + FragmentOffset(row, K, col + j, 0)) = hi;
      *reinterpret_cast<__half2*>(rotated + FragmentOffset(row, K, col + j, 1)) = lo;
    } else {
      int pair = (col + j) % 16 / 2;
      // Gate/up starts in routing-slot order; down already reads expert-grouped rows.
      int grouped = K == kHiddenWidth ? group.slot_to_grouped[row] : row;
      int out_row = group.grouped_source[grouped];
      int offset = PrefillInputOffset<K>(out_row, col / 16, pair % 4);
      auto* dst = reinterpret_cast<__half2*>(rotated);
      // At half scale, 192 products bounded by 64 * 4 fit in FP16.
      dst[2 * offset + pair / 4] =
          __hmul2(flint::exl3::PackPrefillHalf(v[j], v[j + 1]), __float2half2_rn(0.5f));
    }
  }
}
}  // namespace
int flint_moe_mma_layout(MoeMmaParams p, const ExpertProjection* down, const float* weights,
                         void* rotated, MoeGroupParams group, void* stream,
                         const MoeConvParams* conv) {
  if (p.k != kHiddenWidth || p.n != kHiddenWidth || group.tokens < 1 ||
      (group.tile_rows != 4 && group.tile_rows != kMoeMmaPrefillRows))
    return cudaErrorInvalidValue;
  if (conv && (group.tokens != 8 || !conv->trace || !conv->weight || !conv->state ||
               !conv->partial || !conv->hidden))
    return cudaErrorInvalidValue;
  const int rows = group.tokens * 8;
  auto s = static_cast<cudaStream_t>(stream);
  auto blocks = [rows](int panels) {
    return (size_t(rows) * panels + kWarpsPerBlock - 1) / kWarpsPerBlock;
  };
  auto* fragments = static_cast<__half*>(rotated);
  if (group.tile_rows == kMoeMmaPrefillRows) {
    GroupPrefill<<<1, kBlockThreads, 0, s>>>(group);
    PrepareFragments<kHiddenWidth>
        <<<blocks(kHiddenPanels), kBlockThreads, 0, s>>>(p, group, down, fragments);
  } else if (group.tokens == 8)
    PrepareFragments<kHiddenWidth, true>
        <<<1 + blocks(kHiddenPanels), kBlockThreads, 0, s>>>(p, group, down, fragments);
  else
    PrepareMoeInput<<<1 + blocks(kHiddenPanels), kBlockThreads, 0, s>>>(p, fragments, rows, group);
  if (auto error = cudaGetLastError(); error != cudaSuccess) return error;
  p.input = fragments;
  LaunchProjection<kHiddenWidth>(p, group, s);
  if (auto error = cudaGetLastError(); error != cudaSuccess) return error;
  if (group.tile_rows == kMoeMmaPrefillRows)
    PrepareFragments<kIntermediateWidth>
        <<<blocks(kIntermediatePanels), kBlockThreads, 0, s>>>(p, group, down, fragments);
  else if (group.tokens == 8)
    PrepareFragments<kIntermediateWidth, true>
        <<<blocks(kIntermediatePanels), kBlockThreads, 0, s>>>(p, group, down, fragments);
  else
    ActivatePrepare<<<blocks(kIntermediatePanels), kBlockThreads, 0, s>>>(
        p, down, group.grouped_expert, fragments, rows);
  if (auto error = cudaGetLastError(); error != cudaSuccess) return error;
  p.k = kIntermediateWidth;
  p.table = down;
  LaunchProjection<kIntermediateWidth>(p, group, s);
  if (auto error = cudaGetLastError(); error != cudaSuccess) return error;
  if (conv) {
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
