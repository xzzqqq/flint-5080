#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "exl3_fragment.cuh"
#include "exl3_moe_ops.h"
#include "moe_group.cuh"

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

// Lane order of the two FP16 B fragments (high part and scaled residual).
__device__ size_t FragmentOffset(unsigned row, int k, int col, int low) {
  int j = col % 32;
  int inner = j / 2 % 4 * 8 + j / 16 * 4 + j / 8 % 2 * 2 + j % 2;
  return size_t(row) * (2 * k) + (low * k + col / 32 * 32 + inner);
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
__device__ void ApplyMma(const unsigned (&a)[4], const unsigned (&input)[2], float (&acc)[4]) {
  // A is W-transpose (16 output columns); B is up to eight token rows.
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
      : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
      : "r"(a[0]), "r"(a[2]), "r"(a[1]), "r"(a[3]), "r"(input[0]), "r"(input[1]));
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

template <int K>
void LaunchProjection(MoeMmaParams p, int tile_rows, cudaStream_t stream) {
  if (tile_rows == 4)
    GroupedMoeMma<K, 1><<<kPersistentBlocks, kBlockThreads, 0, stream>>>(p);
  else
    GroupedMoeMma<K, kMoeMmaPrefillRows / 4><<<kPersistentBlocks, kBlockThreads, 0, stream>>>(p);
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
__global__ void FinishAccum(MoeMmaParams p, const int* ids, const int* map, const float* weights) {
  const size_t token = blockIdx.x / kHiddenPanels;
  int panel = blockIdx.x % kHiddenPanels, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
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
    static_cast<B*>(p.output)[token * p.n + panel * kHadamardWidth + threadIdx.x] =
        __float2bfloat16_rn(sum);
  }
}
}  // namespace
int flint_moe_mma_layout(MoeMmaParams p, const ExpertProjection* down, const float* weights,
                         void* rotated, MoeGroupParams group, void* stream) {
  if (p.k != kHiddenWidth || p.n != kHiddenWidth || group.tokens < 1 ||
      (group.tile_rows != 4 && group.tile_rows != kMoeMmaPrefillRows))
    return cudaErrorInvalidValue;
  const int rows = group.tokens * 8;
  auto s = static_cast<cudaStream_t>(stream);
  auto blocks = [rows](int panels) {
    return (size_t(rows) * panels + kWarpsPerBlock - 1) / kWarpsPerBlock;
  };
  auto* fragments = static_cast<__half*>(rotated);
  PrepareMoeInput<<<1 + blocks(kHiddenPanels), kBlockThreads, 0, s>>>(p, fragments, rows, group);
  if (auto error = cudaGetLastError(); error != cudaSuccess) return error;
  p.input = fragments;
  LaunchProjection<kHiddenWidth>(p, group.tile_rows, s);
  if (auto error = cudaGetLastError(); error != cudaSuccess) return error;
  ActivatePrepare<<<blocks(kIntermediatePanels), kBlockThreads, 0, s>>>(
      p, down, group.grouped_expert, fragments, rows);
  if (auto error = cudaGetLastError(); error != cudaSuccess) return error;
  p.k = kIntermediateWidth;
  p.table = down;
  LaunchProjection<kIntermediateWidth>(p, group.tile_rows, s);
  if (auto error = cudaGetLastError(); error != cudaSuccess) return error;
  FinishAccum<<<size_t(group.tokens) * kHiddenPanels, 256, 0, s>>>(p, group.ids,
                                                                   group.slot_to_grouped, weights);
  return cudaGetLastError();
}
