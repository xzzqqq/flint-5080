#include <cuda_bf16.h>

#include "exl3_dense_ops.h"
#include "exl3_fragment.cuh"

namespace {
using B = __nv_bfloat16;
constexpr int kWarps = 4;
constexpr int kSegments = 12;

// The combined N axis follows Q, K, V, output gate. All boundaries are CTA-aligned.
template <int K>
struct Shape {
  static constexpr int count = K == 2304 ? 4 : 1;
  static constexpr int columns = K == 2304 ? 8192 : 2304;
  __device__ static int Matrix(int col) {
    if constexpr (K == 3072) return 0;
    return col < 3072 ? 0 : col < 4096 ? 1 : col < 5120 ? 2 : 3;
  }
  __device__ static int Offset(int m) { return m == 0 ? 0 : 2048 + m * 1024; }
  __device__ static int Width(int m) {
    if constexpr (K == 3072) return 2304;
    return m == 1 || m == 2 ? 1024 : 3072;
  }
};

// Four adjacent elements per lane keep WHT input, scale and output vectorized.
__device__ void PanelWht(float (&v)[4]) {
  // Round normalization before the first butterfly, as in canonical WHT.
#pragma unroll
  for (float& x : v) x = __fmul_rn(x, 0.0883883461356163f);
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

struct alignas(8) BfQuad {
  B v[4];
};
struct alignas(8) HalfQuad {
  __half v[4];
};

constexpr int kPrefetchChunk = 32 * 1024;
__device__ void Prefetch(const short* weights, int bytes, int task, int tasks) {
  for (int offset = task * kPrefetchChunk; offset < bytes; offset += tasks * kPrefetchChunk) {
    auto address = reinterpret_cast<const char*>(weights) + offset;
    int count = min(kPrefetchChunk, bytes - offset);
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(address), "r"(count));
  }
}
template <int K, bool Prefill = false>
__global__ void DensePrepare(DenseMmaParams p) {
  const int task = blockIdx.x * kWarps + threadIdx.x / 32;
  int row = task / (K / 128), m = blockIdx.y, lane = threadIdx.x % 32;
  if (row >= p.rows) return;
  const int first = task % (K / 128) * 128 + lane * 4;
  const auto& mat = p.matrix[m];
  if constexpr (K == 2304 && !Prefill) {
    // Stage the first quarter of each 6-bit trellis while rotating its input.
    if (p.rows <= 32 && lane == 0)
      Prefetch(mat.trellis, K * Shape<K>::Width(m) * 3 / 16, task, p.rows * (K / 128));
  }
  size_t index = (size_t(row) * K + first) / 4;
  auto x = static_cast<const BfQuad*>(mat.input)[index];
  auto scale = static_cast<const HalfQuad*>(mat.suh)[first / 4];
  if constexpr (K == 3072) {
    if (p.gate) {
      auto gate = static_cast<const BfQuad*>(p.gate)[index];
#pragma unroll
      for (int j = 0; j < 4; ++j)
        x.v[j] = __float2bfloat16_rn(__bfloat162float(x.v[j]) *
                                     (1.f / (1.f + expf(-__bfloat162float(gate.v[j])))));
    }
  }
  float v[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) v[j] = __bfloat162float(x.v[j]) * __half2float(scale.v[j]);
  PanelWht(v);
#pragma unroll
  for (int j = 0; j < 4; j += 2) {
    size_t fragment_row = size_t(m) * p.rows + row;
    auto* fragments = static_cast<__half*>(p.fragments);
    if constexpr (Prefill) {
      auto offset = flint::exl3::FragmentOffset(0, K, first + j, 0);
      *reinterpret_cast<__half2*>(fragments + fragment_row * K + offset) =
          flint::exl3::PackPrefillHalf(v[j], v[j + 1]);
    } else {
      __half2 hi = __floats2half2_rn(v[j], v[j + 1]);
      float2 rounded = __half22float2(hi);
      __half2 lo = __floats2half2_rn((v[j] - rounded.x) * 4096.f, (v[j + 1] - rounded.y) * 4096.f);
      auto* dst = fragments + flint::exl3::FragmentOffset(fragment_row, K, first + j, 0);
      *reinterpret_cast<__half2*>(dst) = hi;
      *reinterpret_cast<__half2*>(dst + K) = lo;
    }
  }
}

template <int K, int RowGroups, int SmallSplits = flint_dense_mma_splits(8, K)>
__global__ void DenseMma(DenseMmaParams p) {
  using S = Shape<K>;
  constexpr int groups = K / 768;
  int lane = threadIdx.x % 32, tile = blockIdx.x * kWarps + threadIdx.x / 32;
  int m = S::Matrix(tile * 16), first_row = blockIdx.z * (4 * RowGroups);
  const uint4* input[RowGroups];
#pragma unroll
  for (int g = 0; g < RowGroups; ++g) {
    int row = min(first_row + g * 4 + lane / 4 % 4, p.rows - 1);
    input[g] = static_cast<const uint4*>(p.fragments) +
               (size_t(m) * p.rows + size_t(row)) * (2 * K / 8) + lane / 16 * (K / 8) + lane % 4;
  }
  // One warp owns 16 output columns and reuses every decoded A across row groups.
  int length = RowGroups < 4 ? kSegments / SmallSplits : kSegments / gridDim.y;
  float sum[RowGroups][4] = {};
  for (int seg = blockIdx.y * length; seg < (blockIdx.y + 1) * length; ++seg) {
    float chunk[RowGroups][4] = {}, acc[RowGroups][4] = {};
    uint4 lows[groups], highs[groups] = {};
#pragma unroll
    for (int group = 0; group < groups; ++group)
      flint::exl3::LoadDenseSegmentedTrellis<groups>(p.matrix[m].trellis, seg,
                                                     tile - S::Offset(m) / 16, S::Width(m) / 16,
                                                     group, lows[group], highs[group]);
    uint4 inputs[groups][RowGroups][2];
#pragma unroll
    for (int group = 0; group < groups; ++group) {
#pragma unroll
      for (int g = 0; g < RowGroups; ++g) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          auto& x = inputs[group][g][i];
          asm volatile("ld.global.ca.v4.u32 {%0,%1,%2,%3},[%4];"
                       : "=r"(x.x), "=r"(x.y), "=r"(x.z), "=r"(x.w)
                       : "l"(input[g] + (seg * groups + group) * 8 + i * 4));
        }
      }
    }
#pragma unroll
    for (int group = 0; group < groups; ++group) {
      uint4 low = lows[group], high = highs[group];
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        unsigned a[4];
        const unsigned lo[] = {low.x, low.y, low.z, low.w};
        const unsigned hi[] = {high.x, high.y, high.z, high.w};
        flint::exl3::DecodeFragment12(lo[t], hi[t], a);
#pragma unroll
        for (int g = 0; g < RowGroups; ++g) {
          uint4 v = inputs[group][g][t / 2];
          unsigned b[2] = {t % 2 ? v.z : v.x, t % 2 ? v.w : v.y};
          flint::exl3::ApplyMma(a, b, chunk[g]);
          // Limit tensor-core accumulation depth before the FP32 addition.
          if (t % 2 == 1) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              acc[g][j] += chunk[g][j];
              chunk[g][j] = 0;
            }
          }
        }
      }
    }
#pragma unroll
    for (int g = 0; g < RowGroups; ++g) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        // A companion MMA column holds the scaled residual for the same token.
        float residual = __shfl_xor_sync(0xffffffff, acc[g][j], 2);
        sum[g][j] += fmaf(residual, 1.f / 4096.f, acc[g][j]);
      }
    }
  }
#pragma unroll
  for (int g = 0; g < RowGroups; ++g) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int r = lane % 4 * 2 + j % 2, row = first_row + 4 * g + r;
      int col = tile * 16 + lane / 4 + j / 2 * 8;
      if (r < 4 && row < p.rows)
        p.partials[(size_t(row) * gridDim.y + blockIdx.y) * S::columns + col] = sum[g][j];
    }
  }
}

// Adjacent lanes cover 96 trellis bits. Fetch their overlapping 48-bit windows
// directly through L2. Only the middle word needs to cross between lanes.
__device__ void DecodePrefillTile(unsigned prev, unsigned curr, unsigned (&a)[4]) {
  unsigned middle = __shfl_xor_sync(0xffffffff, prev, 1);
  unsigned shift = threadIdx.x & 1 ? 0 : 16;
  flint::exl3::DecodeFragment12Window(__funnelshift_l(curr, prev, shift),
                                      __funnelshift_l(middle, curr, shift), a);
}

template <int K>
__global__ void DenseMmaPrefill(DenseMmaParams p) {
  using S = Shape<K>;
  constexpr int groups = K / (kSegments * 64);
  constexpr int row_groups = 2;
  constexpr int drain = flint::exl3::kPrefillHalfDrain;
  static_assert(drain == 1 || drain == 2 || drain == 4);
  // Visit adjacent row CTAs first for the wide Q/K/V/gate projection.
  constexpr bool rows_first = K == 2304;
  const int lane = threadIdx.x % 32;
  const int tile = (rows_first ? blockIdx.y : blockIdx.x) * kWarps + threadIdx.x / 32;
  const int first_row = (rows_first ? blockIdx.x : blockIdx.y) * 16;
  const int m = S::Matrix(tile * 16);
  const auto* trellis = reinterpret_cast<const uint4*>(p.matrix[m].trellis);
  const int base = lane / 2 * 3;
  const int prev_word = lane & 1 ? base + 1 : (base ? base - 1 : 47);
  const int curr_word = base + 2 * (lane & 1);

  const uint4* input[row_groups];
#pragma unroll
  for (int g = 0; g < row_groups; ++g) {
    int row = min(first_row + g * 8 + lane / 4, p.rows - 1);
    input[g] =
        static_cast<const uint4*>(p.fragments) + (size_t(m) * p.rows + row) * (K / 8) + lane % 4;
  }
  float sum[row_groups][4] = {};
  for (int seg = 0; seg < kSegments; ++seg) {
    uint4 prev[groups], curr[groups];
#pragma unroll
    for (int k = 0; k < groups; ++k) {
      auto words =
          trellis + (((seg * S::Width(m) / 16 + tile - S::Offset(m) / 16) * groups + k) * 48);
      prev[k] = words[prev_word];
      curr[k] = words[curr_word];
    }
    uint4 x[groups][row_groups][2];
#pragma unroll
    for (int k = 0; k < groups; ++k) {
#pragma unroll
      for (int g = 0; g < row_groups; ++g) {
#pragma unroll
        for (int i = 0; i < 2; ++i) x[k][g][i] = input[g][(seg * groups + k) * 8 + i * 4];
      }
    }
    float acc[row_groups][4] = {};
#pragma unroll
    for (int k = 0; k < groups; ++k) {
      unsigned lo[] = {prev[k].x, prev[k].y, prev[k].z, prev[k].w};
      unsigned hi[] = {curr[k].x, curr[k].y, curr[k].z, curr[k].w};
      unsigned chunk[row_groups][2] = {};
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        unsigned a[4];
        DecodePrefillTile(lo[t], hi[t], a);
#pragma unroll
        for (int g = 0; g < row_groups; ++g) {
          uint4 v = x[k][g][t / 2];
          unsigned b[] = {t % 2 ? v.z : v.x, t % 2 ? v.w : v.y};
          flint::exl3::ApplyMmaHalf(a, b, chunk[g]);
        }
        if ((t + 1) % drain == 0) {
#pragma unroll
          for (int g = 0; g < row_groups; ++g) flint::exl3::DrainMmaHalf(chunk[g], acc[g]);
        }
      }
    }
#pragma unroll
    for (int g = 0; g < row_groups; ++g) {
#pragma unroll
      for (int j = 0; j < 4; ++j) sum[g][j] += acc[g][j];
    }
  }
#pragma unroll
  for (int g = 0; g < row_groups; ++g) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int row = first_row + g * 8 + lane % 4 * 2 + j % 2;
      int col = tile * 16 + lane / 4 + j / 2 * 8;
      if (row < p.rows) p.partials[size_t(row) * S::columns + col] = sum[g][j];
    }
  }
}

template <int K, int Splits>
__global__ void DenseFinish(DenseMmaParams p) {
  using S = Shape<K>;
  int task = blockIdx.x * kWarps + threadIdx.x / 32;
  int row = task / (S::columns / 128);
  if (row >= p.rows) return;
  if constexpr (K == 2304) {
    // Attention runs between this writeback and the gated output projection.
    if (p.rows <= 32 && threadIdx.x % 32 == 0 && p.output_trellis)
      Prefetch(p.output_trellis, 3072 * 2304 * 3 / 4, task, p.rows * (S::columns / 128));
  }
  int first = task % (S::columns / 128) * 128 + threadIdx.x % 32 * 4;
  int m = S::Matrix(first), col = first - S::Offset(m);
  const auto& mat = p.matrix[m];
  auto scale = static_cast<const HalfQuad*>(mat.svh)[col / 4];
  float v[4] = {};
#pragma unroll
  for (int split = 0; split < Splits; ++split) {
    float4 part = *reinterpret_cast<const float4*>(
        p.partials + (size_t(row) * Splits + split) * S::columns + first);
    v[0] += part.x;
    v[1] += part.y;
    v[2] += part.z;
    v[3] += part.w;
  }
  PanelWht(v);
  BfQuad result;
#pragma unroll
  for (int j = 0; j < 4; ++j) result.v[j] = __float2bfloat16_rn(v[j] * __half2float(scale.v[j]));
  static_cast<BfQuad*>(mat.output)[(size_t(row) * S::Width(m) + col) / 4] = result;
}

template <int K>
int Project(DenseMmaParams p, cudaStream_t s) {
  using S = Shape<K>;
  if (p.rows <= 0) return cudaErrorInvalidValue;
  constexpr int threads = kWarps * 32;
  int splits = flint_dense_mma_splits(p.rows, K);
  auto blocks = [&](int width) { return (p.rows * (width / 128) + kWarps - 1) / kWarps; };
  dim3 prepare(blocks(K), S::count);
  if (p.rows > 32)
    DensePrepare<K, true><<<prepare, threads, 0, s>>>(p);
  else
    DensePrepare<K><<<prepare, threads, 0, s>>>(p);
  if (auto err = cudaGetLastError(); err != cudaSuccess) return err;
  dim3 grid(S::columns / (16 * kWarps), splits, (p.rows + 15) / 16);
  if (p.rows > 32) {
    dim3 prefill = K == 2304 ? dim3(grid.z, grid.x) : dim3(grid.x, grid.z);
    DenseMmaPrefill<K><<<prefill, threads, 0, s>>>(p);
  } else if (p.rows <= 4)
    DenseMma<K, 1><<<grid, threads, 0, s>>>(p);
  else if (p.rows <= 8)
    DenseMma<K, 2><<<grid, threads, 0, s>>>(p);
  else
    DenseMma<K, 4><<<grid, threads, 0, s>>>(p);
  if (auto err = cudaGetLastError(); err != cudaSuccess) return err;
  if (splits == 1)
    DenseFinish<K, 1><<<blocks(S::columns), threads, 0, s>>>(p);
  else
    DenseFinish<K, flint_dense_mma_splits(8, K)><<<blocks(S::columns), threads, 0, s>>>(p);
  return cudaGetLastError();
}
}  // namespace

int flint_dense_qkvg(DenseMmaParams p, void* stream) {
  return Project<2304>(p, static_cast<cudaStream_t>(stream));
}
int flint_dense_output(DenseMmaParams p, void* stream) {
  return Project<3072>(p, static_cast<cudaStream_t>(stream));
}
