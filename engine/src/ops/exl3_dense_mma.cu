#include <cuda_bf16.h>

#include "dense_prepare.cuh"
#include "exl3_dense_ops.h"
#include "exl3_fragment.cuh"
#include "sconv_math.cuh"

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

using flint::dense::BfQuad;
using flint::dense::HalfQuad;
using flint::dense::PanelWht;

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
      for (int j = 0; j < 4; ++j) x.v[j] = flint::dense::Gate(x.v[j], gate.v[j]);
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
      auto* dst = fragments + flint::exl3::FragmentOffset(fragment_row, K, first + j, 0);
      flint::dense::StoreCompensated(dst, K, v[j], v[j + 1]);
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
__device__ BfQuad FinishPanel(DenseMmaParams p, int row, int panel) {
  using S = Shape<K>;
  int task = row * (S::columns / 128) + panel;
  if constexpr (K == 2304) {
    // Attention runs between this writeback and the gated output projection.
    if (p.rows <= 32 && threadIdx.x % 32 == 0 && p.output_trellis)
      Prefetch(p.output_trellis, 3072 * 2304 * 3 / 4, task, p.rows * (S::columns / 128));
  }
  int first = panel * 128 + threadIdx.x % 32 * 4;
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
  return result;
}

template <int K, int Splits>
__global__ void DenseFinish(DenseMmaParams p) {
  using S = Shape<K>;
  int task = blockIdx.x * kWarps + threadIdx.x / 32;
  int row = task / (S::columns / 128), panel = task % (S::columns / 128);
  if (row >= p.rows) return;
  int first = panel * 128 + threadIdx.x % 32 * 4;
  int m = S::Matrix(first), col = first - S::Offset(m);
  static_cast<BfQuad*>(p.matrix[m].output)[(size_t(row) * S::Width(m) + col) / 4] =
      FinishPanel<K, Splits>(p, row, panel);
}

__global__ void DenseFinishConv(DenseMmaParams p, FusedSublayerSconvParams conv) {
  constexpr int width = Shape<3072>::columns;
  int row = threadIdx.x / 32, lane = threadIdx.x % 32, panel = blockIdx.x;
  int col = panel * 128 + lane * 4;
  __shared__ BfQuad samples[8][32];
  auto raw = FinishPanel<3072, 12>(p, row, panel);
  samples[row][lane] = raw;
  __syncthreads();
  int i = row * width + col;
  auto previous = [&](int t, int j) {
    return t < 0 ? conv.conv.state[(3 + t) * width + col + j] : float(samples[t][lane].v[j]);
  };
  BfQuad hidden = static_cast<const BfQuad*>(conv.hidden)[i / 4];
  if (conv.saved_block) static_cast<BfQuad*>(conv.saved_block)[i / 4] = hidden;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float w[4];
#pragma unroll
    for (int k = 0; k < 4; ++k)
      w[k] = float(static_cast<const B*>(conv.conv.weight)[4 * (col + j) + k]);
    float x = float(raw.v[j]);
    float y = float(flint::sconv::Convolve(
        {previous(row - 3, j), previous(row - 2, j), previous(row - 1, j)}, x, w, false));
    conv.partial[i + j] = conv.saved_block ? y : y + float(hidden.v[j]);
    conv.conv.trace[(3 + row) * width + col + j] = x;
    if (row < 3) conv.conv.trace[i + j] = conv.conv.state[i + j];
  }
}

// Each warp finishes one token. K and V share the eight time rows inside the CTA.
__global__ void DenseFinishQkv(DenseMmaParams p, FusedQkvPrepParams prep) {
  int panel = blockIdx.x, t = threadIdx.x / 32, lane = threadIdx.x % 32;
  int first = panel * 128 + lane * 4, m = Shape<2304>::Matrix(first);
  int col = first - Shape<2304>::Offset(m);
  BfQuad a = FinishPanel<2304, 3>(p, t, panel);
  if (m == 3) {
    static_cast<BfQuad*>(p.matrix[m].output)[(t * 3072 + col) / 4] = a;
    return;
  }
  float x[4];
  if (m == 0) {
    auto w = static_cast<const BfQuad*>(prep.q_scale)[col / 4];
#pragma unroll
    for (int j = 0; j < 4; ++j) x[j] = float(a.v[j]) * float(w.v[j]);
    float clip = flint::sconv::ClipScale(flint::sconv::SumSquares(x));
    float scale = 1.f;
    if (prep.full) {
      int pos = prep.d_pos ? *prep.d_pos + prep.pos_offset : prep.position;
      scale += 0.1f * logf(fmaxf(1.f, (pos + t + 1) / 8192.f));
    }
#pragma unroll
    for (int j = 0; j < 4; ++j)
      a.v[j] = __float2bfloat16_rn(float(__float2bfloat16_rn(x[j] * clip)) * scale);
    static_cast<BfQuad*>(prep.q)[(t * 3072 + col) / 4] = a;
    return;
  }
  int kv = m - 1;
  const auto& conv = prep.kv[kv];
  __shared__ BfQuad history[8][32];
  history[t][lane] = a;
  __syncthreads();
  auto sample = [&](int row, int j) {
    return row < 0 ? conv.state[(3 + row) * 1024 + col + j] : float(history[row][lane].v[j]);
  };
  float delta[4]{};
  if (prep.full) {
#pragma unroll
    for (int tap = 0; tap < 4; ++tap) delta[tap] = flint::sconv::Delta(prep, kv, t, col / 128, tap);
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float w[4];
#pragma unroll
    for (int tap = 0; tap < 4; ++tap) {
      auto weights = static_cast<const B*>(conv.weight);
      w[tap] = prep.full ? float(weights[tap * 1024 + col + j]) + delta[tap]
                         : float(weights[4 * (col + j) + tap]);
    }
    float raw = float(a.v[j]);
    if (t < 3) conv.trace[t * 1024 + col + j] = conv.state[t * 1024 + col + j];
    conv.trace[(3 + t) * 1024 + col + j] = raw;
    x[j] = float(flint::sconv::Convolve({sample(t - 3, j), sample(t - 2, j), sample(t - 1, j)}, raw,
                                        w, prep.full));
  }
  float ss = flint::sconv::SumSquares(x);
  float scale = kv ? rsqrtf(__fadd_rn(ss * (1.f / 128.f), 1e-6f)) : flint::sconv::ClipScale(ss);
#pragma unroll
  for (int j = 0; j < 4; ++j) a.v[j] = __float2bfloat16_rn(x[j] * scale);
  static_cast<BfQuad*>(conv.y)[(t * 1024 + col) / 4] = a;
}
template <int K>
int Project(DenseMmaParams p, cudaStream_t s, const FusedSublayerSconvParams* conv = nullptr,
            const FusedQkvPrepParams* prep = nullptr, bool prepared = false) {
  using S = Shape<K>;
  if (p.rows <= 0) return cudaErrorInvalidValue;
  constexpr int threads = kWarps * 32;
  int splits = flint_dense_mma_splits(p.rows, K);
  auto blocks = [&](int width) { return (p.rows * (width / 128) + kWarps - 1) / kWarps; };
  dim3 prepare(blocks(K), S::count);
  if (!prepared) {
    if (p.rows > 32)
      DensePrepare<K, true><<<prepare, threads, 0, s>>>(p);
    else
      DensePrepare<K><<<prepare, threads, 0, s>>>(p);
    if (auto err = cudaGetLastError(); err != cudaSuccess) return err;
  }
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
  if constexpr (K == 2304) {
    if (prep) {
      DenseFinishQkv<<<64, 256, 0, s>>>(p, *prep);
      return cudaGetLastError();
    }
  }
  if constexpr (K == 3072) {
    if (conv) {
      DenseFinishConv<<<S::columns / 128, 256, 0, s>>>(p, *conv);
      return cudaGetLastError();
    }
  }
  if (splits == 1)
    DenseFinish<K, 1><<<blocks(S::columns), threads, 0, s>>>(p);
  else
    DenseFinish<K, flint_dense_mma_splits(8, K)><<<blocks(S::columns), threads, 0, s>>>(p);
  return cudaGetLastError();
}
}  // namespace

int flint_dense_qkvg(DenseMmaParams p, void* stream, const FusedQkvPrepParams* prep) {
  if (prep && (p.rows != 8 || !prep->kv[0].trace || !prep->kv[1].trace))
    return cudaErrorInvalidValue;
  return Project<2304>(p, static_cast<cudaStream_t>(stream), nullptr, prep);
}
int flint_dense_output(DenseMmaParams p, void* stream, const FusedSublayerSconvParams* conv,
                       bool prepared) {
  if ((prepared || conv) && p.rows != 8) return cudaErrorInvalidValue;
  return Project<3072>(p, static_cast<cudaStream_t>(stream), conv, nullptr, prepared);
}
