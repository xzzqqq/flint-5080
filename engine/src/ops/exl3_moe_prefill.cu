#include <cuda_fp16.h>

#include "exl3_fragment.cuh"
#include "exl3_moe_ops.h"

namespace {
constexpr int kWarps = 4;
constexpr int kTile = 16;

template <int K2, int Pack>
__device__ void LoadTrellis(const short* trellis, int kt, int tile, int ntiles,
                            unsigned (&words)[Pack]) {
  const int lane = threadIdx.x % 32;
  constexpr int width = 4 * K2;
  if (lane >= width) return;
  if constexpr (Pack == 1) {
    const auto* src = trellis + (size_t(kt) * ntiles + tile) * 2 * width;
    words[0] = flint::exl3::PackedWord(src, lane);
  } else {
    // [segment, N tile, K vector within segment, lane, Pack words]
    size_t group = (size_t(kt / (3 * Pack)) * ntiles + tile) * 3 + kt / Pack % 3;
    const auto* src = reinterpret_cast<const unsigned*>(trellis) + (group * width + lane) * Pack;
    if constexpr (Pack == 4) {
      auto v = *reinterpret_cast<const uint4*>(src);
      words[0] = v.x;
      words[1] = v.y;
      words[2] = v.z;
      words[3] = v.w;
    } else {
      auto v = *reinterpret_cast<const uint2*>(src);
      words[0] = v.x;
      words[1] = v.y;
    }
  }
}

__device__ float2 BroadcastPair(unsigned fragment, int source) {
  unsigned bits = __shfl_sync(0xffffffff, fragment, source);
  return make_float2(__half2float(__ushort_as_half(bits)),
                     __half2float(__ushort_as_half(bits >> 16)));
}

template <int K2, int Pack>
__device__ void Project(GroupedExl3GemmParams p, const short* trellis, int begin, int count) {
  const int lane = threadIdx.x % 32, tile = blockIdx.x * kWarps + threadIdx.x / 32;
  const int ntiles = p.n / kTile, tiles_per_split = p.k / kTile / FLINT_GROUPED_SMALL_SPLITS;
  const float* input = p.rotated + size_t(begin) * p.k;
  // Four groups of eight lanes. One lane accumulates columns c and c+8 for each of its rows.
  constexpr int row_groups = kTile / 4;
  float2 sums[row_groups] = {};
#pragma unroll 1
  for (int split = 0; split < FLINT_GROUPED_SMALL_SPLITS; ++split) {
    float2 partial[row_groups] = {};
    for (int kt = split * tiles_per_split; kt < (split + 1) * tiles_per_split; kt += Pack) {
      unsigned words[Pack] = {};
      LoadTrellis<K2>(trellis, kt, tile, ntiles, words);
#pragma unroll 1
      for (int t = 0; t < Pack; ++t) {
        unsigned frag[4];
        flint::exl3::DecodeFragment<K2>(words[0], frag);
#pragma unroll
        for (int word = 0; word + 1 < Pack; ++word) words[word] = words[word + 1];
#pragma unroll
        for (int j = 0; j < kTile; j += 4) {
          // Each source lane holds two adjacent K values for both output columns.
          float2 lo[2], hi[2];
#pragma unroll
          for (int pair = 0; pair < 2; ++pair) {
            int source = (lane % 8) * 4 + (j / 2 + pair) % 4;
            lo[pair] = BroadcastPair(frag[j / 8], source);
            hi[pair] = BroadcastPair(frag[2 + j / 8], source);
          }
#pragma unroll
          for (int i = 0; i < row_groups; ++i) {
            // Tail lanes use a valid row so all lanes participate in the shuffles.
            int row = min(4 * i + lane / 8, count - 1);
            float4 x =
                *reinterpret_cast<const float4*>(input + size_t(row) * p.k + (kt + t) * kTile + j);
            auto& acc = partial[i];
            acc.x = fmaf(x.x, lo[0].x, acc.x);
            acc.y = fmaf(x.x, hi[0].x, acc.y);
            acc.x = fmaf(x.y, lo[0].y, acc.x);
            acc.y = fmaf(x.y, hi[0].y, acc.y);
            acc.x = fmaf(x.z, lo[1].x, acc.x);
            acc.y = fmaf(x.z, hi[1].x, acc.y);
            acc.x = fmaf(x.w, lo[1].y, acc.x);
            acc.y = fmaf(x.w, hi[1].y, acc.y);
          }
        }
      }
    }
#pragma unroll
    for (int i = 0; i < row_groups; ++i) {
      sums[i].x += partial[i].x;
      sums[i].y += partial[i].y;
    }
  }
#pragma unroll
  for (int i = 0; i < row_groups; ++i) {
    int row = i * 4 + lane / 8;
    if (row < count) {
      auto* out = p.projected + size_t(begin + row) * p.n + tile * kTile + lane % 8;
      out[0] = sums[i].x;
      out[8] = sums[i].y;
    }
  }
}

template <int Pack>
__global__ void GroupedPrefill(GroupedExl3GemmParams p) {
  const int group = blockIdx.y;
  if (group >= *p.num_tiles) return;
  const int begin = p.tile_begin[group], count = p.tile_end[group] - begin;
  const auto& expert = p.table[p.tile_expert[group]];
  if (abs(expert.k2) == 6)
    Project<6, Pack>(p, expert.trellis, begin, count);
  else
    Project<7, Pack>(p, expert.trellis, begin, count);
}
}  // namespace

int flint_exl3_moe_prefill(GroupedExl3GemmParams p, bool segmented, void* stream) {
  if (p.n != 2304 || (p.k != 2304 && p.k != 1152) || p.splits != 1 || p.max_tiles <= 0 ||
      p.max_rows_per_tile <= 0 || p.max_rows_per_tile > 16)
    return cudaErrorInvalidValue;
  dim3 grid(p.n / (kWarps * kTile), p.max_tiles);
  auto s = static_cast<cudaStream_t>(stream);
  if (!segmented)
    GroupedPrefill<1><<<grid, 32 * kWarps, 0, s>>>(p);
  else if (p.k == 2304)
    GroupedPrefill<4><<<grid, 32 * kWarps, 0, s>>>(p);
  else
    GroupedPrefill<2><<<grid, 32 * kWarps, 0, s>>>(p);
  return cudaGetLastError();
}
