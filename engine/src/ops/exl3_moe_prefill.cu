#include <cuda_fp16.h>

#include "exl3_fragment.cuh"
#include "exl3_moe_ops.h"

namespace {
constexpr int kWarps = 4;
constexpr int kTile = 16;
constexpr int kOutputWidth = 2304;

template <int K2, int Pack>
__device__ void LoadTrellis(const short* trellis, int kt, int tile, int ntiles,
                            unsigned (&words)[Pack], bool segmented) {
  if (!segmented) {
    const int lane = threadIdx.x % 32;
#pragma unroll
    for (int i = 0; i < Pack; ++i) {
      const auto* src = trellis + (size_t(kt + i) * ntiles + tile) * (8 * K2);
      if (lane < 4 * K2) words[i] = flint::exl3::PackedWord<true>(src, lane);
    }
  } else {
    constexpr int groups = flint::exl3::kMoeGroupsPerSegment;
    flint::exl3::LoadSegmentedTrellis<K2, Pack>(trellis, kt / (groups * Pack), tile, ntiles,
                                                kt / Pack % groups, words);
  }
}

__device__ float2 BroadcastPair(unsigned fragment, int source) {
  unsigned bits = __shfl_sync(0xffffffff, fragment, source);
  return make_float2(__half2float(__ushort_as_half(bits)),
                     __half2float(__ushort_as_half(bits >> 16)));
}

template <int Pack, bool Full>
__device__ void Project(GroupedExl3GemmParams p, ExpertProjection expert, int begin, int count,
                        bool segmented) {
  const int lane = threadIdx.x % 32, tile = blockIdx.x * kWarps + threadIdx.x / 32;
  constexpr int k = Pack * flint::exl3::kMoePackChannels;
  constexpr int tiles_per_split = k / kTile / FLINT_GROUPED_SMALL_SPLITS;
  static_assert(tiles_per_split % Pack == 0);
  constexpr int ntiles = kOutputWidth / kTile;
  const float* input = p.rotated + size_t(begin) * k;
  // Four groups of eight lanes. One lane accumulates columns c and c+8 for each of its rows.
  constexpr int row_groups = kTile / 4;
  auto load = [&](int kt, unsigned (&words)[Pack]) {
    if (expert.k2 == 6)
      LoadTrellis<6, Pack>(expert.trellis, kt, tile, ntiles, words, segmented);
    else
      LoadTrellis<7, Pack>(expert.trellis, kt, tile, ntiles, words, segmented);
  };
  float2 sums[row_groups] = {};
#pragma unroll 1
  for (int split = 0; split < FLINT_GROUPED_SMALL_SPLITS; ++split) {
    float2 partial[row_groups] = {};
    const int start = split * tiles_per_split, end = start + tiles_per_split;
    unsigned next[Pack] = {};
    load(start, next);
    for (int kt = start; kt < end; kt += Pack) {
      unsigned words[Pack];
#pragma unroll
      for (int i = 0; i < Pack; ++i) words[i] = next[i];
      if (kt + Pack < end) load(kt + Pack, next);
#pragma unroll 1
      for (int t = 0; t < Pack; ++t) {
        unsigned frag[4];
        if (expert.k2 == 6)
          flint::exl3::DecodeFragment<6>(words[0], frag);
        else
          flint::exl3::DecodeFragment<7>(words[0], frag);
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
            if constexpr (!Full) {
              if (4 * i >= count) break;
            }
            // Clamp unused lanes in the final nonempty group to an in-bounds input row.
            int row = 4 * i + lane / 8;
            if constexpr (!Full) row = min(row, count - 1);
            float4 x = *reinterpret_cast<const float4*>(input + (row * k + (kt + t) * kTile + j));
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
    if (Full || row < count) {
      auto* out = p.projected + size_t(begin + row) * kOutputWidth + tile * kTile + lane % 8;
      out[0] = sums[i].x;
      out[8] = sums[i].y;
    }
  }
}

template <int Pack>
__global__ void __launch_bounds__(32 * kWarps, 7)
    GroupedPrefill(GroupedExl3GemmParams p, bool segmented) {
  const int group = blockIdx.y;
  if (group >= *p.num_tiles) return;
  const int begin = p.tile_begin[group], count = p.tile_end[group] - begin;
  const auto& expert = p.table[p.tile_expert[group]];
  if (count == kTile)
    Project<Pack, true>(p, expert, begin, kTile, segmented);
  else
    Project<Pack, false>(p, expert, begin, count, segmented);
}
}  // namespace

int flint_exl3_moe_prefill(GroupedExl3GemmParams p, bool segmented, void* stream) {
  if (p.n != kOutputWidth || (p.k != 2304 && p.k != 1152) || p.splits != 1 || p.max_tiles <= 0 ||
      p.max_rows_per_tile <= 0 || p.max_rows_per_tile > 16)
    return cudaErrorInvalidValue;
  dim3 grid(p.n / (kWarps * kTile), p.max_tiles);
  auto s = static_cast<cudaStream_t>(stream);
  if (p.k == 2304)
    GroupedPrefill<4><<<grid, 32 * kWarps, 0, s>>>(p, segmented);
  else
    GroupedPrefill<2><<<grid, 32 * kWarps, 0, s>>>(p, segmented);
  return cudaGetLastError();
}
