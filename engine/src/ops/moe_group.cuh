#pragma once

#include "moe_ops.h"

namespace flint {
// One block of 128 threads, one per expert. Partition token-major slots into expert tiles.
template <bool StoreSlot, bool OrderByCost = false, int FragmentRows = 0>
__device__ void BuildMoeGroups(MoeGroupParams p) {
  constexpr int experts = 128, warps = experts / 32;
  __shared__ int counts[experts], cursor[experts];
  int e = threadIdx.x, slots = p.tokens * 8;
  __shared__ int bucket_size[4];
  if constexpr (OrderByCost)
    if (e < 4) bucket_size[e] = 0;
  counts[e] = 0;
  __syncthreads();
  for (int s = e; s < slots; s += experts) atomicAdd(&counts[p.ids[s]], 1);
  __syncthreads();
  __shared__ int row_sums[warps], tile_sums[warps];
  int lane = e % 32, warp = e / 32;
  int rows = counts[e], tiles = (counts[e] + p.tile_rows - 1) / p.tile_rows;
  int tile_count = tiles;
#pragma unroll
  for (int off = 1; off < 32; off *= 2) {
    int r = __shfl_up_sync(0xffffffff, rows, off);
    int b = __shfl_up_sync(0xffffffff, tiles, off);
    if (lane >= off) {
      rows += r;
      tiles += b;
    }
  }
  if (lane == 31) {
    row_sums[warp] = rows;
    tile_sums[warp] = tiles;
  }
  __syncthreads();
#pragma unroll
  for (int w = 0; w < warps - 1; ++w)
    if (w < warp) {
      rows += row_sums[w];
      tiles += tile_sums[w];
    }
  const int begin = rows - counts[e];
  cursor[e] = begin;
  if (e == experts - 1) *p.num_tiles = tiles;
  int tile = tiles - tile_count;
  if constexpr (OrderByCost) {
    // Schedule double-tile experts first, with the wider bit rate first in each band.
    int bucket = 2 * (counts[e] <= 4) + !(e & 1);
    int rank = tile_count ? atomicAdd(&bucket_size[bucket], tile_count) : 0;
    __syncthreads();
    tile = rank;
    for (int i = 0; i < bucket; ++i) tile += bucket_size[i];
  }
  for (int row = begin; row < rows; row += p.tile_rows, ++tile) {
    p.tile_expert[tile] = e;
    p.tile_begin[tile] = row;
    p.tile_end[tile] = min(row + p.tile_rows, rows);
  }
  // Wide prefill reuses the dead count array for each expert's fragment offset.
  if constexpr (FragmentRows) counts[e] = e * FragmentRows + ((-begin) & (FragmentRows - 1));
  __syncthreads();
  for (int s = e; s < slots; s += experts) {
    int expert = p.ids[s], row = atomicAdd(&cursor[expert], 1);
    p.grouped_expert[row] = expert;
    if constexpr (FragmentRows)
      p.grouped_source[row] = row + counts[expert];
    else
      p.grouped_source[row] = StoreSlot ? s : s / 8;
    p.slot_to_grouped[s] = row;
  }
}

// Each CTA owns a contiguous block of routing slots and a private histogram.
constexpr int kPrefillGroupThreads = 256;
__global__ static void HistogramPrefill(MoeGroupParams p, int* hist) {
  __shared__ int counts[128];
  int lane = threadIdx.x, slot = blockIdx.x * blockDim.x + lane;
  if (lane < 128) counts[lane] = 0;
  __syncthreads();
  if (slot < p.tokens * 8) atomicAdd(&counts[p.ids[slot]], 1);
  __syncthreads();
  if (lane < 128) hist[blockIdx.x * 128 + lane] = counts[lane];
}

template <int FragmentRows>
__global__ void BuildPrefillTiles(MoeGroupParams p, int blocks, int* hist, int* padding) {
  int e = threadIdx.x, count = 0;
  for (int b = 0; b < blocks; ++b) {
    int& value = hist[b * 128 + e];
    int n = value;
    value = count;
    count += n;
  }
  __shared__ int row_ends[128], tile_ends[128];
  int tiles = (count + p.tile_rows - 1) / p.tile_rows;
  row_ends[e] = count;
  tile_ends[e] = tiles;
  for (int d = 1; d < 128; d *= 2) {
    __syncthreads();
    int r = e >= d ? row_ends[e - d] : 0;
    int t = e >= d ? tile_ends[e - d] : 0;
    __syncthreads();
    row_ends[e] += r;
    tile_ends[e] += t;
  }
  int begin = row_ends[e] - count, tile = tile_ends[e] - tiles;
  if (e == 127) *p.num_tiles = tile_ends[e];
  // Place multi-tile experts first, then prefer 3.5-bit experts within each band.
  __shared__ int bucket_tiles[4];
  if (e < 4) bucket_tiles[e] = 0;
  __syncthreads();
  int bucket = 2 * (tiles <= 1) + ((e & 1) == 0);
  tile = atomicAdd(&bucket_tiles[bucket], tiles);
  __syncthreads();
  for (int b = 0; b < bucket; ++b) tile += bucket_tiles[b];
  padding[e] = e * FragmentRows + ((-begin) & (FragmentRows - 1));
  for (int b = 0; b < blocks; ++b) hist[b * 128 + e] += begin;
  for (int row = begin; row < begin + count; row += p.tile_rows, ++tile) {
    p.tile_expert[tile] = e;
    p.tile_begin[tile] = row;
    p.tile_end[tile] = min(row + p.tile_rows, begin + count);
  }
}

__global__ static void ScatterPrefill(MoeGroupParams p, const int* hist, const int* padding,
                                      int* grouped_token) {
  __shared__ int cursor[128];
  int lane = threadIdx.x, slot = blockIdx.x * blockDim.x + lane;
  if (lane < 128) cursor[lane] = hist[blockIdx.x * 128 + lane];
  __syncthreads();
  if (slot >= p.tokens * 8) return;
  int e = p.ids[slot], row = atomicAdd(&cursor[e], 1);
  p.grouped_expert[row] = e;
  p.grouped_source[row] = row + padding[e];
  p.slot_to_grouped[slot] = row;
  grouped_token[row] = slot / 8;
}
}  // namespace flint
