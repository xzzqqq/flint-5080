#pragma once

#include "moe_ops.h"

namespace flint {
// One block of 128 threads, one per expert. Partition token-major slots into expert tiles.
template <bool StoreSlot>
__device__ void BuildMoeGroups(MoeGroupParams p) {
  constexpr int experts = 128, warps = experts / 32;
  __shared__ int counts[experts], cursor[experts];
  int e = threadIdx.x, slots = p.tokens * 8;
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
  for (int row = begin; row < rows; row += p.tile_rows, ++tile) {
    p.tile_expert[tile] = e;
    p.tile_begin[tile] = row;
    p.tile_end[tile] = min(row + p.tile_rows, rows);
  }
  __syncthreads();
  for (int s = e; s < slots; s += experts) {
    int expert = p.ids[s], row = atomicAdd(&cursor[expert], 1);
    p.grouped_expert[row] = expert;
    p.grouped_source[row] = StoreSlot ? s : s / 8;
    p.slot_to_grouped[s] = row;
  }
}
}  // namespace flint
