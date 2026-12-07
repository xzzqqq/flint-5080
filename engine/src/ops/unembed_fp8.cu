#include "fp8_w8a16.cuh"
#include "unembed_fp8_ops.h"

namespace {
using namespace flint::fp8;
constexpr int Width = 2304, Warps = 8;

// Each warp owns all K blocks for 16 vocabulary rows. MMA accumulator pairs
// span adjacent tokens of one channel. Only the final stores need tail masks.
template <int Block, int Groups = 1>
__global__ void Unembed(const B* hidden, Fp8MatrixView w, B* logits, int rows, int vocab) {
  static_assert(Groups == 1 || Groups == 2);
  int tile = blockIdx.x * Warps + threadIdx.x / 32;
  if (16 * tile >= vocab) return;
  int first = 8 * Groups * blockIdx.y, lane = threadIdx.x % 32;
  constexpr int BlocksPerRow = Width / Block, Panels = Block / 64;
  int channel = tile * 16 + lane / 4;
  auto* weights = w.data + channel * Width + 16 * (lane % 4);
  auto* scale = w.scale + channel * BlocksPerRow;
  auto* x0 = hidden + min(first + int(lane / 4), rows - 1) * Width + 16 * (lane % 4);
  const B* x1 = nullptr;
  if constexpr (Groups == 2)
    x1 = hidden + min(first + 8 + int(lane / 4), rows - 1) * Width + 16 * (lane % 4);
  WeightPanel current[Panels];
#pragma unroll
  for (int p = 0; p < Panels; ++p) current[p] = LoadPanel<Width, true>(weights + 64 * p);
  Acc acc0{}, acc1{};
  // Issue the next block's streaming loads before the current block's MMAs.
#pragma unroll 1
  for (int i = 0; i < BlocksPerRow; ++i) {
    WeightPanel next[Panels]{};
    if (i + 1 < BlocksPerRow) {
#pragma unroll
      for (int p = 0; p < Panels; ++p)
        next[p] = LoadPanel<Width, true>(weights + (i + 1) * Block + 64 * p);
    }
    Acc blk0{}, blk1{};
#pragma unroll
    for (int p = 0; p < Panels; ++p) {
      if constexpr (Groups == 2)
        PanelPair(blk0, blk1, current[p], x0 + i * Block + 64 * p, x1 + i * Block + 64 * p);
      else
        Panel(blk0, current[p], x0 + i * Block + 64 * p);
      current[p] = next[p];
    }
    const float s0 = scale[i], s1 = scale[8 * BlocksPerRow + i];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float s = j < 2 ? s0 : s1;
      acc0[j] = fmaf(blk0[j], s, acc0[j]);
      if constexpr (Groups == 2) acc1[j] = fmaf(blk1[j], s, acc1[j]);
    }
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    int col = 16 * tile + lane / 4 + 8 * (j / 2);
    int row0 = first + 2 * (lane % 4) + j % 2;
    if (row0 < rows && col < vocab) logits[row0 * vocab + col] = B(acc0[j]);
    if constexpr (Groups == 2) {
      int row1 = first + 8 + 2 * (lane % 4) + j % 2;
      if (row1 < rows && col < vocab) logits[row1 * vocab + col] = B(acc1[j]);
    }
  }
}
}  // namespace

int flint_unembed_fp8(const void* hidden_bf16, Fp8MatrixView weight, void* logits_bf16, int rows,
                      int vocab, void* stream) {
  if (!hidden_bf16 || !logits_bf16 || !weight.data || !weight.scale || weight.k != Width ||
      rows < 1 || rows > 32 || vocab < 1 || (uint64_t(vocab) + 15) / 16 * 16 > weight.n)
    return cudaErrorInvalidValue;
  auto x = static_cast<const B*>(hidden_bf16);
  auto y = static_cast<B*>(logits_bf16);
  auto s = static_cast<cudaStream_t>(stream);
  const int tiles = (vocab - 1) / (16 * Warps) + 1;
  if (rows > 8) {
    dim3 grid(tiles, (rows + 15) / 16);
    if (weight.block_k == 128)
      Unembed<128, 2><<<grid, 32 * Warps, 0, s>>>(x, weight, y, rows, vocab);
    else if (weight.block_k == 64)
      Unembed<64, 2><<<grid, 32 * Warps, 0, s>>>(x, weight, y, rows, vocab);
    else
      return cudaErrorInvalidValue;
  } else {
    dim3 grid(tiles, (rows + 7) / 8);
    if (weight.block_k == 128)
      Unembed<128, 1><<<grid, 32 * Warps, 0, s>>>(x, weight, y, rows, vocab);
    else if (weight.block_k == 64)
      Unembed<64, 1><<<grid, 32 * Warps, 0, s>>>(x, weight, y, rows, vocab);
    else
      return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}
