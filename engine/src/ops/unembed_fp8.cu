#include "fp8_w8a16.cuh"
#include "unembed_fp8_ops.h"

namespace {
using namespace flint::fp8;
constexpr int Width = 2304, Warps = 8;

// Each warp owns all K blocks for 16 vocabulary rows. MMA accumulator pairs
// span adjacent tokens of one channel. Only the final stores need tail masks.
template <int Block>
__global__ void Unembed(const B* hidden, Fp8MatrixView w, B* logits, int rows, int vocab) {
  int tile = blockIdx.x * Warps + threadIdx.x / 32;
  if (16 * tile >= vocab) return;
  int first = 8 * blockIdx.y, lane = threadIdx.x % 32;
  constexpr int BlocksPerRow = Width / Block, Panels = Block / 64;
  int channel = tile * 16 + lane / 4;
  auto* weights = w.data + channel * Width + 16 * (lane % 4);
  auto* scale = w.scale + channel * BlocksPerRow;
  auto* x = hidden + (first + min(int(lane / 4), rows - first - 1)) * Width + 16 * (lane % 4);
  WeightPanel current[Panels];
#pragma unroll
  for (int p = 0; p < Panels; ++p) current[p] = LoadPanel<Width, true>(weights + 64 * p);
  Acc acc{};
  // Issue the next block's streaming loads before the current block's MMAs.
#pragma unroll 1
  for (int i = 0; i < BlocksPerRow; ++i) {
    WeightPanel next[Panels]{};
    if (i + 1 < BlocksPerRow) {
#pragma unroll
      for (int p = 0; p < Panels; ++p)
        next[p] = LoadPanel<Width, true>(weights + (i + 1) * Block + 64 * p);
    }
    Acc blk{};
#pragma unroll
    for (int p = 0; p < Panels; ++p) {
      Panel(blk, current[p], x + i * Block + 64 * p);
      current[p] = next[p];
    }
    const float s0 = scale[i], s1 = scale[8 * BlocksPerRow + i];
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = fmaf(blk[j], j < 2 ? s0 : s1, acc[j]);
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    int col = 16 * tile + lane / 4 + 8 * (j / 2);
    int row = first + 2 * (lane % 4) + j % 2;
    if (row < rows && col < vocab) logits[row * vocab + col] = B(acc[j]);
  }
}
}  // namespace

int flint_unembed_fp8(const void* hidden_bf16, Fp8MatrixView weight, void* logits_bf16, int rows,
                      int vocab, void* stream) {
  if (!hidden_bf16 || !logits_bf16 || !weight.data || !weight.scale || weight.k != Width ||
      rows < 1 || rows > 32 || vocab < 1 || (uint64_t(vocab) + 15) / 16 * 16 > weight.n)
    return cudaErrorInvalidValue;
  dim3 grid((vocab - 1) / (16 * Warps) + 1, (rows + 7) / 8);
  auto x = static_cast<const B*>(hidden_bf16);
  auto y = static_cast<B*>(logits_bf16);
  auto s = static_cast<cudaStream_t>(stream);
  if (weight.block_k == 128)
    Unembed<128><<<grid, 32 * Warps, 0, s>>>(x, weight, y, rows, vocab);
  else if (weight.block_k == 64)
    Unembed<64><<<grid, 32 * Warps, 0, s>>>(x, weight, y, rows, vocab);
  else
    return cudaErrorInvalidValue;
  return cudaGetLastError();
}
