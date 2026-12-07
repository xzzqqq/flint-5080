#pragma once

#include "exl3_ops.h"
#include "moe_ops.h"

inline constexpr int kMoePrefillFragmentRows = 8;
inline constexpr int kMoeMmaPrefillRows = 96;
// Narrow batches rarely route enough rows to one expert to reuse its decoded weights.
inline constexpr int flint_moe_mma_tile_rows(int tokens) {
  return tokens <= 32 ? 4 : kMoeMmaPrefillRows;
}

// Measured in full-width FP16 rows. The narrow layout has a residual plane.
inline constexpr int flint_moe_fragment_rows(int routed_rows, int experts, int tile_rows) {
  return tile_rows == 4 ? 2 * routed_rows : routed_rows + experts * kMoePrefillFragmentRows;
}

typedef struct {
  const ExpertProjection* table;
  const int *tile_expert, *tile_begin, *tile_end, *num_tiles, *source_rows;
  const void* input;
  void* output;
  int k, n;
  // Wide Gate/Up writes FP16 Down fragments and wide Down writes grouped BF16 output.
  // Narrow projections use FP32 partials.
  float* projected;
} MoeMmaParams;
int flint_moe_mma_layout(MoeMmaParams p, const ExpertProjection* down, const float* weights,
                         void* rotated, MoeGroupParams group, void* stream,
                         const MoeConvParams* conv = nullptr, bool fp8_prefill = false);

int flint_exl3_moe_prefill(GroupedExl3GemmParams p, bool segmented, void* stream);
