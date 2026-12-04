#pragma once

#include "exl3_ops.h"
#include "moe_ops.h"

inline constexpr int kMoeMmaPrefillRows = 24;
// Narrow batches rarely route enough rows to one expert to reuse its decoded weights.
inline constexpr int flint_moe_mma_tile_rows(int tokens) {
  return tokens <= 32 ? 4 : kMoeMmaPrefillRows;
}

typedef struct {
  const ExpertProjection* table;
  const int *tile_expert, *tile_begin, *tile_end, *num_tiles, *source_rows;
  const void* input;
  void* output;
  int k, n;
  float* projected;
} MoeMmaParams;
int flint_moe_mma_layout(MoeMmaParams p, const ExpertProjection* down, const float* weights,
                         void* rotated, MoeGroupParams group, void* stream,
                         const MoeConvParams* conv = nullptr);

int flint_exl3_moe_prefill(GroupedExl3GemmParams p, bool segmented, void* stream);
