#pragma once

#include "exl3_ops.h"
#include "moe_ops.h"

typedef struct {
  const ExpertProjection* table;
  const int *tile_expert, *tile_begin, *tile_end, *num_tiles, *source_rows;
  const void* input;
  void* output;
  int k, n;
  float* parts;
} MoeMmaParams;
int flint_moe_mma_layout(MoeMmaParams p, const ExpertProjection* down, const int* grouped_expert,
                         const int* ids, const int* map, const float* weights, void* rotated,
                         int rows, void* stream, bool packed, MoeGroupParams group);

int flint_exl3_moe_prefill(GroupedExl3GemmParams p, bool segmented, void* stream);
