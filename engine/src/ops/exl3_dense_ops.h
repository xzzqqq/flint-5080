#pragma once

#include "sconv_ops.h"

struct DenseProjection {
  const short* trellis;
  const void *suh, *svh, *input;
  void* output;
};

struct DenseMmaParams {
  DenseProjection matrix[4];
  const void* gate;
  const short* output_trellis;
  void* fragments;
  float* partials;
  int rows;
};

inline constexpr int flint_dense_mma_splits(int rows, int k) {
  return rows <= 32 ? (k == 2304 ? 3 : 12) : 1;
}

int flint_dense_qkvg(DenseMmaParams p, void* stream, const FusedQkvPrepParams* prep = nullptr);
int flint_dense_output(DenseMmaParams p, void* stream,
                       const FusedSublayerSconvParams* conv = nullptr, bool prepared = false);
