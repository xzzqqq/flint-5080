#pragma once
#include <stddef.h>
#include <stdint.h>

#include "dflash2_ops.h"
#include "fp8_matrix.h"
#include "spec_tree.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct UnembedQ2View {
  const void* data;       // [n / 16][k / 128][32] MMA-swizzled 2-bit Lloyd-Max weights
  const uint32_t* scale;  // [n / 16][k / 128][8] packed bf16x2 per-(row, 128-block) RMS scales
  int32_t n, k;
} UnembedQ2View;

size_t flint_unembed_q2_data_bytes(int n, int k);
size_t flint_unembed_q2_scale_bytes(int n, int k);
size_t flint_unembed_q2_scratch_bytes(int vocab);

int flint_unembed_q2_build_from_fp8(Fp8MatrixView src, void* data_out, void* scale_out,
                                    void* stream);

int flint_dflash2_unembed_q2_rerank(const void* hidden_bf16, UnembedQ2View q2, Fp8MatrixView fp8,
                                    int vocab, void* coarse_scratch, ForwardDraftResult* result,
                                    float* unary, void* stream);

int flint_dflash2_unembed_q2_rerank_c2(const void* hidden0_bf16, const void* hidden1_bf16,
                                       UnembedQ2View q2, Fp8MatrixView fp8, int vocab,
                                       void* coarse_scratch, ForwardDraftResult* result0,
                                       ForwardDraftResult* result1, float* unary0, float* unary1,
                                       void* stream);

#ifdef __cplusplus
}
#endif
