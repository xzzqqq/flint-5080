#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "dflash2_ops.h"
#include "fp8_matrix.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct Q4MatrixView {
  const void* data;  // [n / 16][k / 64][32] MMA-swizzled 4-bit NF4 (Gaussian Lloyd-Max) weights
  const uint32_t* scale;  // [n / 16][k / 64][8] uint4 (4x bf16x2) per-(row, 16-block) ALS scales
  int32_t n, k;
} Q4MatrixView;

typedef struct DFlash2Q4LayerStore {
  Q4MatrixView k_proj, v_proj;
  const void* k_norm;
  DraftKv cache;
} DFlash2Q4LayerStore;

typedef struct DFlash2Q4StoreParams {
  const void* x;
  int tokens, pos;
  const int32_t *d_pos, *d_count, *d_accepted_draft, *d_error_code;
  DFlash2Q4LayerStore layers[5];
} DFlash2Q4StoreParams;

size_t flint_q4_data_bytes(int n, int k);
size_t flint_q4_scale_bytes(int n, int k);
int flint_q4_build_from_fp8(Fp8MatrixView src, void* data_out, void* scale_out, void* stream);

int flint_dflash2_store_kv_fused_q4(DFlash2Q4StoreParams params, void* stream);
int flint_dflash2_qkv_q4(const void* h, Q4MatrixView qw, Q4MatrixView kw, Q4MatrixView vw,
                         const void* qnorm, const void* knorm, void* q, void* k, DraftKv cache,
                         const int32_t* pos, void* stream);
int flint_dflash2_gate_up_q4(const void* h, Q4MatrixView gw, Q4MatrixView uw, void* gate,
                             void* stream);
int flint_dflash2_conv_post_q4(const void* input, Q4MatrixView weight, bool down, const void* base,
                               const void* delta, void* x, float* ss, void* stream);
int flint_dflash2_fc_q4(const void* taps, Q4MatrixView weight, void* x, int tokens, void* stream);
int flint_dflash2_store_kv_prefill_q4(DFlash2Q4StoreParams params, const void* taps,
                                      Q4MatrixView fc, const void* norm, void* x, void* stream);

int flint_dflash2_qkv_q4_c2(const void* h0, const void* h1, Q4MatrixView qw, Q4MatrixView kw,
                            Q4MatrixView vw, const void* qnorm, const void* knorm, void* q0,
                            void* q1, void* k0, void* k1, DraftKv cache0, DraftKv cache1,
                            const int32_t* pos0, const int32_t* pos1, void* stream);
int flint_dflash2_gate_up_q4_c2(const void* h0, const void* h1, Q4MatrixView gw, Q4MatrixView uw,
                                void* gate0, void* gate1, void* stream);
int flint_dflash2_conv_post_q4_c2(const void* in0, const void* in1, Q4MatrixView weight, bool down,
                                  const void* base, const void* delta0, const void* delta1,
                                  void* x0, void* x1, float* ss0, float* ss1, void* stream);

#ifdef __cplusplus
}
#endif
