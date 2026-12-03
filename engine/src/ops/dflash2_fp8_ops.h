#pragma once
#include "dflash2_ops.h"
#include "fp8_matrix.h"

struct DFlash2Fp8StoreLayer {
  Fp8MatrixView k_proj, v_proj;
  const void* k_norm;
  DraftKv cache;
};
struct DFlash2Fp8StoreParams {
  DFlash2Fp8StoreLayer layers[5];
  const void* x;
  int tokens, pos;
  const int32_t *d_pos, *d_count;
  const int32_t *d_accepted_draft, *d_error_code;
};

int flint_dflash2_store_kv_fused_fp8(DFlash2Fp8StoreParams p, void* stream);
int flint_dflash2_qkv_fp8(const void* h, Fp8MatrixView qw, Fp8MatrixView kw, Fp8MatrixView vw,
                          const void* qnorm, const void* knorm, void* q, void* k, DraftKv cache,
                          const int32_t* pos, void* stream);
int flint_dflash2_gate_up_fp8(const void* h, Fp8MatrixView gw, Fp8MatrixView uw, void* gate,
                              void* stream);
int flint_dflash2_conv_post_fp8(const void* input, Fp8MatrixView weight, bool down,
                                const void* base, const void* delta, void* x, float* ss,
                                void* stream);
int flint_dflash2_fc_fp8(const void* taps, Fp8MatrixView weight, void* x, int tokens, void* stream);
int flint_dflash2_store_kv_prefill_fp8(DFlash2Fp8StoreParams p, const void* taps, Fp8MatrixView fc,
                                       const void* norm, void* x, void* stream);
