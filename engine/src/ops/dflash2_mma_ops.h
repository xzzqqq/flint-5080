#pragma once
#include "dflash2_ops.h"

struct DFlash2StoreLayer {
  const void *k_proj, *v_proj, *k_norm;
  DraftKv cache;
};
struct DFlash2StoreParams {
  DFlash2StoreLayer layers[5];
  const void* x;
  int tokens, pos;
  const int32_t *d_pos, *d_count;
  const int32_t *d_accepted_draft, *d_error_code;
};

int flint_dflash2_store_kv_fused(DFlash2StoreParams params, void* stream);
int flint_dflash2_conv_pre(const void* h, const void* weight, const void* base, void* delta,
                           void* filtered, void* stream);
int flint_dflash2_conv_pre_norm(const void* norm, const float* ss, const void* h,
                                const void* weight, const void* base, void* delta, void* filtered,
                                void* stream);
int flint_dflash2_qkv(const void* h, const void* qw, const void* kw, const void* vw,
                      const void* qnorm, const void* knorm, void* q, void* k, DraftKv cache,
                      const int32_t* pos, void* stream);
int flint_dflash2_gate_up(const void* h, const void* gw, const void* uw, void* gate, void* stream);
int flint_dflash2_conv_post(const void* input, const void* weight, bool down, const void* base,
                            const void* delta, void* x, float* ss, void* stream);
int flint_dflash2_apply_norm(const void* x, const void* norm, const float* ss, void* h,
                             void* stream);
int flint_dflash2_fc(const void* taps, const void* weight, void* x, int tokens, void* stream);
