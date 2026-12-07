#pragma once
#include <stdint.h>

#include "op_types.h"
#include "spec_tree.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Static weight [channels,4] is oldest first. Dynamic weight [4,channels]
   and delta [tokens,8,4] are newest first. State [3,channels] is oldest first. */
typedef struct {
  const void *x, *weight, *delta;
  float* state;
  void* y;
  int tokens, channels;
  FlintType input, output;
  /* Optional [3 + tokens, channels], oldest first. With a trace the caller commits state. */
#ifdef __cplusplus
  float* trace = nullptr;
#else
  float* trace;
#endif
} ConvParams;
typedef struct {
  void* q;
  const void* q_scale;
  /* K and V have distinct BF16 input and output planes (8 heads x 128). */
  ConvParams kv[2];
  int position, pos_offset, full;
  const int32_t* d_pos;
  /* Optional FP32 [K/V, split, token, head, tap], rounded to BF16 after summing. */
  const float* delta_parts;
  int delta_splits;
#ifdef __cplusplus
  const SpecTreeMeta* tree = nullptr;
#else
  const SpecTreeMeta* tree;
#endif
} FusedQkvPrepParams;
typedef struct {
  ConvParams conv; /* BF16 projection input. The fused operation writes hidden or partial. */
  void* hidden;
  float* partial;
  void* saved_block; /* Attention boundary saves hidden and starts a new partial. */
  int mlp;
#ifdef __cplusplus
  const SpecTreeMeta* tree = nullptr;
#else
  const SpecTreeMeta* tree;
#endif
} FusedSublayerSconvParams;
int flint_kv_prep_prefill(FusedQkvPrepParams p, void* stream);
int flint_fused_qkv_prep(FusedQkvPrepParams p, void* stream);
int flint_fused_sublayer_sconv(FusedSublayerSconvParams p, void* stream);
int flint_static_sconv(ConvParams p, void* cuda_stream);
int flint_dynamic_sconv(ConvParams p, void* cuda_stream);

#ifdef __cplusplus
}
#endif
