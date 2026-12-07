#pragma once
#include <stddef.h>
#include <stdint.h>

#include "spec_tree.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
  const float *x, *msg, *inv_rms_x, *inv_rms_msg;
  const void *down_weight, *forget_weight, *gain_weight, *norm_weight;
  void* y_bf16;
} SmallMessageGate;
typedef struct {
  SmallMessageGate gates[3];
  int num_gates, tokens;
} MessageGateFusedParams;
size_t flint_message_gate_scratch_bytes(int gates, int tokens);
int flint_message_gate_fused(MessageGateFusedParams p, void* scratch, void* stream);

typedef struct {
  const void *q, *wr_du, *sink_proj, *clip_scale, *rel_logits_proj;
  void *bias, *sink;
  int tokens, full, position, pos_offset;
  const int32_t* d_pos;
#ifdef __cplusplus
  const SpecTreeMeta* tree = nullptr;
#else
  const SpecTreeMeta* tree;
#endif
} AttnRelSinkParams;
size_t flint_attn_rel_sink_scratch_bytes(int tokens);
int flint_attn_rel_sink_fused(AttnRelSinkParams p, void* scratch, void* stream);

enum { FLINT_KV_WEIGHT_SPLITS = 18 };
int flint_kv_weight_splits(int tokens);
typedef struct {
  const void *input[2], *weight[2];
  float* delta_parts; /* [2, flint_kv_weight_splits(tokens), tokens, 32] */
  int tokens;
} KvWeightProjParams;
int flint_kv_weight_proj_fused(KvWeightProjParams p, void* stream);

#ifdef __cplusplus
}
#endif
