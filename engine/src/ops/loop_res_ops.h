#pragma once
#include <stddef.h>

#include "op_types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* blocks: contiguous [num_blocks,tokens,width]; partial: [tokens,width]. */
typedef struct {
  const void *blocks, *partial;
  const float* query;
  float* y;
  int num_blocks, tokens, width, queries;
  FlintType block_type, partial_type;
} ResidualParams;
typedef struct {
  const float *x, *message;
  void* y;
  int tokens, width;
} PrepParams;
typedef struct {
  const float *x, *message, *forget, *gain;
  float* y;
  int count;
} MixParams;
typedef struct {
  const float *qm, *kv;
  float* y;
  int layer, width;
} MergeParams;
/* y: [tokens,queries,width], or [queries,tokens,width] when query_major is set. */
int flint_block_residual_fused(ResidualParams p, int query_major, void* stream);
/* Production residuals use query-major rows. A null base.query selects the
   cross-pass tables. normalized and base.y select mutually exclusive outputs. */
typedef struct {
  ResidualParams base;
  const float *qm, *kv;
  int cross_pass_layer;
  const void* norm_weights[3];
  void* normalized;
  float* inv_rms_out; /* FP32 [queries,tokens], required with base.y. */
} FastResidualParams;
typedef struct {
  void* rows;
  float* weights; /* [query, token, 2] for the cross-pass states; null for gate LHS. */
  int copies;
} GatePrepOutput;
int flint_residual_gate_prefill(FastResidualParams p, GatePrepOutput gate, void* stream);
size_t flint_block_residual_scratch_bytes(int tokens);
int flint_block_residual_fast(FastResidualParams p, void* scratch, void* stream);
int flint_residual_norm_states(ResidualParams p, float* states, void* stream);
int flint_residual_softmax(float* scores, int rows, int states, float scale, void* stream);
int flint_message_gate_prep(PrepParams p, void* cuda_stream);
int flint_message_gate_prep_with_inv(PrepParams p, const float* x_inv, const float* msg_inv,
                                     void* cuda_stream);
int flint_message_gate_mix(MixParams p, void* cuda_stream);
int flint_prefill_ctl_up_mix(const void* z, const void* forget, const void* gain, const float* x,
                             const void* block, const void* hidden, const float* weights,
                             float* mix, const void* norm, void* out, int tokens, void* stream);
int flint_message_gate_mix_norm(MixParams p, const void* norm_weight, void* norm_out, int tokens,
                                int width, void* cuda_stream);
int flint_merge_cross_pass_queries(MergeParams p, void* cuda_stream);

#ifdef __cplusplus
}
#endif
