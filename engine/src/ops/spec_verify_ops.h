#pragma once
#include <stddef.h>

#include "ops/draft_types.h"
#include "ops/spec_tree.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum SpecSampleMode {
  SPEC_SAMPLE_GREEDY,
  SPEC_SAMPLE_STOCHASTIC_FULL,
  SPEC_SAMPLE_STOCHASTIC_FILTERED
} SpecSampleMode;
typedef enum SpecVerifyError {
  SPEC_VERIFY_OK,
  SPEC_VERIFY_INVALID_PARAM,
  SPEC_VERIFY_NO_FINITE_LOGITS,
  SPEC_VERIFY_DRAFT_OUTSIDE_SUPPORT,
  SPEC_VERIFY_INVALID_CANDIDATE,
  SPEC_VERIFY_EMPTY_RESIDUAL,
  SPEC_VERIFY_SKIPPED
} SpecVerifyError;
typedef struct SpecVerifyInput {
  int32_t anchor, pos;
  uint32_t verify_len;
  float temperature, top_p;
  int32_t top_k;
  uint64_t seed;
} SpecVerifyInput;
typedef struct SpecVerifyOutput {
  int32_t accepted_draft_count;
  int32_t tokens[kDraftBlockSize];
  uint64_t next_seed;
  int32_t error_code;
} SpecVerifyOutput;

typedef struct SpecStopConfig {
  int32_t eos_token_id, num_stops;
  int32_t stop_token_ids[16];
  int32_t max_context, stochastic;
} SpecStopConfig;

struct CUgraph_st;
// Add the advance kernel and a conditional child containing the captured round.
int flint_spec_advance_input_cond(struct CUgraph_st* graph, struct CUgraph_st* body,
                                  ForwardDraftSpec* draft, SpecVerifyInput* verify,
                                  SpecVerifyOutput* prev, const SpecStopConfig* stops);
int flint_spec_prepare_verify_ids(const int32_t* anchor, const ForwardDraftResult* draft,
                                  int32_t* ids, int verify_len, void* stream);
// Scratch must be 256-byte aligned. Greedy verification requires no scratch.
size_t flint_spec_verify_scratch_bytes(int verify_len, int vocab, SpecSampleMode mode);
int flint_spec_verify_accept(const ForwardDraftResult* draft, const int32_t* argmax,
                             const float* logits, const SpecVerifyInput* input,
                             SpecVerifyOutput* output, void* scratch, size_t scratch_bytes,
                             int verify_len, int vocab, SpecSampleMode mode, void* stream);
int flint_spec_verify_accept_tree(const ForwardDraftResult* draft, const int32_t* argmax,
                                  const float* logits, const SpecVerifyInput* input,
                                  SpecVerifyOutput* output, const SpecTreeMeta* tree,
                                  SpecAcceptPath* path, void* scratch, size_t scratch_bytes,
                                  int verify_len, int vocab, SpecSampleMode mode, void* stream);
#ifdef __cplusplus
}
#endif
