#pragma once
#include <stdint.h>

#include "spec_tree.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
  const void *gate, *suh;
  void* fragments;
} DenseAttentionInput;
typedef struct {
  const void *x, *scale;
  void* y;
  int tokens, position, log_scale;
  const int32_t* d_pos;
  int pos_offset;  // Chunk offset when d_pos supplies the request position.
} ClipParams;
/* Caller selects one visit's cache planes. For ring writes, only the last capacity slots survive.
 */
typedef struct {
  const void *k, *v;
  void *cache_k, *cache_v;
  int tokens, position, capacity, sliding;
  const int32_t* d_pos;
  int pos_offset;  // Chunk offset when d_pos supplies the request position.
} CacheParams;
/* Target Full KV only. Data and scale planes start on 256-byte boundaries.
 * With d_pos, the caller ensures [*d_pos + pos_offset, *d_pos + pos_offset + tokens)
 * is in bounds. Write that interval before attention on the same stream. */
typedef struct {
  const void *k, *v;
  void *cache_k, *cache_v, *scale_k, *scale_v;
  int tokens, position, capacity;
  const int32_t* d_pos;
  int pos_offset;
} Nvfp4CacheParams;
/* The four packed planes are [time block][KV head][64 tokens][bytes per head].
 * NVFP4 partial storage uses flint_attention_nvfp4_splits(tokens, capacity) splits.
 * A single split writes directly to y and accepts a null scores pointer. */
typedef struct {
  const void *q, *cache_k, *cache_v, *scale_k, *scale_v, *rel, *sink;
  void* y;
  float* scores;
  int tokens, position, capacity;
  const int32_t* d_pos;
  int pos_offset;
  int match_batched_reductions;  // Use the verify reduction for diagnostic single-row decode.
#ifdef __cplusplus
  const SpecTreeMeta* tree = nullptr;
#else
  const SpecTreeMeta* tree;
#endif
} Nvfp4AttentionParams;

int flint_kv_cache_write_nvfp4(Nvfp4CacheParams p, void* cuda_stream);
/* Expand a block-aligned plane prefix into token-major BF16 rows. */
int flint_kv_cache_dequant_nvfp4(const void* cache, const void* scale, void* out_bf16, int tokens,
                                 void* cuda_stream);
/* Use capacity for a device-supplied position, or position+tokens for fixed prefill. */
int flint_attention_nvfp4_splits(int tokens, int capacity);
int flint_attention_verify_nvfp4_prepared(Nvfp4AttentionParams p, DenseAttentionInput dst,
                                          void* stream);
int flint_attention_forward_nvfp4(Nvfp4AttentionParams p, void* cuda_stream);

/* Split scratch: splits * tokens * 24 * FLINT_ATTENTION_PARTIAL floats.
 * Direct output and callers using only the prewritten cache need no scratch. */
enum { FLINT_ATTENTION_PARTIAL = 130 };
typedef struct {
  const void *q, *cache_k, *cache_v, *rel, *sink;
  void* y;
  float* scores;
  int tokens, position, capacity, sliding;
  const int32_t* d_pos;
#ifdef __cplusplus
  const void *k_new = nullptr, *v_new = nullptr;
#else
  const void *k_new, *v_new;
#endif
  int pos_offset;
  int match_batched_reductions;  // Keep the same target reduction across verify widths.
#ifdef __cplusplus
  const SpecTreeMeta* tree = nullptr;
#else
  const SpecTreeMeta* tree;
#endif
} AttentionParams;
typedef struct {
  const void *x, *gate;
  void* y;
  int count;
} GateMulParams;
int flint_prefill_relative(AttentionParams p, const void* table, const void* scale, void* stream);
int flint_nvfp4_prefill_relative(Nvfp4AttentionParams p, const void* table, const void* scale,
                                 void* stream);
int flint_q_norm_clip(ClipParams p, void* cuda_stream);
int flint_k_l2_clip(ClipParams p, void* cuda_stream);
int flint_rel_norm_clip(ClipParams p, void* cuda_stream);
int flint_kv_cache_write(CacheParams p, void* cuda_stream);
int flint_attention_splits(int capacity);
int flint_target_attention_splits(int capacity, int tokens, int sliding,
                                  int match_batched_reductions);
int flint_bidirectional_attention(AttentionParams p, int first, int splits, void* cuda_stream);
int flint_swa_verify_partials(AttentionParams p, int splits, void* stream);
int flint_swa_verify_combine(AttentionParams p, int splits, DenseAttentionInput dst, void* stream);
int flint_attention_forward(AttentionParams p, void* cuda_stream);
int flint_gated_mul_sigmoid(GateMulParams p, void* cuda_stream);

#ifdef __cplusplus
}
#endif
