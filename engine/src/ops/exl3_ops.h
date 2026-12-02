#pragma once
#include <stdint.h>

#include "op_types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* EXL3 trellis is [k/16,n/16,8*k2] I16; inner, suh and svh are F16. */
typedef struct {
  const short* trellis;
  void* inner;
  int k, n, k2;
} DecodeParams;
typedef struct {
  const void *x, *scale;
  void* y;
  int rows, width;
  FlintType input, output;
} WhtParams;
typedef struct {
  const void* x;
  void* y;
  int count;
  FlintType input, output;
} CastParams;
typedef struct {
  const short* trellis;
  const void *suh, *svh;
  int k2; /* Twice the expert bitrate (6 or 7). */
  uint8_t trellis_segmented;
} ExpertProjection;
typedef struct {
  const ExpertProjection* table;
  const int* ids;
} ExpertSelection;
/* projected is FP32 [rows, splits, n], with contiguous K tiles per split. */
typedef struct {
  const short* trellis;
  const float* rotated;
  float* projected;
  int rows, k, n, k2, splits;
  int match_batched_reductions;
  int trellis_segmented;
} DenseExl3Params;
enum { FLINT_GROUPED_SMALL_SPLITS = 4 };
typedef struct {
  const ExpertProjection* table;
  const int *tile_expert, *tile_begin, *tile_end, *num_tiles;
  const float* rotated;
  float* projected;
  int max_tiles;
  int k, n, max_rows_per_tile, splits;
} GroupedExl3GemmParams;

int flint_exl3_dense_splits(int rows, int k);
int flint_exl3_dense_matmul(DenseExl3Params p, void* stream);
int flint_wht128_scale_out_split(WhtParams p, int splits, void* stream);
int flint_exl3_grouped_gemm(GroupedExl3GemmParams p, void* stream);
int flint_exl3_grouped_gemm_tile_rows(void);
int flint_exl3_grouped_rotate(ExpertSelection experts, WhtParams p, int input, const int* row_map,
                              int splits, void* stream);
int flint_exl3_indexed_gemv(ExpertSelection experts, const float* rotated, float* partial, int k,
                            int n, void* stream);
int flint_exl3_indexed_rotate(ExpertSelection expert, WhtParams p, int input, int broadcast,
                              void* stream);
int flint_exl3_decode_inner_f16(DecodeParams p, void* cuda_stream);
int flint_wht128_scale_in(WhtParams p, void* cuda_stream);
int flint_wht128_scale_out(WhtParams p, void* cuda_stream);
int flint_cast(CastParams p, void* cuda_stream);
int flint_exl3_indexed_gemv_k_splits(void);

#ifdef __cplusplus
}
#endif
