#pragma once
#include "loader/model_views.h"
#include "ops/exl3_ops.h"
#include "ops/gemm_cublas.h"
#include "ops/loop_res_ops.h"
#include "ops/moe_ops.h"
#include "ops/sconv_ops.h"
#include "ops/spec_tree.h"
namespace flint {
// FP32 accumulation and output for C = A @ B^T.
void RunFp32Linear(const Gemm&, ScratchArenaView, const void* x, FlintType input,
                   const void* weight, FlintType weight_type, float* out, int rows, int n, int k);
void RunParityRowMatmul(const Gemm&, ScratchArenaView, const void* a, const void* b, void* c,
                        int rows, int n, int k, FlintType input, FlintType output, bool transpose);

void RunExl3Linear(const Gemm&, ScratchArenaView, const Exl3MatrixView&, const void* x, void* y,
                   int rows, FlintType input = FLINT_BF16, FlintType output = FLINT_BF16);
class DualStream;
struct AttentionBatch {
  const void *q, *k, *v;
  void* y;
  int tokens, position;
  VisitPlanEntry visit;
  const int32_t* d_pos{};
  float* kv_trace{};
  DualStream* dual{};
  const FusedSublayerSconvParams* output_conv{};
  const SpecTreeMeta* tree{};
};
void RunSlidingAttention(const Gemm&, ScratchArenaView, const LayerWeightsView&,
                         const KvStateArenaView&, AttentionBatch);
void RunFullAttention(const Gemm&, ScratchArenaView, const LayerWeightsView&,
                      const KvStateArenaView&, AttentionBatch);
// Returns true when the recorded MLP convolution wrote the final hidden state.
// Optional diagnostic outputs use the same token-major layout as the router.
bool RunSparseMoeBlock(const Gemm&, ScratchArenaView, const LayerWeightsView&, const void* x,
                       void* y, int tokens, const ExpertProjection* experts,
                       float* logits = nullptr, int* ids = nullptr, float* weights = nullptr,
                       int* capture_ids = nullptr, const MoeConvParams* conv = nullptr,
                       bool fp8_prefill = false);
void RunBlockResidual(const Gemm&, ScratchArenaView, ResidualParams);
struct PrefillMessage {
  const void *prepared, *block, *hidden;
  const float* weights;
};
void RunMessageGate(const Gemm&, ScratchArenaView, const ControllerWeightsView&, const float* x,
                    const float* message, float* y, int tokens, const float* x_inv = nullptr,
                    const float* msg_inv = nullptr, const void* norm_weight = nullptr,
                    void* norm_out = nullptr, const PrefillMessage* prefill = nullptr);
}  // namespace flint
