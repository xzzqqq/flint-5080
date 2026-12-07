#include "model/submodules.h"

#include <algorithm>
#include <optional>
#include <stdexcept>

#include "common/cuda_check.h"
#include "loader/kv_layout.h"
#include "loader/scratch_workspace.h"
#include "model/dual_stream.h"
#include "ops/attention_ops.h"
#include "ops/exl3_dense_ops.h"
#include "ops/exl3_moe_ops.h"
#include "ops/moe_ops.h"
#include "ops/norm_ops.h"
#include "ops/sconv_ops.h"
#include "ops/small_bf16_ops.h"

namespace flint {

void RunParityRowMatmul(const Gemm& g, ScratchArenaView scratch, const void* a, const void* b,
                        void* c, int m, int n, int k, FlintType input, FlintType output,
                        bool transpose) {
  // Bounded verification must compute an accepted row using the same
  // projection as the corresponding row of a full eight-token block.
  size_t stride_a = size_t(k) * (input == FLINT_F32 ? 4 : 2),
         stride_c = size_t(n) * (output == FLINT_F32 ? 4 : 2);
  auto x = static_cast<const char*>(a);
  auto y = static_cast<char*>(c);
  while (m >= 8) {
    g.Multiply(x, b, y, 8, n, k, input, output, transpose);
    x += 8 * stride_a;
    y += 8 * stride_c;
    m -= 8;
  }
  if (!m) return;
  if (m == 1 && !g.match_batched_reductions()) {
    g.Multiply(x, b, y, 1, n, k, input, output, transpose);
    return;
  }
  ScratchWorkspace ws(scratch);
  auto padded = ws.Take<char>(8 * stride_a), out = ws.Take<char>(8 * stride_c);
  CheckCuda(cudaMemcpyAsync(padded, x, m * stride_a, cudaMemcpyDeviceToDevice, g.stream()));
  CheckCuda(cudaMemsetAsync(padded + m * stride_a, 0, (8 - m) * stride_a, g.stream()));
  g.Multiply(padded, b, out, 8, n, k, input, output, transpose);
  CheckCuda(cudaMemcpyAsync(y, out, m * stride_c, cudaMemcpyDeviceToDevice, g.stream()));
}
void RunFp32Linear(const Gemm& g, ScratchArenaView scratch, const void* x, FlintType input,
                   const void* weight, FlintType weight_type, float* out, int rows, int n, int k) {
  if (input == FLINT_BF16 && weight_type == FLINT_BF16) {
    RunParityRowMatmul(g, scratch, x, weight, out, rows, n, k, FLINT_BF16, FLINT_F32, true);
    return;
  }
  ScratchWorkspace ws(scratch);
  auto promote = [&](const void* src, FlintType type, int count) -> const void* {
    if (type == FLINT_F32) return src;
    auto dst = ws.Take<float>(count);
    CheckCuda(flint_cast({src, dst, count, type, FLINT_F32}, g.stream()));
    return dst;
  };
  auto a = promote(x, input, rows * k);
  auto b = promote(weight, weight_type, n * k);
  g.Multiply(a, b, out, rows, n, k, FLINT_F32, FLINT_F32, true);
}

void RunExl3Linear(const Gemm& g, ScratchArenaView scratch, const Exl3MatrixView& mat,
                   const void* x, void* y, int rows, FlintType input, FlintType output) {
  ScratchWorkspace ws(scratch);
  auto s = g.stream();
  int k = mat.k, n = mat.n;
  int splits = flint_exl3_dense_splits(rows, k);
  auto rotated = ws.Take<float>(size_t(rows) * k);
  auto projected = ws.Take<float>(size_t(rows) * splits * n);
  CheckCuda(flint_wht128_scale_in({x, mat.suh, rotated, rows, k, input, FLINT_F32}, s));
  CheckCuda(flint_exl3_dense_matmul({mat.trellis, rotated, projected, rows, k, n, mat.k2, splits,
                                     g.match_batched_reductions(), mat.trellis_segmented},
                                    s));
  CheckCuda(
      flint_wht128_scale_out_split({projected, mat.svh, y, rows, n, FLINT_F32, output}, splits, s));
}
namespace {
int AttentionSplits(const KvStateArenaView& cache, bool full, int rows, int position,
                    bool match_batched_reductions) {
  if (full && cache.full_kv_format == FLINT_KV_NVFP4)
    return flint_attention_nvfp4_splits(
        rows, rows > 8 && position >= 0 ? position + rows : cache.max_full_seq_len);
  return flint_target_attention_splits(full ? cache.max_full_seq_len : cache.swa_window, rows,
                                       !full, match_batched_reductions);
}

constexpr int kCombinedWidth = 2 * (model::kQDim + model::kKvDim);

DenseProjection Projection(const Exl3MatrixView& matrix, const void* input, void* output) {
  return {matrix.trellis, matrix.suh, matrix.svh, input, output};
}
void DenseScratch(DenseMmaParams& p, ScratchWorkspace ws, int matrices, int k, int n,
                  bool finish_in_mma = false) {
  p.fragments = ws.Take<uint16_t>(size_t(flint_dense_fragment_rows(p.rows)) * matrices * k);
  if (!finish_in_mma)
    p.partials = ws.Take<float>(size_t(p.rows) * flint_dense_mma_splits(p.rows, k) * n);
}

bool InlineRelative(const KvStateArenaView& cache, bool full, int rows, bool fast) {
  return fast && rows > 32 && (!full || cache.full_kv_format == FLINT_KV_NVFP4);
}

// Live activations precede a tail shared by projections and attention partials.
size_t AttentionWorkspaceBytes(int rows, int splits, bool dense_mma, bool fused_full, bool overlap,
                               bool inline_rel) {
  using namespace model;
  auto aligned = [](size_t bytes) { return (bytes + 255) & ~size_t(255); };
  auto bf = [&](int width) { return aligned(size_t(rows) * width * sizeof(uint16_t)); };
  size_t live = 3 * bf(kQDim) + 2 * bf(kKvDim) + bf(kRelProjDim) +
                (inline_rel ? 0 : bf(kNumQHeads * kRelExtent)) + bf(kNumQHeads) +
                bf(kDynConvProjDim);
  if (fused_full) live += bf(kDynConvProjDim);
  // Canonical prefill uses one split, and Q and O have the largest (k+n).
  size_t projections = aligned(size_t(rows) * kHiddenSize * sizeof(float)) +
                       aligned(size_t(rows) * kQDim * sizeof(float));
  if (dense_mma) {
    auto dense_bytes = [&](int matrices, int k, int n) {
      return size_t(flint_dense_fragment_rows(rows)) * sizeof(uint16_t) * matrices * k +
             (rows > 32 && matrices == 4
                  ? 0
                  : size_t(rows) * sizeof(float) * flint_dense_mma_splits(rows, k) * n);
    };
    projections =
        std::max(dense_bytes(4, kHiddenSize, kCombinedWidth), dense_bytes(1, kQDim, kHiddenSize));
  }
  size_t partials =
      splits == 1
          ? 0
          : aligned(size_t(splits) * rows * kNumQHeads * FLINT_ATTENTION_PARTIAL * sizeof(float));
  if (overlap) projections += aligned(flint_attn_rel_sink_scratch_bytes(rows));
  return live + std::max(projections, partials);
}
void AttentionChunk(const Gemm& g, ScratchArenaView scratch, const LayerWeightsView& l,
                    const KvStateArenaView& cache, AttentionBatch b, bool full, int chunk_offset,
                    bool small_bf16) {
  int t = b.tokens;
  auto s = g.stream();
  ScratchWorkspace ws(scratch);
  auto q = ws.Take<uint16_t>(size_t(t) * model::kQDim),
       k = ws.Take<uint16_t>(size_t(t) * model::kKvDim),
       v = ws.Take<uint16_t>(size_t(t) * model::kKvDim);
  const bool inline_rel = InlineRelative(cache, full, t, !g.match_batched_reductions());
  auto rel = small_bf16 ? nullptr : ws.Take<uint16_t>(size_t(t) * model::kRelProjDim),
       bias =
           inline_rel ? rel : ws.Take<uint16_t>(size_t(t) * model::kNumQHeads * model::kRelExtent),
       sink = ws.Take<uint16_t>(size_t(t) * model::kNumQHeads);
  auto gated = ws.Take<uint16_t>(size_t(t) * model::kQDim),
       gate = ws.Take<uint16_t>(size_t(t) * model::kQDim);
  auto delta = small_bf16 ? nullptr : ws.Take<uint16_t>(t * model::kDynConvProjDim);
  const bool fused = !g.match_batched_reductions();
  auto* delta_v =
      fused && full && !small_bf16 ? ws.Take<uint16_t>(t * model::kDynConvProjDim) : nullptr;
  // The gated-attention output is dead until both convolutions have read their inputs.
  static_assert(2 * model::kKvDim <= model::kQDim);
  auto* projected_k = fused ? gated : k;
  auto* projected_v = fused ? gated + size_t(t) * model::kKvDim : v;
  auto project = [&](const void* input, const void* weight, void* output, int m, int n, int k,
                     bool transpose) {
    // Small BF16 prefill projections use the reference eight-row reduction.
    if ((fused && t > 16) ||
        (t > 8 && (cache.full_kv_format == FLINT_KV_NVFP4 || m > model::kAttentionChunkTokens)))
      g.Multiply(input, weight, output, m, n, k, FLINT_BF16, FLINT_BF16, transpose);
    else
      RunParityRowMatmul(g, ws.rest, input, weight, output, m, n, k, FLINT_BF16, FLINT_BF16,
                         transpose);
  };
  const bool dense_mma = !g.match_batched_reductions() && l.q_proj.trellis_segmented;
  auto rel_sink = [&](void* scratch, cudaStream_t stream) {
    CheckCuda(flint_attn_rel_sink_fused(
        {b.q, l.wr_du, l.attn_sink_proj, l.rel_l2_clip_scale, l.rel_logits_proj, bias, sink, t,
         full, b.position, chunk_offset, b.d_pos, b.tree},
        scratch, stream));
  };
  auto* overlap = dense_mma && small_bf16 ? b.dual : nullptr;
  auto projection_ws = ws;
  auto* rel_scratch =
      overlap ? projection_ws.Take<char>(flint_attn_rel_sink_scratch_bytes(t)) : nullptr;
  DualStream::Branch branch(overlap, s);
  const size_t dense_bytes =
      size_t(t) * (4 * model::kHiddenSize + 3 * kCombinedWidth) * sizeof(float);
  const size_t delta_bytes =
      full ? 2 * flint_kv_weight_splits(t) * t * model::kDynConvProjDim * sizeof(float) : 0;
  const bool finish_qkv =
      dense_mma && t == 8 && b.kv_trace && projection_ws.rest.bytes >= dense_bytes + delta_bytes;
  auto project_dense = [&](const FusedQkvPrepParams* prep) {
    DenseMmaParams p{
        .matrix = {Projection(l.q_proj, b.q, q), Projection(l.k_proj, b.k, projected_k),
                   Projection(l.v_proj, b.v, projected_v), Projection(l.o_gate_proj, b.q, gate)},
        .output_trellis = l.o_proj.trellis,
        .rows = t};
    DenseScratch(p, projection_ws, 4, model::kHiddenSize, kCombinedWidth, t > 32 && prep);
    CheckCuda(flint_dense_qkvg(p, s, prep));
  };
  if (dense_mma) {
    if (t > 32) {
      FusedQkvPrepParams query{.q = q,
                               .q_scale = l.q_l2_clip_scale,
                               .position = b.position,
                               .pos_offset = chunk_offset,
                               .full = full,
                               .d_pos = b.d_pos};
      project_dense(&query);
    } else if (!finish_qkv)
      project_dense(nullptr);
  } else {
    RunExl3Linear(g, ws.rest, l.q_proj, b.q, q, t);
  }
  if (fused) {
    FusedQkvPrepParams prep{.q = q,
                            .q_scale = l.q_l2_clip_scale,
                            .position = b.position,
                            .pos_offset = chunk_offset,
                            .full = full,
                            .d_pos = b.d_pos,
                            .tree = b.tree};
    for (int j = 0; j < 2; ++j) {
      auto* input = j ? b.v : b.k;
      auto* projected = j ? projected_v : projected_k;
      if (!dense_mma) RunExl3Linear(g, ws.rest, j ? l.v_proj : l.k_proj, input, projected, t);
      auto* d = j ? delta_v : delta;
      if (full && !small_bf16)
        project(input, j ? l.v_weight_proj : l.k_weight_proj, d, t, model::kDynConvProjDim,
                model::kHiddenSize, true);
      prep.kv[j] = {projected,
                    full ? (j ? l.v_static_w : l.k_static_w) : (j ? l.v_sconv : l.k_sconv),
                    d,
                    VisitKvConvState(cache, b.visit.visit_idx, j),
                    j ? v : k,
                    t,
                    model::kKvDim,
                    FLINT_BF16,
                    FLINT_BF16,
                    b.kv_trace ? b.kv_trace + j * model::kKvDim * (3 + t) : nullptr};
    }
    if (full && small_bf16) {
      auto kv_ws = projection_ws;
      int splits = flint_kv_weight_splits(t);
      auto parts = kv_ws.Take<float>(2 * splits * t * model::kDynConvProjDim);
      CheckCuda(flint_kv_weight_proj_fused(
          {{b.k, b.v}, {l.k_weight_proj, l.v_weight_proj}, parts, t}, s));
      if (finish_qkv) projection_ws = kv_ws;
      prep.delta_parts = parts;
      prep.delta_splits = splits;
    }
    if (finish_qkv)
      project_dense(&prep);
    else
      CheckCuda(t > 32 && dense_mma ? flint_kv_prep_prefill(prep, s)
                                    : flint_fused_qkv_prep(prep, s));
  } else {
    CheckCuda(flint_q_norm_clip(
        {q, l.q_l2_clip_scale, q, t, b.position, full, b.d_pos, chunk_offset}, s));
    for (int j = 0; j < 2; ++j) {
      const void* input = j ? b.v : b.k;
      auto kv = j ? v : k;
      if (!dense_mma) RunExl3Linear(g, ws.rest, j ? l.v_proj : l.k_proj, input, kv, t);
      ConvParams conv{kv,
                      j ? l.v_sconv : l.k_sconv,
                      delta,
                      VisitKvConvState(cache, b.visit.visit_idx, j),
                      kv,
                      t,
                      model::kKvDim,
                      FLINT_BF16,
                      FLINT_BF16};
      if (b.kv_trace) conv.trace = b.kv_trace + j * model::kKvDim * (3 + t);
      if (full) {
        project(input, j ? l.v_weight_proj : l.k_weight_proj, delta, t, model::kDynConvProjDim,
                model::kHiddenSize, true);
        conv.weight = j ? l.v_static_w : l.k_static_w;
        CheckCuda(flint_dynamic_sconv(conv, s));
      } else
        CheckCuda(flint_static_sconv(conv, s));
    }
    CheckCuda(flint_k_l2_clip({k, nullptr, k, t, b.position, 0, b.d_pos, chunk_offset}, s));
    CheckCuda(flint_unweighted_rmsnorm(
        {v, nullptr, v, nullptr, t * model::kNumKvHeads, model::kHeadDim, FLINT_BF16, FLINT_BF16},
        s));
  }
  if (small_bf16) {
    auto rel_ws = ws;
    rel_sink(overlap ? rel_scratch : rel_ws.Take<char>(flint_attn_rel_sink_scratch_bytes(t)),
             overlap ? overlap->aux() : s);
  } else {
    project(b.q, l.wr_du, rel, t, model::kRelProjDim, model::kHiddenSize, true);
    if (!inline_rel) {
      CheckCuda(flint_rel_norm_clip(
          {rel, l.rel_l2_clip_scale, rel, t, b.position, full, b.d_pos, chunk_offset}, s));
      // All (token, head) rows in this visit share the same 16 x 1024 weight.
      const int rel_rows = t * model::kNumQHeads;
      if (g.match_batched_reductions())
        project(rel, l.rel_logits_proj, bias, rel_rows, model::kRelExtent, model::kRelDim, false);
      else
        g.Multiply(rel, l.rel_logits_proj, bias, rel_rows, model::kRelExtent, model::kRelDim,
                   FLINT_BF16, FLINT_BF16, false);
    }
    project(b.q, l.attn_sink_proj, sink, t, model::kNumQHeads, model::kHiddenSize, true);
  }
  branch.Join();
  int splits =
      AttentionSplits(cache, full, t, b.d_pos ? -1 : b.position, g.match_batched_reductions());
  // Fused attention keeps its fragments live while DenseMma reuses the scores workspace.
  ScratchWorkspace attention_ws(ws.rest);
  DenseAttentionInput dense_input{};
  size_t fragment_bytes = size_t(t) * 2 * model::kQDim * sizeof(uint16_t);
  size_t scores_bytes =
      size_t(splits) * t * model::kNumQHeads * FLINT_ATTENTION_PARTIAL * sizeof(float);
  const bool combine_into_dense = full ? cache.full_kv_format == FLINT_KV_NVFP4 : b.dual != nullptr;
  if (t == 8 && b.kv_trace && dense_mma && splits > 1 && combine_into_dense &&
      attention_ws.rest.bytes >= fragment_bytes + scores_bytes) {
    dense_input = {gate, l.o_proj.suh, attention_ws.Take<uint16_t>(2 * t * model::kQDim)};
  }
  auto output_ws = attention_ws;
  float* partials = splits == 1 ? nullptr
                                : attention_ws.Take<float>(size_t(splits) * t * model::kNumQHeads *
                                                           FLINT_ATTENTION_PARTIAL);
  std::optional<DualStream::Branch> cache_branch;
  if (full && cache.full_kv_format == FLINT_KV_NVFP4) {
    auto [ck, cv, sk, sv, cap] = VisitFullKvNvfp4(cache, b.visit.kv_slot_idx);
    CheckCuda(flint_kv_cache_write_nvfp4(
        {k, v, ck, cv, sk, sv, t, b.position, cap, b.d_pos, chunk_offset}, s));
    Nvfp4AttentionParams params{
        q,          ck,   cv,      sk,           sv,
        bias,       sink, gated,   partials,     t,
        b.position, cap,  b.d_pos, chunk_offset, g.match_batched_reductions(),
        b.tree};
    CheckCuda(dense_input.fragments ? flint_attention_verify_nvfp4_prepared(params, dense_input, s)
              : inline_rel
                  ? flint_nvfp4_prefill_relative(params, l.rel_logits_proj, l.rel_l2_clip_scale, s)
                  : flint_attention_forward_nvfp4(params, s));
  } else {
    auto [ck, cv, cap] = VisitKvCache(cache, b.visit);
    AttentionParams params{
        q,          ck,  cv,    bias,    sink, gated, partials,     t,
        b.position, cap, !full, b.d_pos, k,    v,     chunk_offset, g.match_batched_reductions(),
        b.tree};
    CacheParams write{k, v, ck, cv, t, b.position, cap, !full, b.d_pos, chunk_offset};
    if (!full && dense_mma && t == 8 && b.kv_trace && b.dual && splits > 1) {
      CheckCuda(flint_swa_verify_partials(params, splits, s));
      cache_branch.emplace(b.dual, s);
      CheckCuda(flint_kv_cache_write(write, b.dual->aux()));
      CheckCuda(flint_swa_verify_combine(params, splits, dense_input, s));
    } else {
      CheckCuda(inline_rel
                    ? flint_prefill_relative(params, l.rel_logits_proj, l.rel_l2_clip_scale, s)
                    : flint_attention_forward(params, s));
      CheckCuda(flint_kv_cache_write(write, s));
    }
  }
  if (dense_mma) {
    DenseMmaParams p{.matrix = {Projection(l.o_proj, gated, b.y)}, .gate = gate, .rows = t};
    if (dense_input.fragments) {
      p.fragments = dense_input.fragments;
      p.partials = output_ws.Take<float>(size_t(t) * flint_dense_mma_splits(t, model::kQDim) *
                                         model::kHiddenSize);
    } else {
      DenseScratch(p, ws, 1, model::kQDim, model::kHiddenSize);
    }
    CheckCuda(flint_dense_output(p, s, b.output_conv, dense_input.fragments != nullptr));
    if (cache_branch) cache_branch->Join();
    return;
  }
  RunExl3Linear(g, ws.rest, l.o_gate_proj, b.q, gate, t);
  CheckCuda(flint_gated_mul_sigmoid({gated, gate, gated, t * model::kQDim}, s));
  RunExl3Linear(g, ws.rest, l.o_proj, gated, b.y, t);
}
void Attention(const Gemm& g, ScratchArenaView scratch, const LayerWeightsView& l,
               const KvStateArenaView& cache, AttentionBatch b, bool full) {
  int t = b.tokens, cap = full ? cache.max_full_seq_len : cache.swa_window;
  if (t <= 0 || b.position < 0 || (full && b.position > cap - t) ||
      full != bool(l.is_full_attention) || full != bool(b.visit.is_full_attention) ||
      b.visit.visit_idx >= cache.num_total_visits ||
      b.visit.kv_slot_idx >= (full ? cache.num_full_visits : cache.num_swa_visits))
    throw std::invalid_argument("invalid attention batch or visit");
  // Match the verify GEMM shapes and attention reduction throughout diagnostic prefill.
  const int chunk_limit = g.match_batched_reductions() ? 8 : t;
  const bool fast = !g.match_batched_reductions();
  const bool dense_mma = fast && l.q_proj.trellis_segmented;
  const bool small_bf16 = fast && t <= 16;
  for (int row = 0; row < t;) {
    int count = std::min(chunk_limit, t - row);
    while (count > 8 &&
           AttentionWorkspaceBytes(
               count, AttentionSplits(cache, full, count, b.d_pos ? -1 : b.position + row, !fast),
               dense_mma, fast && full, b.dual && dense_mma && small_bf16,
               InlineRelative(cache, full, count, fast)) > scratch.bytes)
      count = (count - 1) / 8 * 8;
    size_t offset = size_t(row) * model::kHiddenSize;
    auto* conv = b.output_conv;
    FusedSublayerSconvParams chunk{};
    if (conv && count != t) {
      chunk = *conv;
      chunk.conv.tokens = count;
      chunk.conv.x = chunk.conv.y = static_cast<uint16_t*>(b.y) + offset;
      chunk.hidden = static_cast<uint16_t*>(chunk.hidden) + offset;
      chunk.partial += offset;
      if (chunk.saved_block) chunk.saved_block = static_cast<uint16_t*>(chunk.saved_block) + offset;
      conv = count > 32 ? &chunk : nullptr;
    }
    AttentionChunk(
        g, scratch, l, cache,
        {static_cast<const uint16_t*>(b.q) + offset, static_cast<const uint16_t*>(b.k) + offset,
         static_cast<const uint16_t*>(b.v) + offset, static_cast<uint16_t*>(b.y) + offset, count,
         b.position + row, b.visit, b.d_pos, b.kv_trace, b.dual, conv, b.tree},
        full, row, small_bf16);
    if (b.output_conv && !conv) CheckCuda(flint_fused_sublayer_sconv(chunk, g.stream()));
    row += count;
  }
}
void GroupedMoe(cudaStream_t stream, ScratchWorkspace ws, const ExpertProjection* experts,
                const void* x, void* y, const int* ids, const float* weights, int t, bool use_mma,
                bool packed, const MoeConvParams* conv, bool fp8_prefill) {
  using namespace model;
  const int rows = t * kTopKExperts;
  const int tile_rows = use_mma ? flint_moe_mma_tile_rows(t) : flint_exl3_grouped_gemm_tile_rows();
  int max_tiles = std::min(rows, rows / tile_rows + kNumExperts);
  MoeGroupParams group{ids,
                       ws.Take<int>(rows),
                       ws.Take<int>(rows),
                       ws.Take<int>(rows),
                       ws.Take<int>(max_tiles),
                       ws.Take<int>(max_tiles),
                       ws.Take<int>(max_tiles),
                       ws.Take<int>(1),
                       t,
                       tile_rows};

  static_assert(kGateUpSize == kHiddenSize && kIntermediateSize <= kHiddenSize);
  size_t elements = size_t(rows) * kHiddenSize;
  if (use_mma) {
    // Narrow batches keep compensated FP16 inputs and FP32 partials. Wide
    // prefill pads each expert's input and writes its finished BF16 panels.
    size_t fragment_rows = flint_moe_fragment_rows(rows, kNumExperts, tile_rows);
    auto rotated = ws.Take<uint16_t>(fragment_rows * kHiddenSize);
    auto parts = t > 32 ? reinterpret_cast<float*>(ws.Take<uint16_t>(
                              std::max(elements, fragment_rows * kIntermediateSize)))
                        : ws.Take<float>(elements);
    CheckCuda(flint_moe_mma_layout(
        {experts, group.tile_expert, group.tile_begin, group.tile_end, group.num_tiles,
         group.grouped_source, x, y, kHiddenSize, kHiddenSize, parts},
        experts + kNumExperts, weights, rotated, group, stream, conv, fp8_prefill));
    return;
  }
  CheckCuda(flint_moe_group_tokens(group, stream));
  auto gate_up = ws.Take<uint16_t>(elements);
  auto act = ws.Take<uint16_t>(size_t(rows) * kIntermediateSize);
  auto linear = [&](const ExpertProjection* table, const void* input, uint16_t* output, int k,
                    const int* source_rows) {
    auto scratch = ws;
    auto rotated = scratch.Take<float>(elements);
    constexpr int small_splits = FLINT_GROUPED_SMALL_SPLITS;
    int splits =
        t <= 8 && max_tiles <= 64 && elements * small_splits * sizeof(float) <= scratch.rest.bytes
            ? small_splits
            : 1;
    auto projected = scratch.Take<float>(elements * splits);
    ExpertSelection selection{table, group.grouped_expert};
    CheckCuda(flint_exl3_grouped_rotate(selection,
                                        {input, nullptr, rotated, rows, k, FLINT_BF16, FLINT_F32},
                                        1, source_rows, 1, stream));
    GroupedExl3GemmParams projection{table,
                                     group.tile_expert,
                                     group.tile_begin,
                                     group.tile_end,
                                     group.num_tiles,
                                     rotated,
                                     projected,
                                     max_tiles,
                                     k,
                                     kHiddenSize,
                                     std::min(t, tile_rows),
                                     splits};
    CheckCuda(t > 8 ? flint_exl3_moe_prefill(projection, packed, stream)
                    : flint_exl3_grouped_gemm(projection, stream));
    CheckCuda(flint_exl3_grouped_rotate(
        selection, {projected, nullptr, output, rows, kHiddenSize, FLINT_F32, FLINT_BF16}, 0,
        nullptr, splits, stream));
  };
  linear(experts, x, gate_up, kHiddenSize, group.grouped_source);
  CheckCuda(flint_softcapped_swiglu({gate_up, act, rows, kIntermediateSize}, stream));
  linear(experts + kNumExperts, act, gate_up, kIntermediateSize, nullptr);
  CheckCuda(flint_moe_weighted_accum(
      {gate_up, weights, y, t, kHiddenSize, ids, group.slot_to_grouped}, stream));
}
}  // namespace
void RunSlidingAttention(const Gemm& g, ScratchArenaView w, const LayerWeightsView& l,
                         const KvStateArenaView& c, AttentionBatch b) {
  Attention(g, w, l, c, b, false);
}
void RunFullAttention(const Gemm& g, ScratchArenaView w, const LayerWeightsView& l,
                      const KvStateArenaView& c, AttentionBatch b) {
  Attention(g, w, l, c, b, true);
}
void RunBlockResidual(const Gemm& g, ScratchArenaView, ResidualParams p) {
  CheckCuda(flint_block_residual_fused(p, 0, g.stream()));
}
void RunMessageGate(const Gemm& g, ScratchArenaView w, const ControllerWeightsView& ctl,
                    const float* x, const float* msg, float* y, int t, const float* x_inv,
                    const float* msg_inv, const void* norm_weight, void* norm_out,
                    const PrefillMessage* prefill) {
  ScratchWorkspace ws(w);
  const size_t gate_elements = size_t(t) * model::kHiddenSize;
  if (prefill) {
    auto* z = ws.Take<uint16_t>(size_t(t) * model::kLoopGateRank);
    auto* mix = ws.Take<float>(gate_elements);
    g.Multiply(prefill->prepared, ctl.down_weight, z, t, model::kLoopGateRank,
               model::kMessageGateInDim, FLINT_BF16, FLINT_BF16, true);
    CheckCuda(flint_prefill_ctl_up_mix(z, ctl.forget_weight, ctl.gain_weight, x, prefill->block,
                                       prefill->hidden, prefill->weights, mix, norm_weight,
                                       norm_out, t, g.stream()));
    return;
  }
  auto* prep = ws.Take<uint16_t>(size_t(t) * model::kMessageGateInDim);
  auto* z = ws.Take<uint16_t>(t * model::kLoopGateRank);
  auto* forget = ws.Take<float>(2 * gate_elements);
  auto* gain = forget + gate_elements;
  const PrepParams inputs{x, msg, prep, t, model::kHiddenSize};
  if (t > 16 && !g.match_batched_reductions()) {
    if (x_inv && msg_inv)
      CheckCuda(flint_message_gate_prep_with_inv(inputs, x_inv, msg_inv, g.stream()));
    else
      CheckCuda(flint_message_gate_prep(inputs, g.stream()));
    g.Multiply(prep, ctl.down_weight, z, t, model::kLoopGateRank, model::kMessageGateInDim,
               FLINT_BF16, FLINT_BF16, true);
    g.Multiply(z, ctl.forget_weight, forget, t, model::kHiddenSize, model::kLoopGateRank,
               FLINT_BF16, FLINT_F32, true);
    g.Multiply(z, ctl.gain_weight, gain, t, model::kHiddenSize, model::kLoopGateRank, FLINT_BF16,
               FLINT_F32, true);
    if (norm_weight && norm_out) {
      CheckCuda(flint_message_gate_mix_norm({x, msg, forget, gain, y, t * model::kHiddenSize},
                                            norm_weight, norm_out, t, model::kHiddenSize,
                                            g.stream()));
      return;
    }
  } else {
    CheckCuda(flint_message_gate_prep(inputs, g.stream()));
    RunParityRowMatmul(g, ws.rest, prep, ctl.down_weight, z, t, model::kLoopGateRank,
                       model::kMessageGateInDim, FLINT_BF16, FLINT_BF16, true);
    RunFp32Linear(g, ws.rest, z, FLINT_BF16, ctl.forget_weight, FLINT_BF16, forget, t,
                  model::kHiddenSize, model::kLoopGateRank);
    RunFp32Linear(g, ws.rest, z, FLINT_BF16, ctl.gain_weight, FLINT_BF16, gain, t,
                  model::kHiddenSize, model::kLoopGateRank);
  }
  CheckCuda(flint_message_gate_mix({x, msg, forget, gain, y, t * model::kHiddenSize}, g.stream()));
}
bool RunSparseMoeBlock(const Gemm& g, ScratchArenaView w, const LayerWeightsView& l, const void* x,
                       void* y, int t, const ExpertProjection* experts, float* logits, int* ids,
                       float* weights, int* capture_ids, const MoeConvParams* conv,
                       bool fp8_prefill) {
  if (!experts) throw std::invalid_argument("missing expert projection table");
  ScratchWorkspace ws(w);
  // Matched reductions must use the same accumulation path at every batch width.
  const bool use_grouped_mma = !g.match_batched_reductions() && l.gate_up_proj[0].trellis_segmented;
  auto* output_logits = logits;
  if (!logits) logits = ws.Take<float>(t * model::kNumExperts);
  if (!ids) ids = ws.Take<int>(t * model::kTopKExperts);
  if (!weights) weights = ws.Take<float>(t * model::kTopKExperts);
  if (t <= 16 && ws.rest.bytes >= size_t(t) * 9 * 128 * sizeof(float) && use_grouped_mma) {
    auto tmp = ws;
    float* parts = tmp.Take<float>(9 * t * 128);
    CheckCuda(flint_moe_small_router(x, l.router_weight, parts,
                                     {nullptr, l.router_bias, ids, weights, t}, output_logits,
                                     g.stream()));
  } else {
    if (use_grouped_mma && t > 16) {
      // Let cuBLAS reuse the router weights across the entire prefill.
      g.Multiply(x, l.router_weight, logits, t, model::kNumExperts, model::kHiddenSize, FLINT_BF16,
                 FLINT_F32, true);
    } else {
      RunFp32Linear(g, ws.rest, x, FLINT_BF16, l.router_weight, FLINT_BF16, logits, t,
                    model::kNumExperts, model::kHiddenSize);
    }
    CheckCuda(flint_moe_router_top8({logits, l.router_bias, ids, weights, t}, g.stream()));
  }
  if (capture_ids)
    CheckCuda(cudaMemcpyAsync(capture_ids, ids, size_t(t) * model::kTopKExperts * sizeof(int),
                              cudaMemcpyDeviceToDevice, g.stream()));
  if (t == 1 && !g.match_batched_reductions() && !use_grouped_mma) {
    auto outputs = ws.Take<uint16_t>(model::kTopKExperts * model::kHiddenSize);
    auto gate_up = ws.Take<uint16_t>(model::kTopKExperts * model::kGateUpSize),
         act = ws.Take<uint16_t>(model::kTopKExperts * model::kIntermediateSize);
    auto rotated = ws.Take<float>(model::kTopKExperts * model::kHiddenSize),
         partial = ws.Take<float>(model::kTopKExperts * flint_exl3_indexed_gemv_k_splits() *
                                  model::kHiddenSize);
    auto linear = [&](ExpertSelection selection, const void* input, void* output, int k,
                      bool broadcast) {
      constexpr int n = model::kHiddenSize;
      CheckCuda(flint_exl3_indexed_rotate(
          selection, {input, nullptr, rotated, model::kTopKExperts, k, FLINT_BF16, FLINT_F32}, 1,
          broadcast, g.stream()));
      CheckCuda(flint_exl3_indexed_gemv(selection, rotated, partial, k, n, g.stream()));
      CheckCuda(flint_exl3_indexed_rotate(
          selection, {partial, nullptr, output, model::kTopKExperts, n, FLINT_F32, FLINT_BF16}, 0,
          false, g.stream()));
    };
    linear({experts, ids}, x, gate_up, model::kHiddenSize, true);
    CheckCuda(flint_softcapped_swiglu({gate_up, act, model::kTopKExperts, model::kIntermediateSize},
                                      g.stream()));
    linear({experts + model::kNumExperts, ids}, act, outputs, model::kIntermediateSize, false);
    CheckCuda(flint_moe_weighted_accum({outputs, weights, y, t, model::kHiddenSize, ids, nullptr},
                                       g.stream()));
    return false;
  }
  // Large configured chunks or smaller scratch arenas may need multiple groups.
  // Budget at most one tile per slot and one alignment gap per scratch allocation.
  constexpr size_t mma_row_bytes = model::kHiddenSize * (2 * sizeof(uint16_t) + sizeof(float));
  constexpr size_t simt_row_bytes = model::kHiddenSize * (2 * sizeof(float) + sizeof(uint16_t)) +
                                    model::kIntermediateSize * sizeof(uint16_t);
  auto capacity_for = [&](size_t row_bytes, size_t padding = 0) -> size_t {
    const size_t overhead = 11 * 256 + padding;
    const size_t per_token = model::kTopKExperts * (row_bytes + 6 * sizeof(int));
    return ws.rest.bytes > overhead ? (ws.rest.bytes - overhead) / per_token : 0;
  };
  const auto narrow = capacity_for(use_grouped_mma ? mma_row_bytes : simt_row_bytes);
  size_t capacity = narrow;
  if (use_grouped_mma && t > 32) {
    constexpr size_t padding = size_t(model::kNumExperts) * kMoePrefillFragmentRows *
                               model::kHiddenSize * sizeof(uint16_t);
    constexpr size_t down_padding = size_t(model::kNumExperts) * kMoePrefillFragmentRows *
                                    model::kIntermediateSize * sizeof(uint16_t);
    const auto wide =
        std::min(capacity_for(mma_row_bytes / 2, padding),
                 capacity_for((model::kHiddenSize + model::kIntermediateSize) * sizeof(uint16_t),
                              padding + down_padding));
    capacity = wide > 32 ? wide : std::min<size_t>(32, narrow);
  }
  if (!capacity) throw std::length_error("insufficient grouped MoE scratch");
  if (!use_grouped_mma || (t <= 32 && (t != 8 || capacity < 8))) conv = nullptr;
  for (int row = 0; row < t;) {
    int count = std::min<size_t>(t - row, capacity);
    if (use_grouped_mma && count <= 32) count = std::min<size_t>(count, narrow);
    size_t offset = size_t(row) * model::kHiddenSize;
    auto* out = static_cast<uint16_t*>(y) + offset;
    auto* fused_conv = conv;
    MoeConvParams chunk{};
    if (conv && count != t) {
      chunk = *conv;
      chunk.hidden = static_cast<uint16_t*>(conv->hidden) + offset;
      chunk.partial += offset;
      fused_conv = count > 32 ? &chunk : nullptr;
    }
    GroupedMoe(g.stream(), ws, experts, static_cast<const uint16_t*>(x) + offset, out,
               ids + size_t(row) * model::kTopKExperts, weights + size_t(row) * model::kTopKExperts,
               count, use_grouped_mma, l.gate_up_proj[0].trellis_segmented, fused_conv,
               fp8_prefill && count > 32);
    if (conv && !fused_conv) {
      ConvParams params{out,   chunk.weight,       nullptr,    chunk.state, out,
                        count, model::kHiddenSize, FLINT_BF16, FLINT_BF16};
      CheckCuda(flint_fused_sublayer_sconv({params, chunk.hidden, chunk.partial, nullptr, 1},
                                           g.stream()));
    }
    row += count;
  }
  return conv != nullptr;
}
}  // namespace flint
