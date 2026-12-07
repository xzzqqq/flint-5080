#include "model/dflash2_forward.h"

#include <cuda_runtime.h>

#include <algorithm>

#include "common/cuda_check.h"
#include "loader/scratch_workspace.h"
#include "model/inkling2_forward.h"
#include "ops/dflash2_fp8_ops.h"
#include "ops/dflash2_mma_ops.h"
#include "ops/dflash2_q4_ops.h"
#include "ops/norm_ops.h"
#include "ops/spec_rollback.h"
#include "ops/unembed_fp8_ops.h"
#include "ops/unembed_q2_ops.h"

namespace flint {
namespace {

constexpr int H = 2304, Q = 4096, K = 1024, I = 6912, R = 256, V = 200058;
constexpr size_t workspace_bytes = 4u << 20;
void* GemmWorkspace(ScratchArenaView& scratch) {
  ScratchWorkspace ws(scratch);
  auto result = ws.Take<char>(workspace_bytes);
  scratch = ws.rest;
  return result;
}
void Copy(void* dst, const void* src, size_t bytes, cudaStream_t s) {
  if (dst) CheckCuda(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, s));
}
}  // namespace
ScratchArenaView DFlash2Runner::ReserveScratch(ScratchArenaView& shared) {
  ScratchWorkspace ws(shared);
  auto draft = ws.Take<char>(kScratchBytes);
  shared = ws.rest;
  return {draft, kScratchBytes};
}
DFlash2Runner::DFlash2Runner(const ModelWeightsView& w, const KvStateArenaView& kv,
                             ScratchArenaView scratch, cudaStream_t stream,
                             const InklingRunner* target)
    : target_(target),
      w_(w),
      kv_(kv),
      scratch_(scratch),
      gemm_(stream, GemmWorkspace(scratch_), workspace_bytes) {
  if (!w.has_draft || !kv.has_draft_kv) throw std::invalid_argument("missing draft arena");
  ScratchWorkspace ws(scratch_);
  spec_ = ws.Take<ForwardDraftSpec>(1);
  result_ = ws.Take<ForwardDraftResult>(1);
  scratch_ = ws.rest;
}
DFlash2Runner::~DFlash2Runner() {
  if (graph_) cudaGraphExecDestroy(graph_);
}
DraftKv DFlash2Runner::Cache(int layer) const {
  int capacity = kv_.draft_swa_window;
  size_t plane = size_t(capacity) * K;
  auto k = static_cast<uint16_t*>(kv_.draft_swa_kv) + 2 * layer * plane;
  return {k, k + plane, capacity};
}
DFlash2Fp8StoreParams DFlash2Runner::Fp8Store(const DFlash2StoreParams& p) const {
  DFlash2Fp8StoreParams result{.x = p.x,
                               .tokens = p.tokens,
                               .pos = p.pos,
                               .d_pos = p.d_pos,
                               .d_count = p.d_count,
                               .d_accepted_draft = p.d_accepted_draft,
                               .d_error_code = p.d_error_code};
  for (int i = 0; i < 5; ++i) {
    const auto& l = w_.draft.layers[i];
    result.layers[i] = {l.k_proj_fp8, l.v_proj_fp8, l.k_norm, Cache(i)};
  }
  return result;
}
void DFlash2Runner::EnqueueSmallStore(DFlash2StoreParams store, const void* taps,
                                      const SpecAcceptPath* path) {
  ScratchWorkspace ws(scratch_);
  auto x = ws.Take<uint16_t>(store.tokens * H);
  auto s = gemm_.stream();
  if (path && store.d_accepted_draft && store.d_error_code) {
    auto compacted = ws.Take<uint16_t>(store.tokens * 4 * H);
    CheckCuda(flint_taps_compact_tree_device(taps, compacted, store.tokens, store.d_accepted_draft,
                                             store.d_error_code, path, s));
    taps = compacted;
  }
  const auto& w = w_.draft;
  CheckCuda(w.weights_fp8 ? flint_dflash2_fc_fp8(taps, w.fc_fp8, x, store.tokens, s)
                          : flint_dflash2_fc(taps, w.fc, x, store.tokens, s));
  CheckCuda(
      flint_rmsnorm({x, w.hidden_norm, x, nullptr, store.tokens, H, FLINT_BF16, FLINT_BF16}, s));
  store.x = x;
  if (w.weights_fp8) {
    CheckCuda(flint_dflash2_store_kv_fused_fp8(Fp8Store(store), s));
    return;
  }
  for (int i = 0; i < 5; ++i) {
    const auto& l = w.layers[i];
    store.layers[i] = {l.k_proj, l.v_proj, l.k_norm, Cache(i)};
  }
  CheckCuda(flint_dflash2_store_kv_fused(store, s));
}
void DFlash2Runner::EnqueueStoreContextDevice(const void* taps, uint32_t len, const int32_t* d_pos,
                                              const int32_t* d_accepted_draft,
                                              const int32_t* d_error_code,
                                              const SpecAcceptPath* path) {
  ClearStoredContext();
  if (!taps || !len || len > 8 || !d_pos || !d_accepted_draft || !d_error_code)
    throw std::invalid_argument("invalid device context store");
  EnqueueSmallStore({.tokens = int(len),
                     .d_pos = d_pos,
                     .d_accepted_draft = d_accepted_draft,
                     .d_error_code = d_error_code},
                    taps, path);
}
void DFlash2Runner::MarkInGraphStored(const void* taps, uint32_t pos, uint32_t committed) {
  stored_ = {taps, pos, committed, target_ ? target_->forward_generation() : 0};
}
bool DFlash2Runner::StoreContextKv(const void* taps, uint32_t tokens, uint32_t pos,
                                   const int32_t* d_pos, const int32_t* d_count) {
  const bool already_stored = taps && taps == stored_.taps && pos == stored_.pos &&
                              tokens <= stored_.committed && !d_pos && !d_count &&
                              (!target_ || target_->forward_generation() == stored_.generation);
  ClearStoredContext();
  if (already_stored) return false;
  if (!taps || !tokens || (tokens > 8 && (d_pos || d_count)) ||
      (!d_pos && (pos > kv_.max_full_seq_len || tokens > kv_.max_full_seq_len - pos)))
    throw std::invalid_argument("invalid draft context");
  auto s = gemm_.stream();
  if (tokens <= 8) {
    EnqueueSmallStore({.tokens = int(tokens), .pos = int(pos), .d_pos = d_pos, .d_count = d_count},
                      taps);
    return true;
  }
  for (unsigned row = 0; row < tokens;) {
    int n = std::min(128u, tokens - row);
    ScratchWorkspace ws(scratch_);
    auto x = ws.Take<uint16_t>(n * H);
    auto src = static_cast<const uint16_t*>(taps) + size_t(row) * 4 * H;
    const auto& w = w_.draft;
    if (w.weights_fp8) {
      auto p = Fp8Store({.tokens = n, .pos = int(pos + row)});
      CheckCuda(flint_dflash2_store_kv_prefill_fp8(p, src, w.fc_fp8, w.hidden_norm, x, s));
      row += n;
      continue;
    }
    gemm_.Multiply(src, w.fc, x, n, H, 4 * H, FLINT_BF16, FLINT_BF16, true);
    CheckCuda(flint_rmsnorm({x, w.hidden_norm, x, nullptr, n, H, FLINT_BF16, FLINT_BF16}, s));
    auto k = ws.Take<uint16_t>(n * K), v = ws.Take<uint16_t>(n * K);
    for (int i = 0; i < 5; ++i) {
      const auto& l = w.layers[i];
      gemm_.Multiply(x, l.k_proj, k, n, K, H, FLINT_BF16, FLINT_BF16, true);
      gemm_.Multiply(x, l.v_proj, v, n, K, H, FLINT_BF16, FLINT_BF16, true);
      CheckCuda(flint_dflash2_qk_norm_rope(k, l.k_norm, n, 8, pos + row, s));
      CheckCuda(flint_dflash2_kv_write(Cache(i), k, v, n, pos + row, s));
    }
    row += n;
  }
  return true;
}
void DFlash2Runner::Draft(const ForwardDraftSpec& spec, ForwardDraftResult& result,
                          DFlash2Capture* cap) {
  EnqueueDraft(spec, cap);
  auto s = gemm_.stream();
  CheckCuda(cudaMemcpyAsync(&result, result_, sizeof(result), cudaMemcpyDeviceToHost, s));
  CheckCuda(cudaStreamSynchronize(s));
}
void DFlash2Runner::DraftDevice(const ForwardDraftSpec& spec) { EnqueueDraft(spec, nullptr); }
void DFlash2Runner::EnqueueDraft(const ForwardDraftSpec& spec, DFlash2Capture* cap) {
  ClearStoredContext();
  if (spec.anchor < 0 || spec.anchor >= V || spec.pos < 0 ||
      uint32_t(spec.pos) > kv_.max_full_seq_len)
    throw std::invalid_argument("invalid draft block");
  auto s = gemm_.stream();
  CheckCuda(cudaMemcpyAsync(spec_, &spec, sizeof(spec), cudaMemcpyHostToDevice, s));
  if (spec.use_cuda_graph && !cap) {
    if (!graph_) {
      cudaGraph_t source{};
      CheckCuda(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
      try {
        EnqueueBlock();
      } catch (...) {
        cudaStreamEndCapture(s, &source);
        if (source) cudaGraphDestroy(source);
        throw;
      }
      CheckCuda(cudaStreamEndCapture(s, &source));
      auto status = cudaGraphInstantiate(&graph_, source, 0);
      cudaGraphDestroy(source);
      CheckCuda(status);
    }
    CheckCuda(cudaGraphLaunch(graph_, s));
  } else
    RunBlock(spec_, cap);
}
void DFlash2Runner::RunBlock(const ForwardDraftSpec* spec, DFlash2Capture* cap,
                             SpecTreeMeta* tree) {
  ClearStoredContext();
  auto d_ctx = &spec->pos;
  auto s = gemm_.stream();
  ScratchWorkspace ws(scratch_);
  auto x = ws.Take<uint16_t>(8 * H), h = ws.Take<uint16_t>(8 * H);
  const auto& w = w_.draft;
  auto linear = [&](const void* src, const void* weight, void* dest, int m, int n, int k) {
    gemm_.Multiply(src, weight, dest, m, n, k, FLINT_BF16, FLINT_BF16, true);
  };
  auto norm = [&](const void* weight) {
    CheckCuda(flint_rmsnorm({x, weight, h, nullptr, 8, H, FLINT_BF16, FLINT_BF16}, s));
  };
  CheckCuda(flint_dflash2_embed_block(w_.embed_weight, w_.embed_norm_weight, x, s, &spec->anchor));
  if (cap) Copy(cap->embed_block, x, 8 * H * 2, s);
  norm(w.layers[0].input_layernorm);
  ScratchWorkspace layer(ws.rest);
  auto q = layer.Take<uint16_t>(8 * Q), k = layer.Take<uint16_t>(8 * K);
  auto gate = layer.Take<uint16_t>(8 * I), delta = layer.Take<uint16_t>(8 * 576);
  auto filtered = layer.Take<uint16_t>(8 * H);
  auto ss = layer.Take<float>(8 * (H / 16));
  auto scores_workspace = static_cast<float*>(layer.rest.device_ptr);
  const bool use_q4 = w.weights_q4 && (!cap || !w.layers[0].q_proj_fp8.data);
  const bool fuse_norm = (w.weights_fp8 || w.weights_q4) && !cap;
  for (int i = 0; i < 5; ++i) {
    const auto& l = w.layers[i];
    const auto& ql = w.layers_q4[i];
    if (fuse_norm && i)
      CheckCuda(flint_dflash2_conv_pre_norm(l.input_layernorm, ss, x, l.attention_kernel,
                                            l.attention_base, delta, filtered, s));
    else
      CheckCuda(
          flint_dflash2_conv_pre(h, l.attention_kernel, l.attention_base, delta, filtered, s));
    CheckCuda(use_q4 ? flint_dflash2_qkv_q4(filtered, ql.q_proj, ql.k_proj, ql.v_proj, l.q_norm,
                                            l.k_norm, q, k, Cache(i), d_ctx, s)
              : w.weights_fp8
                  ? flint_dflash2_qkv_fp8(filtered, l.q_proj_fp8, l.k_proj_fp8, l.v_proj_fp8,
                                          l.q_norm, l.k_norm, q, k, Cache(i), d_ctx, s)
                  : flint_dflash2_qkv(filtered, l.q_proj, l.k_proj, l.v_proj, l.q_norm, l.k_norm, q,
                                      k, Cache(i), d_ctx, s));
    CheckCuda(flint_dflash2_block_attention(Cache(i), q, gate, scores_workspace, layer.rest.bytes,
                                            0, s, d_ctx));
    CheckCuda(use_q4 ? flint_dflash2_conv_post_q4(gate, ql.o_proj, false, l.attention_base, delta,
                                                  x, ss, s)
              : w.weights_fp8 ? flint_dflash2_conv_post_fp8(gate, l.o_proj_fp8, false,
                                                            l.attention_base, delta, x, ss, s)
                              : flint_dflash2_conv_post(gate, l.o_proj, false, l.attention_base,
                                                        delta, x, ss, s));
    if (fuse_norm)
      CheckCuda(flint_dflash2_conv_pre_norm(l.post_attention_layernorm, ss, x, l.mlp_kernel,
                                            l.mlp_base, delta, filtered, s));
    else {
      CheckCuda(flint_dflash2_apply_norm(x, l.post_attention_layernorm, ss, h, s));
      CheckCuda(flint_dflash2_conv_pre(h, l.mlp_kernel, l.mlp_base, delta, filtered, s));
    }
    CheckCuda(use_q4 ? flint_dflash2_gate_up_q4(filtered, ql.gate_proj, ql.up_proj, gate, s)
              : w.weights_fp8
                  ? flint_dflash2_gate_up_fp8(filtered, l.gate_proj_fp8, l.up_proj_fp8, gate, s)
                  : flint_dflash2_gate_up(filtered, l.gate_proj, l.up_proj, gate, s));
    CheckCuda(
        use_q4 ? flint_dflash2_conv_post_q4(gate, ql.down_proj, true, l.mlp_base, delta, x, ss, s)
        : w.weights_fp8
            ? flint_dflash2_conv_post_fp8(gate, l.down_proj_fp8, true, l.mlp_base, delta, x, ss, s)
            : flint_dflash2_conv_post(gate, l.down_proj, true, l.mlp_base, delta, x, ss, s));
    const void* next_norm = i == 4 ? w.norm : w.layers[i + 1].input_layernorm;
    if (cap) Copy(cap->layer_out[i], x, 8 * H * 2, s);
    if (cap && cap->reference_layer_out[i]) {
      Copy(x, cap->reference_layer_out[i], 8 * H * 2, s);
      norm(next_norm);
    } else if (!fuse_norm || i == 4) {
      CheckCuda(flint_dflash2_apply_norm(x, next_norm, ss, h, s));
    }
  }
  if (cap) Copy(cap->head_hidden, h, 8 * H * 2, s);
  auto proj = ws.Take<uint16_t>(7 * R);
  const auto u = w.unembed_fp8.data ? w.unembed_fp8 : w_.unembed_fp8;
  auto unary = ws.Take<float>(7 * 16), scores = ws.Take<float>(7 * 16 * 16);
  if (!cap && w.unembed_q2.data && u.data) {
    auto coarse = ws.Take<char>(flint_unembed_q2_scratch_bytes(V));
    CheckCuda(
        flint_dflash2_unembed_q2_rerank(h + H, w.unembed_q2, u, V, coarse, result_, unary, s));
    linear(h + H, w.projection, proj, 7, R, H);
    CheckCuda(flint_dflash2_edges_walk(proj, w.predecessor, w.successor, spec, result_, unary,
                                       scores, s, tree));
  } else {
    auto raw = ws.Take<uint16_t>(7 * V);
    if (u.data)
      CheckCuda(flint_unembed_fp8(h + H, u, raw, 7, V, s));
    else
      linear(h + H, w_.unembed_weight, raw, 7, V, H);
    linear(h + H, w.projection, proj, 7, R, H);
    auto scratch = ws.Take<uint64_t>(flint_dflash2_topk_scratch_words());
    CheckCuda(flint_dflash2_select(raw, proj, w.predecessor, w.successor, spec, result_, scratch,
                                   unary, scores, s, cap ? nullptr : tree));
  }
  if (cap) {
    Copy(cap->unary, unary, 7 * 16 * sizeof(float), s);
    Copy(cap->scores, scores, 7 * 16 * 16 * sizeof(float), s);
  }
}
void DFlash2Runner::EnqueueBlockPair(DFlash2Runner& a, DFlash2Runner& b,
                                     const ForwardDraftSpec* spec_a, const ForwardDraftSpec* spec_b,
                                     SpecTreeMeta* tree_a, SpecTreeMeta* tree_b) {
  const auto& w = a.w_.draft;
  const auto u = w.unembed_fp8.data ? w.unembed_fp8 : a.w_.unembed_fp8;
  if (!w.weights_q4 || !w.unembed_q2.data || !u.data) {
    a.EnqueueBlockAt(spec_a, tree_a);
    b.EnqueueBlockAt(spec_b, tree_b);
    return;
  }
  a.ClearStoredContext();
  b.ClearStoredContext();
  auto s = a.gemm_.stream();
  const int32_t* d_ctx[2] = {&spec_a->pos, &spec_b->pos};
  ScratchWorkspace ws(a.scratch_);
  auto x0 = ws.Take<uint16_t>(8 * H), x1 = ws.Take<uint16_t>(8 * H);
  auto h0 = ws.Take<uint16_t>(8 * H), h1 = ws.Take<uint16_t>(8 * H);
  CheckCuda(
      flint_dflash2_embed_block(a.w_.embed_weight, a.w_.embed_norm_weight, x0, s, &spec_a->anchor));
  CheckCuda(
      flint_dflash2_embed_block(a.w_.embed_weight, a.w_.embed_norm_weight, x1, s, &spec_b->anchor));
  CheckCuda(flint_rmsnorm(
      {x0, w.layers[0].input_layernorm, h0, nullptr, 8, H, FLINT_BF16, FLINT_BF16}, s));
  CheckCuda(flint_rmsnorm(
      {x1, w.layers[0].input_layernorm, h1, nullptr, 8, H, FLINT_BF16, FLINT_BF16}, s));
  ScratchWorkspace layer(ws.rest);
  auto q0 = layer.Take<uint16_t>(8 * Q), q1 = layer.Take<uint16_t>(8 * Q);
  auto k0 = layer.Take<uint16_t>(8 * K), k1 = layer.Take<uint16_t>(8 * K);
  auto gate0 = layer.Take<uint16_t>(8 * I), gate1 = layer.Take<uint16_t>(8 * I);
  auto delta0 = layer.Take<uint16_t>(8 * 576), delta1 = layer.Take<uint16_t>(8 * 576);
  auto filtered0 = layer.Take<uint16_t>(8 * H), filtered1 = layer.Take<uint16_t>(8 * H);
  auto ss0 = layer.Take<float>(8 * (H / 16)), ss1 = layer.Take<float>(8 * (H / 16));
  auto scores_workspace = static_cast<float*>(layer.rest.device_ptr);

  for (int i = 0; i < 5; ++i) {
    const auto& l = w.layers[i];
    const auto& ql = w.layers_q4[i];
    if (i) {
      CheckCuda(flint_dflash2_conv_pre_norm(l.input_layernorm, ss0, x0, l.attention_kernel,
                                            l.attention_base, delta0, filtered0, s));
      CheckCuda(flint_dflash2_conv_pre_norm(l.input_layernorm, ss1, x1, l.attention_kernel,
                                            l.attention_base, delta1, filtered1, s));
    } else {
      CheckCuda(
          flint_dflash2_conv_pre(h0, l.attention_kernel, l.attention_base, delta0, filtered0, s));
      CheckCuda(
          flint_dflash2_conv_pre(h1, l.attention_kernel, l.attention_base, delta1, filtered1, s));
    }
    CheckCuda(flint_dflash2_qkv_q4_c2(filtered0, filtered1, ql.q_proj, ql.k_proj, ql.v_proj,
                                      l.q_norm, l.k_norm, q0, q1, k0, k1, a.Cache(i), b.Cache(i),
                                      d_ctx[0], d_ctx[1], s));
    CheckCuda(flint_dflash2_block_attention(a.Cache(i), q0, gate0, scores_workspace,
                                            layer.rest.bytes, 0, s, d_ctx[0]));
    CheckCuda(flint_dflash2_block_attention(b.Cache(i), q1, gate1, scores_workspace,
                                            layer.rest.bytes, 0, s, d_ctx[1]));
    CheckCuda(flint_dflash2_conv_post_q4_c2(gate0, gate1, ql.o_proj, false, l.attention_base,
                                            delta0, delta1, x0, x1, ss0, ss1, s));
    CheckCuda(flint_dflash2_conv_pre_norm(l.post_attention_layernorm, ss0, x0, l.mlp_kernel,
                                          l.mlp_base, delta0, filtered0, s));
    CheckCuda(flint_dflash2_conv_pre_norm(l.post_attention_layernorm, ss1, x1, l.mlp_kernel,
                                          l.mlp_base, delta1, filtered1, s));
    CheckCuda(flint_dflash2_gate_up_q4_c2(filtered0, filtered1, ql.gate_proj, ql.up_proj, gate0,
                                          gate1, s));
    CheckCuda(flint_dflash2_conv_post_q4_c2(gate0, gate1, ql.down_proj, true, l.mlp_base, delta0,
                                            delta1, x0, x1, ss0, ss1, s));
    if (i == 4) {
      CheckCuda(flint_dflash2_apply_norm(x0, w.norm, ss0, h0, s));
      CheckCuda(flint_dflash2_apply_norm(x1, w.norm, ss1, h1, s));
    }
  }

  auto proj0 = ws.Take<uint16_t>(7 * R), proj1 = ws.Take<uint16_t>(7 * R);
  auto unary0 = ws.Take<float>(7 * 16), unary1 = ws.Take<float>(7 * 16);
  auto scores0 = ws.Take<float>(7 * 16 * 16), scores1 = ws.Take<float>(7 * 16 * 16);
  size_t slot_bytes = (flint_unembed_q2_scratch_bytes(V) + 255) & ~size_t(255);
  auto coarse = ws.Take<char>(2 * slot_bytes);
  CheckCuda(flint_dflash2_unembed_q2_rerank_c2(h0 + H, h1 + H, w.unembed_q2, u, V, coarse,
                                               a.result_, b.result_, unary0, unary1, s));
  a.gemm_.Multiply(h0 + H, w.projection, proj0, 7, R, H, FLINT_BF16, FLINT_BF16, true);
  a.gemm_.Multiply(h1 + H, w.projection, proj1, 7, R, H, FLINT_BF16, FLINT_BF16, true);
  CheckCuda(flint_dflash2_edges_walk(proj0, w.predecessor, w.successor, spec_a, a.result_, unary0,
                                     scores0, s, tree_a));
  CheckCuda(flint_dflash2_edges_walk(proj1, w.predecessor, w.successor, spec_b, b.result_, unary1,
                                     scores1, s, tree_b));
}
}  // namespace flint
