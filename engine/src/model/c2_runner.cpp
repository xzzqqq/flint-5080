#include "model/c2_runner.h"

#include <cuda_runtime.h>

#include <map>
#include <tuple>

#include "common/cuda_check.h"
#include "common/splitmix64.h"
#include "loader/kv_layout.h"
#include "loader/scratch_workspace.h"
#include "model/submodules.h"
#include "model/visit_plan.h"
#include "ops/attention_ops.h"
#include "ops/exl3_dense_ops.h"
#include "ops/norm_ops.h"
#include "ops/small_bf16_ops.h"
#include "ops/spec_rollback.h"
#include "ops/spec_tree.h"
#include "ops/unembed_fp8_ops.h"

namespace flint {
namespace {
using namespace model;
struct Input {
  ForwardDraftSpec draft;
  SpecVerifyInput verify;
};
constexpr size_t kGemmWorkspace = 4 << 20;
struct alignas(256) Packet {
  std::array<Input, 2> in;
  std::array<int, 2> ar_ids;
  std::array<SpecVerifyOutput, 2> out;
  std::array<SpecTreeMeta, 2> tree;
  std::array<SpecAcceptPath, 2> path;
  alignas(256) int ids[2 * kDraftBlockSize], next[2 * kDraftBlockSize];
};
// These buffers stay live through both host-side shortened commits. Every other
// activation, including the verifier's sort workspace, is reused on the ordered stream.
struct alignas(256) Trace {
  uint16_t taps[kDraftBlockSize * 4 * kHiddenSize];
  uint16_t backup[kDraftBlockSize * 2 * kNumSwaVisits * kKvDim];
  float kv[(3 + kDraftBlockSize) * 2 * kNumLogicalVisits * kKvDim];
  float sub[(3 + kDraftBlockSize) * 2 * kNumLogicalVisits * kHiddenSize];
};
struct Graph {
  cudaGraphExec_t exec{};
  ~Graph() {
    if (exec) cudaGraphExecDestroy(exec);
  }
};
struct PinnedFree {
  void operator()(void* p) const { cudaFreeHost(p); }
};
template <class T>
auto Pinned(size_t count) {
  T* ptr;
  CheckCuda(cudaHostAlloc(&ptr, count * sizeof(T), cudaHostAllocDefault));
  return std::unique_ptr<T, PinnedFree>(ptr);
}
DenseProjection Projection(const Exl3MatrixView& m, const void* x, void* y) {
  return {m.trellis, m.suh, m.svh, x, y};
}
void DenseWorkspace(DenseMmaParams& p, ScratchWorkspace ws, int matrices, int k, int n) {
  p.fragments = ws.Take<uint16_t>(flint_dense_fragment_rows(p.rows) * matrices * k);
  p.partials = ws.Take<float>(p.rows * flint_dense_mma_splits(p.rows, k) * n);
}
}  // namespace

struct C2BatchRunner::Impl {
  const ModelWeightsView& w;
  std::array<KvStateArenaView, 2> kv;
  std::array<DFlash2Runner*, 2> draft;
  VisitPlan plan;
  cudaStream_t stream;
  ScratchWorkspace activations;
  Gemm gemm;
  Packet* device;
  std::unique_ptr<Packet, PinnedFree> host;
  std::unique_ptr<float, PinnedFree> host_logits;
  float* logits;
  int *ids, *next;
  uint16_t* taps[2]{};
  Trace* traces[2]{};
  std::array<bool, 2> last_used_tree{};
  ForwardGraphStats stats{};
  using Key = std::tuple<int, SpecSampleMode, SpecSampleMode>;
  std::map<Key, Graph> graphs;

  Impl(const ModelWeightsView& weights, std::array<KvStateArenaView, 2> views,
       std::array<DFlash2Runner*, 2> drafts, ScratchArenaView scratch, float* scores,
       cudaStream_t s, bool match)
      : w(weights),
        kv(views),
        draft(drafts),
        plan(BuildVisitPlan(w.config)),
        stream(s),
        activations(scratch),
        gemm(s, activations.Take<char>(kGemmWorkspace), kGemmWorkspace, match),
        device(activations.Take<Packet>(1)),
        host(Pinned<Packet>(1)),
        host_logits(Pinned<float>(2 * kUnpaddedVocabSize)),
        logits(scores),
        ids(device->ids),
        next(device->next) {
    for (int b = 0; b < 2; ++b) {
      if (!draft[b]) continue;
      traces[b] = activations.Take<Trace>(1);
      taps[b] = traces[b]->taps;
    }
  }

  template <class Body>
  void Run(Key key, bool graph, Body body) {
    if (!graph) return body();
    auto& slot = graphs[key];
    if (!slot.exec) {
      cudaGraph_t source{};
      CheckCuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
      try {
        body();
      } catch (...) {
        cudaStreamEndCapture(stream, &source);
        if (source) cudaGraphDestroy(source);
        throw;
      }
      CheckCuda(cudaStreamEndCapture(stream, &source));
      auto status = cudaGraphInstantiate(&slot.exec, source, 0);
      cudaGraphDestroy(source);
      CheckCuda(status);
      ++stats.captures;
    }
    CheckCuda(cudaGraphLaunch(slot.exec, stream));
    ++stats.launches;
  }
  const int* Position(int b) const { return &device->in[b].draft.pos; }
  void Attention(VisitPlanEntry visit, ScratchWorkspace ws, int len, bool record, uint16_t* x,
                 int stride, uint16_t* y, std::array<const SpecTreeMeta*, 2> trees);
  void Forward(int len, bool record, bool return_logits,
               std::array<const SpecTreeMeta*, 2> trees = {});
  void SpecBody(int len, std::array<SpecSampleMode, 2> mode);
};

void C2BatchRunner::Impl::Attention(VisitPlanEntry visit, ScratchWorkspace ws, int len, bool record,
                                    uint16_t* x, int stride, uint16_t* y,
                                    std::array<const SpecTreeMeta*, 2> trees) {
  const int t = 2 * len;
  const auto& l = w.layers[visit.physical_layer];
  const bool full = visit.is_full_attention;
  if (gemm.match_batched_reductions()) {
    // The diagnostic EXL3 path changes its split-K reduction above eight rows.
    // Keep the reference projection shapes as well as the reference convolutions.
    for (int b = 0; b < 2; ++b) {
      const auto offset = b * len * kHiddenSize;
      auto* trace = record ? traces[b]->kv + 2 * visit.visit_idx * (3 + len) * kKvDim : nullptr;
      AttentionBatch batch{x + offset,
                           x + stride + offset,
                           x + 2 * stride + offset,
                           y + offset,
                           len,
                           0,
                           visit,
                           Position(b),
                           trace};
      (full ? RunFullAttention : RunSlidingAttention)(gemm, ws.rest, l, kv[b], batch);
    }
    return;
  }
  const bool dense = l.q_proj.trellis_segmented;
  auto q = ws.Take<uint16_t>(t * kQDim), gate = ws.Take<uint16_t>(t * kQDim);
  auto pk = ws.Take<uint16_t>(t * kKvDim), pv = ws.Take<uint16_t>(t * kKvDim);
  auto attended = ws.Take<uint16_t>(t * kQDim);
  if (dense) {
    DenseMmaParams p{
        .matrix = {Projection(l.q_proj, x, q), Projection(l.k_proj, x + stride, pk),
                   Projection(l.v_proj, x + 2 * stride, pv), Projection(l.o_gate_proj, x, gate)},
        .output_trellis = l.o_proj.trellis,
        .rows = t};
    DenseWorkspace(p, ws, 4, kHiddenSize, 2 * (kQDim + kKvDim));
    CheckCuda(flint_dense_qkvg(p, stream));
  } else {
    RunExl3Linear(gemm, ws.rest, l.q_proj, x, q, t);
    RunExl3Linear(gemm, ws.rest, l.k_proj, x + stride, pk, t);
    RunExl3Linear(gemm, ws.rest, l.v_proj, x + 2 * stride, pv, t);
    RunExl3Linear(gemm, ws.rest, l.o_gate_proj, x, gate, t);
  }
  for (int b = 0; b < 2; ++b) {
    auto work = ws;
    const int row = b * len;
    auto qin = x + row * kHiddenSize;
    auto query = q + row * kQDim;
    auto key = work.Take<uint16_t>(len * kKvDim), value = work.Take<uint16_t>(len * kKvDim);
    auto bias = work.Take<uint16_t>(len * kNumQHeads * kRelExtent);
    auto sink = work.Take<uint16_t>(len * kNumQHeads);
    auto pos = Position(b);
    FusedQkvPrepParams prep{
        .q = query, .q_scale = l.q_l2_clip_scale, .full = full, .d_pos = pos, .tree = trees[b]};
    for (int j = 0; j < 2; ++j) {
      int plane = 2 * visit.visit_idx + j;
      prep.kv[j] = {(j ? pv : pk) + row * kKvDim,
                    full ? (j ? l.v_static_w : l.k_static_w) : (j ? l.v_sconv : l.k_sconv),
                    nullptr,
                    VisitKvConvState(kv[b], visit.visit_idx, j),
                    j ? value : key,
                    len,
                    kKvDim,
                    FLINT_BF16,
                    FLINT_BF16,
                    record ? traces[b]->kv + plane * (3 + len) * kKvDim : nullptr};
    }
    if (full) {
      auto tmp = work;
      prep.delta_splits = flint_kv_weight_splits(len);
      auto parts = tmp.Take<float>(2 * prep.delta_splits * len * kDynConvProjDim);
      CheckCuda(flint_kv_weight_proj_fused(
          {{qin + stride, qin + 2 * stride}, {l.k_weight_proj, l.v_weight_proj}, parts, len},
          stream));
      prep.delta_parts = parts;
    }
    CheckCuda(flint_fused_qkv_prep(prep, stream));
    auto tmp = work;
    CheckCuda(
        flint_attn_rel_sink_fused({qin, l.wr_du, l.attn_sink_proj, l.rel_l2_clip_scale,
                                   l.rel_logits_proj, bias, sink, len, full, 0, 0, pos, trees[b]},
                                  tmp.Take<char>(flint_attn_rel_sink_scratch_bytes(len)), stream));
    auto scores = [&](int splits) {
      return splits == 1 ? nullptr
                         : work.Take<float>(splits * len * kNumQHeads * FLINT_ATTENTION_PARTIAL);
    };
    auto out = attended + row * kQDim;
    if (full && kv[b].full_kv_format == FLINT_KV_NVFP4) {
      auto [ck, cv, sk, sv, cap] = VisitFullKvNvfp4(kv[b], visit.kv_slot_idx);
      CheckCuda(flint_kv_cache_write_nvfp4({key, value, ck, cv, sk, sv, len, 0, cap, pos}, stream));
      CheckCuda(flint_attention_forward_nvfp4(
          {query, ck, cv, sk, sv, bias, sink, out, scores(flint_attention_nvfp4_splits(len, cap)),
           len, 0, cap, pos, 0, false, trees[b]},
          stream));
    } else {
      auto [ck, cv, cap] = VisitKvCache(kv[b], visit);
      CheckCuda(
          flint_attention_forward({query, ck, cv, bias, sink, out,
                                   scores(flint_target_attention_splits(cap, len, !full, false)),
                                   len, 0, cap, !full, pos, key, value, 0, false, trees[b]},
                                  stream));
      CheckCuda(flint_kv_cache_write({key, value, ck, cv, len, 0, cap, !full, pos}, stream));
    }
  }
  if (dense) {
    DenseMmaParams p{.matrix = {Projection(l.o_proj, attended, y)}, .gate = gate, .rows = t};
    DenseWorkspace(p, ws, 1, kQDim, kHiddenSize);
    CheckCuda(flint_dense_output(p, stream));
  } else {
    CheckCuda(flint_gated_mul_sigmoid({attended, gate, attended, t * kQDim}, stream));
    RunExl3Linear(gemm, ws.rest, l.o_proj, attended, y, t);
  }
}

void C2BatchRunner::Impl::Forward(int len, bool record, bool return_logits,
                                  std::array<const SpecTreeMeta*, 2> trees) {
  auto ws = activations;
  constexpr int h = kHiddenSize;
  const int t = 2 * len, n = t * h;
  const bool fast = !gemm.match_batched_reductions();
  auto hidden = ws.Take<uint16_t>(n), carry = ws.Take<uint16_t>(kCarryPlanes * n);
  auto normalized = ws.Take<uint16_t>(3 * n), tmp = ws.Take<uint16_t>(n);
  auto partial = ws.Take<float>(n), attn = ws.Take<float>(3 * n), messages = ws.Take<float>(4 * n);
  auto attn_inv = ws.Take<float>(3 * t), msg_inv = ws.Take<float>(4 * t);
  auto queries = fast ? nullptr : ws.Take<float>(4 * h);
  auto block = [&](int i) { return carry + i * n; };
  auto copy = [&](void* dst, const void* src) {
    CheckCuda(cudaMemcpyAsync(dst, src, n * sizeof(uint16_t), cudaMemcpyDeviceToDevice, stream));
  };
  auto tap = [&](int i) {
    for (int b = 0; b < 2; ++b)
      if (taps[b])
        CheckCuda(cudaMemcpy2DAsync(taps[b] + i * h, 4 * h * sizeof(uint16_t), hidden + b * len * h,
                                    h * sizeof(uint16_t), h * sizeof(uint16_t), len,
                                    cudaMemcpyDeviceToDevice, stream));
  };
  auto norm = [&](const void* x, FlintType type, const void* weight, uint16_t* dst) {
    CheckCuda(flint_rmsnorm({x, weight, dst, nullptr, t, h, type, FLINT_BF16}, stream));
  };
  auto aggregate = [&](const uint16_t* blocks, int nb, const void* x, FlintType type,
                       const float* query, int nq, float* result, float* inv,
                       uint16_t* normalized_out, std::array<const void*, 3> norms = {},
                       int cross = -1) {
    ResidualParams p{blocks, x, query, result, nb, t, h, nq, FLINT_BF16, type};
    if (fast) {
      CheckCuda(flint_block_residual_fast({p,
                                           w.cross_pass_queries,
                                           w.cross_pass_kv_queries,
                                           cross,
                                           {norms[0], norms[1], norms[2]},
                                           normalized_out,
                                           inv},
                                          nullptr, stream));
    } else {
      if (normalized_out) p.y = attn;
      CheckCuda(flint_block_residual_fused(p, 1, stream));
      if (normalized_out)
        for (int i = 0; i < nq; ++i)
          norm(attn + i * n, FLINT_F32, norms[i], normalized_out + i * n);
    }
  };

  CheckCuda(cudaMemsetAsync(carry, 0, kCarryPlanes * n * sizeof(uint16_t), stream));
  CheckCuda(
      flint_embed_rmsnorm({w.embed_weight, w.embed_norm_weight, hidden,
                           record ? ids : device->ar_ids.data(), t, h, FLINT_BF16, FLINT_BF16},
                          stream));
  int count = 0;
  for (auto visit : plan) {
    const auto& l = w.layers[visit.physical_layer];
    if (visit.is_loop_pass_start) {
      copy(block(6), hidden);
      copy(block(7), block(2));
      copy(hidden, block(4));
      copy(block(0), block(5));
      count = 1;
    }
    if (visit.draft_tap_idx >= 0) tap(visit.draft_tap_idx);
    const int nq = visit.is_full_attention ? 3 : 1;
    std::array<const void*, 3> norms{nq == 1 ? l.attn_norm : l.q_input_norm, l.k_input_norm,
                                     l.v_input_norm};
    auto gates = [&](int first, int ng) {
      MessageGateFusedParams p{.num_gates = ng, .tokens = t};
      for (int i = 0; i < ng; ++i) {
        const int row = ng == 1 || nq == 1 ? 0 : i, gate = first + i;
        const auto& c = l.controllers[gate];
        auto scale = ng == 1 ? l.mlp_norm : norms[row];
        if (fast) {
          p.gates[i] = {
              attn + row * n,    messages + gate * n, attn_inv + row * t, msg_inv + gate * t,
              c.down_weight,     c.forget_weight,     c.gain_weight,      scale,
              normalized + i * n};
        } else {
          // The attention partial is still live at the MLP gate.
          RunMessageGate(gemm, ws.rest, c, attn + row * n, messages + gate * n,
                         ng == 1 ? attn : partial, t);
          norm(ng == 1 ? attn : partial, FLINT_F32, scale, normalized + i * n);
        }
      }
      if (fast) {
        auto scratch = ws;
        CheckCuda(flint_message_gate_fused(
            p, scratch.Take<char>(flint_message_gate_scratch_bytes(ng, t)), stream));
      }
    };
    if (!visit.physical_layer)
      norm(hidden, FLINT_BF16, l.attn_norm, normalized);
    else if (!visit.has_messages)
      aggregate(carry, count, hidden, FLINT_BF16, l.attn_query, nq, nullptr, nullptr, normalized,
                norms);
    else {
      aggregate(carry, count, hidden, FLINT_BF16, l.attn_query, nq, attn, attn_inv, nullptr);
      int cross = visit.physical_layer - w.config.loop_core_start;
      if (!fast)
        CheckCuda(flint_merge_cross_pass_queries(
            {w.cross_pass_queries, w.cross_pass_kv_queries, queries, cross, h}, stream));
      aggregate(block(7), 1, block(6), FLINT_BF16, queries, 4, messages, msg_inv, nullptr, {},
                cross);
      gates(0, 3);
    }
    Attention(visit, ws, len, record, normalized, visit.has_messages || nq == 3 ? n : 0, tmp,
              trees);
    auto conv = [&](int sublayer) {
      bool boundary = !sublayer && visit.is_block_boundary;
      for (int b = 0; b < 2; ++b) {
        int offset = b * len * h;
        ConvParams p{
            tmp + offset,
            sublayer ? l.mlp_sconv : l.attn_sconv,
            nullptr,
            VisitSublayerConvState(kv[b], visit.visit_idx, sublayer),
            tmp + offset,
            len,
            h,
            FLINT_BF16,
            FLINT_BF16,
            record ? traces[b]->sub + (2 * visit.visit_idx + sublayer) * (3 + len) * h : nullptr};
        if (fast)
          CheckCuda(flint_fused_sublayer_sconv(
              {p, hidden + offset, partial + offset, boundary ? block(count) + offset : nullptr,
               sublayer, trees[b]},
              stream));
        else
          CheckCuda(flint_static_sconv(p, stream));
      }
      if (!fast) {
        if (sublayer)
          CheckCuda(flint_add_residual(partial, tmp, hidden, n, FLINT_BF16, stream));
        else {
          CheckCuda(flint_cast({tmp, partial, n, FLINT_BF16, FLINT_F32}, stream));
          if (boundary)
            copy(block(count), hidden);
          else
            CheckCuda(flint_add_residual(partial, hidden, partial, n, FLINT_F32, stream));
        }
      }
      if (boundary) ++count;
    };
    conv(0);
    if (visit.has_messages) {
      aggregate(carry, count, partial, FLINT_F32, l.mlp_query, 1, attn, attn_inv, nullptr);
      gates(3, 1);
    } else
      aggregate(carry, count, partial, FLINT_F32, l.mlp_query, 1, nullptr, nullptr, normalized,
                {l.mlp_norm});
    auto experts = w.expert_table + visit.physical_layer * 2 * kNumExperts;
    // The diagnostic grouped kernel also changes its reduction for batches over eight.
    int group = !fast && t > kDraftBlockSize ? len : t;
    for (int row = 0; row < t; row += group)
      RunSparseMoeBlock(gemm, ws.rest, l, normalized + row * h, tmp + row * h, group,
                        reinterpret_cast<const ExpertProjection*>(experts));
    conv(1);
    if (visit.is_prologue_end) {
      copy(block(4), hidden);
      copy(block(5), carry);
    }
  }
  aggregate(carry, count, hidden, FLINT_BF16, w.output_query, 1, nullptr, nullptr, hidden,
            {w.final_norm_weight});
  tap(3);
  int vocab = w.config.unpadded_vocab_size;
  auto rounded = ws.Take<uint16_t>(t * vocab);
  if (w.unembed_fp8.data)
    CheckCuda(flint_unembed_fp8(hidden, w.unembed_fp8, rounded, t, vocab, stream));
  else {
    const int rows = fast ? t : len;
    for (int row = 0; row < t; row += rows)
      gemm.Multiply(hidden + row * h, w.unembed_weight, rounded + row * vocab, rows, vocab, h,
                    FLINT_BF16, FLINT_BF16, true);
  }
  CheckCuda(
      flint_logit_softcap_argmax({rounded, return_logits ? logits : nullptr, next, t, vocab, vocab,
                                  FLINT_BF16, ws.Take<HeadWinner>(t * FLINT_HEAD_BLOCKS)},
                                 stream));
}

void C2BatchRunner::Impl::SpecBody(int len, std::array<SpecSampleMode, 2> mode) {
  bool need_logits = mode[0] != SPEC_SAMPLE_GREEDY || mode[1] != SPEC_SAMPLE_GREEDY;
  std::array<SpecTreeMeta*, 2> trees{};
  std::array<SpecAcceptPath*, 2> paths{};
  for (int b = 0; b < 2; ++b) {
    if (len == kDraftBlockSize && mode[b] == SPEC_SAMPLE_GREEDY &&
        !gemm.match_batched_reductions()) {
      trees[b] = &device->tree[b];
      paths[b] = &device->path[b];
    }
  }
  DFlash2Runner::EnqueueBlockPair(*draft[0], *draft[1], &device->in[0].draft, &device->in[1].draft,
                                  trees[0], trees[1]);
  for (int b = 0; b < 2; ++b) {
    CheckCuda(flint_spec_prepare_verify_ids(&device->in[b].draft.anchor, draft[b]->device_result(),
                                            ids + b * len, len, stream));
    CheckCuda(
        flint_swa_kv_backup_device(kv[b].swa_kv, traces[b]->backup, Position(b), len, stream));
  }
  Forward(len, true, need_logits, {trees[0], trees[1]});
  for (int b = 0; b < 2; ++b) {
    auto& out = device->out[b];
    int vocab = w.config.unpadded_vocab_size;
    auto scratch = activations.rest;
    CheckCuda(flint_spec_verify_accept_tree(
        draft[b]->device_result(), next + b * len, need_logits ? logits + b * len * vocab : nullptr,
        &device->in[b].verify, &out, trees[b], paths[b], scratch.device_ptr, scratch.bytes, len,
        vocab, mode[b], stream));
  }
  for (int b = 0; b < 2; ++b) {
    auto& out = device->out[b];
    auto accepted = &out.accepted_draft_count, error = &out.error_code;
    if (paths[b]) {
      CheckCuda(flint_swa_kv_commit_tree_device(kv[b].swa_kv, traces[b]->backup, Position(b), len,
                                                accepted, error, paths[b], stream));
      if (kv[b].full_kv_format == FLINT_KV_NVFP4)
        CheckCuda(flint_full_kv_commit_tree_nvfp4_device(kv[b].full_kv, FullKvStride(kv[b]),
                                                         kv[b].full_kv_token_offset, Position(b),
                                                         len, accepted, error, paths[b], stream));
      else
        CheckCuda(flint_full_kv_commit_tree_bf16_device(kv[b].full_kv, FullKvStride(kv[b]),
                                                        kv[b].full_kv_token_offset, Position(b),
                                                        len, accepted, error, paths[b], stream));
      CheckCuda(flint_sconv_commit_tree_device(traces[b]->kv, kv[b].kv_conv_state,
                                               2 * kNumLogicalVisits, kKvDim, len, accepted, error,
                                               paths[b], stream));
      CheckCuda(flint_sconv_commit_tree_device(traces[b]->sub, kv[b].sublayer_conv_state,
                                               2 * kNumLogicalVisits, kHiddenSize, len, accepted,
                                               error, paths[b], stream));
      draft[b]->EnqueueStoreContextDevice(taps[b], len, Position(b), accepted, error, paths[b]);
    } else {
      CheckCuda(flint_swa_kv_restore_device(kv[b].swa_kv, traces[b]->backup, Position(b), len,
                                            accepted, error, stream));
      CheckCuda(flint_sconv_commit_trace_device(traces[b]->kv, kv[b].kv_conv_state,
                                                2 * kNumLogicalVisits, kKvDim, len, accepted, error,
                                                stream));
      CheckCuda(flint_sconv_commit_trace_device(traces[b]->sub, kv[b].sublayer_conv_state,
                                                2 * kNumLogicalVisits, kHiddenSize, len, accepted,
                                                error, stream));
      draft[b]->EnqueueStoreContextDevice(taps[b], len, Position(b), accepted, error);
    }
  }
}

size_t C2BatchRunner::SpecScratchBytes(uint32_t verify_len) {
  // 16 MiB covers the narrow target activations. Filtered
  // verification reuses this region and includes a toolkit-dependent CUB workspace.
  auto verify = flint_spec_verify_scratch_bytes(verify_len, kUnpaddedVocabSize,
                                                SPEC_SAMPLE_STOCHASTIC_FILTERED);
  if (!verify) throw std::runtime_error("could not size C2 verification scratch");
  return kGemmWorkspace + sizeof(Packet) + 2 * sizeof(Trace) +
         std::max(size_t{16} << 20, (verify + 255) & ~size_t{255});
}
C2BatchRunner::C2BatchRunner(const ModelWeightsView& w, std::array<KvStateArenaView, 2> kv,
                             std::array<DFlash2Runner*, 2> draft, ScratchArenaView scratch,
                             float* logits, cudaStream_t s, bool match)
    : impl_(std::make_unique<Impl>(w, kv, draft, scratch, logits, s, match)) {
  *impl_->host = {};
}
C2BatchRunner::~C2BatchRunner() = default;
ForwardGraphStats C2BatchRunner::graph_stats() const { return impl_->stats; }

std::array<SpecVerifyOutput, 2> C2BatchRunner::RunSpecRound(
    const std::array<SpecVerifyInput, 2>& in, std::array<SpecSampleMode, 2> mode, uint32_t len,
    bool graph) {
  auto& c = *impl_;
  for (int b = 0; b < 2; ++b) {
    auto v = in[b];
    if (!c.draft[b] || len < 2 || len > kDraftBlockSize || v.verify_len != len || v.pos < 0 ||
        uint64_t(v.pos) + len > c.kv[b].max_full_seq_len)
      throw std::invalid_argument("invalid C2 verification range");
    auto& packet = c.host->in[b];
    packet.draft = {v.anchor, v.pos, v.temperature, v.seed};
    if (v.temperature > 0) v.seed += kDraftTokens * kSplitMixIncrement;
    packet.verify = v;
  }
  CheckCuda(cudaMemcpyAsync(c.device, c.host.get(), sizeof(c.host->in), cudaMemcpyHostToDevice,
                            c.stream));
  c.Run({len, mode[0], mode[1]}, graph, [&] { c.SpecBody(len, mode); });
  CheckCuda(cudaMemcpyAsync(&c.host->out, &c.device->out, sizeof(c.host->out),
                            cudaMemcpyDeviceToHost, c.stream));
  for (int b = 0; b < 2; ++b) {
    c.last_used_tree[b] = (len == kDraftBlockSize && mode[b] == SPEC_SAMPLE_GREEDY &&
                           !c.gemm.match_batched_reductions());
    if (c.last_used_tree[b])
      CheckCuda(cudaMemcpyAsync(&c.host->path[b], &c.device->path[b], sizeof(SpecAcceptPath),
                                cudaMemcpyDeviceToHost, c.stream));
  }
  CheckCuda(cudaStreamSynchronize(c.stream));
  return c.host->out;
}

void C2BatchRunner::RollbackShortened(int b, uint32_t pos, uint32_t len, uint32_t committed,
                                      uint32_t graph_committed) {
  auto& c = *impl_;
  auto& kv = c.kv.at(b);
  auto trace = c.traces[b];
  if (!trace || !len || len > kDraftBlockSize || committed > graph_committed ||
      graph_committed > len)
    throw std::invalid_argument("invalid C2 rollback");
  CheckCuda(flint_swa_kv_restore_range(kv.swa_kv, trace->backup, pos, len, committed,
                                       graph_committed, c.stream));
  if (c.last_used_tree[b] && len == kDraftBlockSize && !c.host->path[b].is_linear) {
    CheckCuda(flint_sconv_commit_tree_host(trace->kv, kv.kv_conv_state, 2 * kNumLogicalVisits,
                                           kKvDim, len, committed, &c.host->path[b], c.stream));
    CheckCuda(flint_sconv_commit_tree_host(trace->sub, kv.sublayer_conv_state,
                                           2 * kNumLogicalVisits, kHiddenSize, len, committed,
                                           &c.host->path[b], c.stream));
  } else {
    CheckCuda(flint_sconv_commit_trace(trace->kv, kv.kv_conv_state, 2 * kNumLogicalVisits, kKvDim,
                                       len, committed, c.stream));
    CheckCuda(flint_sconv_commit_trace(trace->sub, kv.sublayer_conv_state, 2 * kNumLogicalVisits,
                                       kHiddenSize, len, committed, c.stream));
  }
  CheckCuda(cudaStreamSynchronize(c.stream));
}

std::array<C2BatchRunner::ArOutput, 2> C2BatchRunner::RunArStep(std::array<int32_t, 2> tokens,
                                                                std::array<uint32_t, 2> pos,
                                                                std::array<bool, 2> need_logits,
                                                                bool graph) {
  auto& c = *impl_;
  bool logits = need_logits[0] || need_logits[1];
  for (int b = 0; b < 2; ++b) {
    if (pos[b] >= c.kv[b].max_full_seq_len)
      throw std::invalid_argument("invalid C2 decode position");
    c.host->in[b].draft.pos = pos[b];
  }
  c.host->ar_ids = tokens;
  CheckCuda(cudaMemcpyAsync(c.device, c.host.get(), offsetof(Packet, out), cudaMemcpyHostToDevice,
                            c.stream));
  c.Run({1, logits ? SPEC_SAMPLE_STOCHASTIC_FULL : SPEC_SAMPLE_GREEDY, SPEC_SAMPLE_GREEDY}, graph,
        [&] {
          c.Forward(1, false, logits);
          for (int b = 0; b < 2; ++b)
            if (c.draft[b]) c.draft[b]->StoreContextKv(c.taps[b], 1, 0, c.Position(b));
        });
  int vocab = c.w.config.unpadded_vocab_size;
  std::array<ArOutput, 2> result{};
  CheckCuda(cudaMemcpyAsync(c.host->ar_ids.data(), c.next, sizeof(tokens), cudaMemcpyDeviceToHost,
                            c.stream));
  for (int b = 0; b < 2; ++b)
    if (need_logits[b]) {
      auto dst = c.host_logits.get() + b * vocab;
      CheckCuda(cudaMemcpyAsync(dst, c.logits + b * vocab, vocab * sizeof(float),
                                cudaMemcpyDeviceToHost, c.stream));
      result[b].logits = {dst, size_t(vocab)};
    }
  CheckCuda(cudaStreamSynchronize(c.stream));
  for (int b = 0; b < 2; ++b) result[b].token = c.host->ar_ids[b];
  return result;
}
}  // namespace flint
