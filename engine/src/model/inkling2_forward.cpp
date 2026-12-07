#include "model/inkling2_forward.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <optional>
#include <type_traits>

#include "common/cuda_check.h"
#include "common/cuda_profiler.h"
#include "loader/kv_layout.h"
#include "loader/scratch_workspace.h"
#include "model/dual_stream.h"
#include "model/submodules.h"
#include "model/visit_plan.h"
#include "ops/norm_ops.h"
#include "ops/sconv_ops.h"
#include "ops/small_bf16_ops.h"
#include "ops/spec_rollback.h"
#include "ops/unembed_fp8_ops.h"

namespace flint {

namespace {
static_assert(sizeof(Exl3ExpertDesc) == 32 && sizeof(Exl3ExpertDesc) == sizeof(ExpertProjection) &&
              alignof(Exl3ExpertDesc) == alignof(ExpertProjection) &&
              offsetof(Exl3ExpertDesc, trellis) == offsetof(ExpertProjection, trellis) &&
              offsetof(Exl3ExpertDesc, suh) == offsetof(ExpertProjection, suh) &&
              offsetof(Exl3ExpertDesc, svh) == offsetof(ExpertProjection, svh) &&
              offsetof(Exl3ExpertDesc, k2) == offsetof(ExpertProjection, k2) &&
              offsetof(Exl3ExpertDesc, trellis_segmented) ==
                  offsetof(ExpertProjection, trellis_segmented));
// Single-token logical weight traffic (model.md 6.1). Average the two expert
// bitrates and count only controllers and vocabulary rows used by this visit.
uint64_t VisitBytes(const ModelConfig& c, const LayerWeightsView& l, VisitPlanEntry v) {
  uint64_t h = c.hidden_size, kv = c.num_key_value_heads * c.head_dim,
           heads = c.num_attention_heads;
  uint64_t rel = heads * c.d_rel;
  uint64_t bytes = model::MatrixBytes(l.q_proj) + model::MatrixBytes(l.k_proj) +
                   model::MatrixBytes(l.v_proj) + model::MatrixBytes(l.o_gate_proj) +
                   model::MatrixBytes(l.o_proj);
  bytes += 2 * (h * rel + c.d_rel * c.rel_extent + heads * c.head_dim + rel +
                heads * h);  // relative, clip and sink
  bytes += 2 * (2 * (kv + h) * c.sconv_kernel_size +
                h * (v.is_full_attention ? 4 : 2));  // convolutions and norms
  if (v.is_full_attention) bytes += 2 * 2 * c.num_key_value_heads * c.sconv_kernel_size * h;
  bytes += 2 * c.n_routed_experts * h + 4 * c.n_routed_experts;  // router and bias
  bytes +=
      4 * h * (1 + (v.physical_layer ? (v.is_full_attention ? 3 : 1) : 0));  // residual queries
  if (v.has_messages) bytes += 4 * 4 * h + 4 * 2 * 4 * h * c.loop_gate_rank;
  uint64_t pair = 0;
  for (int e = 0; e < 2; ++e)
    pair += model::MatrixBytes(l.gate_up_proj[e]) + model::MatrixBytes(l.down_proj[e]);
  return bytes + pair * c.num_experts_per_tok / 2;
}
cudaMemsetParams PositionNodeParams(int32_t* address, uint32_t position) {
  return {
      .dst = address, .value = position, .elementSize = sizeof(*address), .width = 1, .height = 1};
}
struct GraphKey {
  // Position and KV reset vary independently of the captured forward shape.
  uint32_t begin_visit, end_visit, seq_len, num_block_in;
  uint8_t run_embed, run_lm_head, is_decode;
  const int32_t* input_ids;
  const void *hidden_in, *block_in;
  void *hidden_out, *block_out;
  float* logits_out;
  int32_t* next_token;
  void* taps_out;
  uint8_t all_token_logits;
  bool recording;
  int* moe_capture;
  uint8_t use_cuda_graph, use_speculative, return_logits, enable_profiling, profiler_range;

  bool operator==(const GraphKey&) const = default;
};
}  // namespace
struct InklingRunner::Impl {
  const ModelWeightsView& weights;
  const KvStateArenaView& kv;
  DualStream dual;
  VisitPlan plan;
  uint16_t* backup{};
  float *kv_trace{}, *sub_trace{};
  uint32_t verify_pos{}, verify_len{};
  std::optional<uint32_t> graph_committed;
  uint64_t forward_generation{};
  bool recording{};
  int* moe_capture{};
  unsigned moe_capture_width{};
  ScratchArenaView activations{};
  std::unique_ptr<Gemm> gemm;
  int32_t *d_next_token{}, *d_decode_pos{}, *host_token{};
  cudaStream_t stream{}, owned_stream{};
  cudaEvent_t start{}, stop{};
  std::array<cudaEvent_t, std::extent_v<decltype(ForwardRunResult::stages)> + 1> marks{};
  struct GraphSlot {
    cudaGraphExec_t graph{};
    cudaGraph_t source_graph{};
    GraphKey key{};
    ForwardRunResult output{};
    cudaGraphNode_t position_node{};
    uint32_t last_position{};
    ~GraphSlot() {
      if (graph) cudaGraphExecDestroy(graph);
      if (source_graph) cudaGraphDestroy(source_graph);
    }
  } decode_graph, verify_graph;
  // Production alternates two resident device ID buffers for asynchronous prefill.
  std::array<GraphSlot, 2> prefill_graphs{};
  unsigned next_prefill_slot{};
  ForwardGraphStats stats{};
  Impl(const ModelWeightsView& w, const KvStateArenaView& k)
      : weights(w), kv(k), plan(BuildVisitPlan(w.config)) {}
  ~Impl() {
    gemm.reset();
    if (host_token) cudaFreeHost(host_token);
    for (auto e : marks)
      if (e) cudaEventDestroy(e);
    if (start) cudaEventDestroy(start);
    if (stop) cudaEventDestroy(stop);
    if (owned_stream) cudaStreamDestroy(owned_stream);
  }
  void RunInkling(const ForwardRunSpec&, const ForwardOptions&, ForwardRunResult&,
                  const ForwardCapture*, const int32_t* external_pos = nullptr,
                  const SpecTreeMeta* tree = nullptr);
  void PrepareGraph(GraphSlot&, const ForwardRunSpec&, const ForwardOptions&);
};
InklingRunner::InklingRunner(const ModelWeightsView& w, const KvStateArenaView& kv,
                             ScratchArenaView scratch, cudaStream_t stream,
                             bool match_batched_reductions)
    : impl_(std::make_unique<Impl>(w, kv)) {
  auto& c = *impl_;
  if (!w.expert_table) throw std::invalid_argument("missing expert table");
  if (!scratch.device_ptr) throw std::invalid_argument("missing scratch");
  if (!stream) CheckCuda(cudaStreamCreateWithFlags(&c.owned_stream, cudaStreamNonBlocking));
  c.stream = stream ? stream : c.owned_stream;
  CheckCuda(cudaEventCreate(&c.start));
  CheckCuda(cudaEventCreate(&c.stop));
  for (auto& e : c.marks) CheckCuda(cudaEventCreate(&e));
  CheckCuda(cudaHostAlloc(&c.host_token, sizeof(int32_t), cudaHostAllocDefault));
  // Graphs retain these addresses. Each run initializes their contents before use.
  ScratchWorkspace ws(scratch);
  constexpr size_t bytes = 4 << 20;
  auto workspace = ws.Take<char>(bytes);
  c.d_next_token = ws.Take<int32_t>(1);
  c.d_decode_pos = ws.Take<int32_t>(1);
  if (kv.has_draft_kv) {
    c.backup = ws.Take<uint16_t>(8 * 2 * model::kNumSwaVisits * model::kKvDim);
    c.kv_trace = ws.Take<float>(11 * 2 * model::kNumLogicalVisits * model::kKvDim);
    c.sub_trace = ws.Take<float>(11 * 2 * model::kNumLogicalVisits * model::kHiddenSize);
  }
  c.activations = ws.rest;
  c.gemm = std::make_unique<Gemm>(c.stream, workspace, bytes, match_batched_reductions);
}
cudaStream_t InklingRunner::stream() const { return impl_->stream; }
bool InklingRunner::match_batched_reductions() const {
  return impl_->gemm->match_batched_reductions();
}
ScratchArenaView InklingRunner::scratch_tail() const { return impl_->activations; }
InklingRunner::~InklingRunner() = default;
void InklingRunner::SetMoeCapture(int* device_ids, unsigned width) {
  impl_->moe_capture = device_ids;
  impl_->moe_capture_width = width;
}
ForwardGraphStats InklingRunner::graph_stats() const { return impl_->stats; }
void InklingRunner::Impl::RunInkling(const ForwardRunSpec& s, const ForwardOptions& o,
                                     ForwardRunResult& result, const ForwardCapture* capture,
                                     const int32_t* external_pos, const SpecTreeMeta* tree) {
  const auto& g = *gemm;
  const auto& w = weights;
  const auto* d_pos = external_pos                                     ? external_pos
                      : (recording || (s.is_decode && s.seq_len == 1)) ? d_decode_pos
                                                                       : nullptr;
  const int t = s.seq_len, h = w.config.hidden_size, n = t * h;
  ScratchWorkspace ws(activations);
  auto* hidden = static_cast<uint16_t*>(s.d_hidden_out);
  // ABI callers may supply a BF16 buffer with only element alignment.
  if ((!g.match_batched_reductions() || w.unembed_fp8.data) &&
      reinterpret_cast<uintptr_t>(hidden) % 16)
    hidden = ws.Take<uint16_t>(n);
  auto* carry = ws.Take<uint16_t>(size_t(model::kCarryPlanes) * n);
  auto block = [&](unsigned idx) { return carry + size_t(idx) * n; };
  auto copy = [&](void* dst, const void* src, size_t bytes) {
    if (dst && dst != src)
      CheckCuda(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, stream));
  };
  size_t plane = size_t(n) * 2;
  auto tap = [&](int i) {
    if (capture) copy(capture->taps[i], hidden, plane);
    if (s.d_taps_out)
      CheckCuda(cudaMemcpy2DAsync(static_cast<uint16_t*>(s.d_taps_out) + i * h, 4 * h * 2, hidden,
                                  h * 2, h * 2, t, cudaMemcpyDeviceToDevice, stream));
  };
  unsigned count = s.num_block_in;
  unsigned expected = 0;
  for (unsigned v = 0; v < s.begin_visit; ++v) {
    if (plan[v].is_loop_pass_start) expected = 1;
    expected += plan[v].is_block_boundary;
  }
  if (count != expected || (count && !s.d_block_in) || (s.run_embed && s.begin_visit) ||
      (s.run_lm_head && s.end_visit != plan.size()))
    throw std::invalid_argument("invalid carry or range");
  if (s.reset_kv) CheckCuda(cudaMemsetAsync(kv.arena_base, 0, kv.arena_bytes, stream));
  if (count)
    copy(carry, s.d_block_in, model::kCarryPlanes * plane);
  else
    CheckCuda(cudaMemsetAsync(carry, 0, model::kCarryPlanes * plane, stream));
  auto stage = [&](const char* name, uint64_t bytes) {
    result.logical_bytes += bytes;
    if (!o.enable_profiling) return;
    auto& st = result.stages[result.num_stages++];
    std::snprintf(st.name, sizeof(st.name), "%s", name);
    st.traffic_bytes = bytes;
    CheckCuda(cudaEventRecord(marks[result.num_stages], stream));
  };
  if (o.enable_profiling) CheckCuda(cudaEventRecord(marks[0], stream));
  if (s.run_embed) {
    CheckCuda(flint_embed_rmsnorm(
        {w.embed_weight, w.embed_norm_weight, hidden, s.d_input_ids, t, h, FLINT_BF16, FLINT_BF16},
        stream));
    if (capture) copy(capture->embed, hidden, plane);
    stage("embed", 4u * h);
  } else
    copy(hidden, s.d_hidden_in, plane);

  const bool fast = !g.match_batched_reductions();
  auto* queries = fast ? nullptr : ws.Take<float>(4 * h);
  auto* messages = ws.Take<float>(size_t(4) * n);
  auto* attn = ws.Take<float>(size_t(3) * n);
  auto* normalized = ws.Take<uint16_t>(size_t(3) * n);
  auto* partial = ws.Take<float>(n);
  auto* tmp = ws.Take<uint16_t>(n);
  // Each gate pairs an attention (or MLP) row with a cross-pass message row.
  auto* attn_inv = fast ? ws.Take<float>(3 * t) : nullptr;
  const bool gate_prefill = fast && t > 32;
  auto* message_inv = fast && !gate_prefill ? ws.Take<float>(4 * t) : nullptr;
  // Four FP32 message planes have room for four [token, 2, hidden] BF16 gate inputs.
  // Keep the two mixture weights so MixNorm can reconstruct the unrounded message.
  auto* prepared = reinterpret_cast<uint16_t*>(messages);
  auto* coeff = gate_prefill ? ws.Take<float>(8 * t) : nullptr;
  auto prefill_message = [&](int gate) -> PrefillMessage {
    return {prepared + size_t(gate) * 2 * n, block(7), block(6),
            coeff ? coeff + size_t(gate) * 2 * t : nullptr};
  };
  auto residual_ws = ws;
  auto* residual_scratch =
      fast && t == 1 ? residual_ws.Take<char>(flint_block_residual_scratch_bytes(t)) : nullptr;
  auto* message_scratch =
      fast && t == 1 ? residual_ws.Take<char>(flint_block_residual_scratch_bytes(t)) : nullptr;
  auto aggregate = [&](const uint16_t* blocks, int nb, const void* x, FlintType type,
                       const float* query, int q, float* dst, float* inv = nullptr,
                       uint16_t* output = nullptr, std::array<const void*, 3> norms = {},
                       int cross_layer = -1, bool fork_message = false, GatePrepOutput gate = {}) {
    if (fast) {
      FastResidualParams p{{blocks, x, query, dst, nb, t, h, q, FLINT_BF16, type},
                           w.cross_pass_queries,
                           w.cross_pass_kv_queries,
                           cross_layer,
                           {norms[0], norms[1], norms[2]},
                           output,
                           inv};
      if (gate.rows) {
        p.inv_rms_out = nullptr;
        CheckCuda(flint_residual_gate_prefill(p, gate, stream));
        return;
      }
      CheckCuda(flint_block_residual_fast(p, fork_message ? message_scratch : residual_scratch,
                                          fork_message ? dual.aux() : stream));
      return;
    }
    CheckCuda(flint_block_residual_fused({blocks, x, query, dst, nb, t, h, q, FLINT_BF16, type}, 1,
                                         stream));
  };
  auto norm = [&](const void* x, FlintType type, const void* weight, uint16_t* dst) {
    CheckCuda(flint_rmsnorm({x, weight, dst, nullptr, t, h, type, FLINT_BF16}, stream));
  };
  for (unsigned v = s.begin_visit; v < s.end_visit; ++v) {
    auto visit = plan[v];
    auto& l = w.layers[visit.physical_layer];
    if (visit.is_loop_pass_start) {
      copy(block(6), hidden, plane);
      copy(block(7), block(2), plane);
      copy(hidden, block(4), plane);
      copy(block(0), block(5), plane);
      count = 1;
    }
    if (visit.draft_tap_idx >= 0) tap(visit.draft_tap_idx);
    int nq = visit.is_full_attention ? 3 : 1;
    std::array<const void*, 3> norms{nq == 1 ? l.attn_norm : l.q_input_norm, l.k_input_norm,
                                     l.v_input_norm};
    const bool fused_norm = fast && !visit.has_messages && visit.physical_layer;
    const bool overlap = fast && t <= 16 && visit.has_messages && visit.physical_layer;
    DualStream::Branch branch(overlap ? &dual : nullptr, stream);
    if (visit.physical_layer)
      aggregate(
          carry, count, hidden, FLINT_BF16, l.attn_query, nq, fused_norm ? nullptr : attn,
          visit.has_messages ? attn_inv : nullptr, fused_norm ? normalized : nullptr, norms, -1,
          false,
          {gate_prefill && visit.has_messages ? prepared : nullptr, nullptr, nq == 1 ? 3 : 1});
    if (visit.has_messages) {
      int cross_layer = visit.physical_layer - w.config.loop_core_start;
      if (!fast)
        CheckCuda(flint_merge_cross_pass_queries(
            {w.cross_pass_queries, w.cross_pass_kv_queries, queries, cross_layer, h}, stream));
      aggregate(block(7), 1, block(6), FLINT_BF16, fast ? nullptr : queries, 4, messages,
                message_inv, nullptr, {}, cross_layer, overlap,
                {gate_prefill ? prepared : nullptr, coeff, 1});
    }
    const bool small_gates = fast && visit.has_messages && t <= 16;
    auto run_gates = [&](int first, int gates) {
      MessageGateFusedParams p{.num_gates = gates, .tokens = t};
      for (int j = 0; j < gates; ++j) {
        int row = gates == 1 || nq == 1 ? 0 : j;
        const void* norm_weight = gates == 1 ? l.mlp_norm : norms[nq == 1 ? 0 : j];
        const auto& ctl = l.controllers[first + j];
        p.gates[j] = {attn + row * n,     messages + (first + j) * n,
                      attn_inv + row * t, message_inv + (first + j) * t,
                      ctl.down_weight,    ctl.forget_weight,
                      ctl.gain_weight,    norm_weight,
                      normalized + j * n};
      }
      auto gate_ws = ws;
      CheckCuda(flint_message_gate_fused(
          p, gate_ws.Take<char>(flint_message_gate_scratch_bytes(gates, t)), stream));
    };
    branch.Join();
    if (small_gates) {
      run_gates(0, 3);
    } else if (!fused_norm) {
      for (int j = 0; j < (visit.has_messages ? 3 : nq); ++j) {
        auto* src = attn + (nq == 1 ? 0 : j * n);
        const void* nw = nq == 1 ? l.attn_norm : norms[j];
        if (visit.has_messages) {
          const bool fuse_mn = fast && t > 16 && visit.physical_layer;
          auto message = prefill_message(j);
          RunMessageGate(g, ws.rest, l.controllers[j], src, messages + j * n, partial, t,
                         fast ? attn_inv + (nq == 1 ? 0 : j * t) : nullptr,
                         message_inv ? message_inv + j * t : nullptr, fuse_mn ? nw : nullptr,
                         fuse_mn ? normalized + j * n : nullptr, gate_prefill ? &message : nullptr);
          if (fuse_mn) continue;
          src = partial;
        }
        if (visit.physical_layer)
          norm(src, FLINT_F32, nw, normalized + j * n);
        else
          norm(hidden, FLINT_BF16, l.attn_norm, normalized);
      }
    }
    int stride = (visit.has_messages || nq == 3) ? n : 0;
    AttentionBatch batch{normalized,
                         normalized + stride,
                         normalized + 2 * stride,
                         tmp,
                         t,
                         int(s.pos_offset),
                         visit,
                         d_pos,
                         recording ? kv_trace + 2 * v * model::kKvDim * (3 + t) : nullptr,
                         &dual,
                         nullptr,
                         tree};
    FusedSublayerSconvParams output_conv{};
    const bool fuse_conv = (recording && t == 8) || (!recording && t > 32);
    if (fast && fuse_conv && l.q_proj.trellis_segmented) {
      output_conv.conv = {tmp,        l.attn_sconv,
                          nullptr,    VisitSublayerConvState(kv, v),
                          tmp,        t,
                          h,          FLINT_BF16,
                          FLINT_BF16, recording ? sub_trace + 2 * v * h * (3 + t) : nullptr};
      output_conv.hidden = hidden;
      output_conv.partial = partial;
      output_conv.saved_block = visit.is_block_boundary ? block(count++) : nullptr;
      output_conv.tree = tree;
      batch.output_conv = &output_conv;
    }
    (visit.is_full_attention ? RunFullAttention : RunSlidingAttention)(g, ws.rest, l, kv, batch);
    auto conv = [&](const void* weight, float* state, int sublayer) {
      ConvParams params{
          tmp,        weight,
          nullptr,    state,
          tmp,        t,
          h,          FLINT_BF16,
          FLINT_BF16, recording ? sub_trace + (2 * v + sublayer) * h * (3 + t) : nullptr};
      if (fast) {
        void* saved = !sublayer && visit.is_block_boundary ? block(count++) : nullptr;
        CheckCuda(
            flint_fused_sublayer_sconv({params, hidden, partial, saved, sublayer, tree}, stream));
      } else
        CheckCuda(flint_static_sconv(params, stream));
    };
    if (!batch.output_conv) conv(l.attn_sconv, VisitSublayerConvState(kv, v), 0);
    if (!fast) {
      CheckCuda(flint_cast({tmp, partial, n, FLINT_BF16, FLINT_F32}, stream));
      if (visit.is_block_boundary)
        copy(block(count++), hidden, plane);
      else
        CheckCuda(flint_add_residual(partial, hidden, partial, n, FLINT_F32, stream));
    }
    if (fast && !visit.has_messages)
      aggregate(carry, count, partial, FLINT_F32, l.mlp_query, 1, nullptr, nullptr, normalized,
                {l.mlp_norm});
    else {
      aggregate(
          carry, count, partial, FLINT_F32, l.mlp_query, 1, attn, attn_inv, nullptr, {}, -1, false,
          {gate_prefill && visit.has_messages ? prepared + 6 * size_t(n) : nullptr, nullptr, 1});
      if (small_gates)
        run_gates(3, 1);
      else {
        const bool fuse_mn = fast && t > 16 && visit.has_messages;
        auto message = prefill_message(3);
        if (visit.has_messages)
          RunMessageGate(g, ws.rest, l.controllers[3], attn, messages + 3 * n, attn, t, attn_inv,
                         message_inv ? message_inv + 3 * t : nullptr,
                         fuse_mn ? l.mlp_norm : nullptr, fuse_mn ? normalized : nullptr,
                         gate_prefill ? &message : nullptr);
        if (!fuse_mn) norm(attn, FLINT_F32, l.mlp_norm, normalized);
      }
    }
    const auto* experts = w.expert_table + visit.physical_layer * 2 * model::kNumExperts;
    MoeConvParams mlp_conv{l.mlp_sconv, VisitSublayerConvState(kv, v, 1),
                           partial,     recording ? sub_trace + (2 * v + 1) * h * (3 + t) : nullptr,
                           hidden,      tree};
    bool convolved = RunSparseMoeBlock(
        g, ws.rest, l, normalized, tmp, t, reinterpret_cast<const ExpertProjection*>(experts),
        nullptr, nullptr, nullptr,
        recording && moe_capture && s.seq_len == moe_capture_width
            ? moe_capture + size_t(v) * t * model::kTopKExperts
            : nullptr,
        fuse_conv ? &mlp_conv : nullptr, fast && t > 32 && v >= 2 && v < 46);
    if (!convolved) conv(l.mlp_sconv, VisitSublayerConvState(kv, v, 1), 1);
    if (!fast) CheckCuda(flint_add_residual(partial, tmp, hidden, n, FLINT_BF16, stream));
    if (visit.is_prologue_end) {
      copy(block(4), hidden, plane);
      copy(block(5), carry, plane);
    }
    if (capture) copy(capture->steps[v], hidden, plane);
    char name[32];
    std::snprintf(name, sizeof(name), "visit_%02u", v);
    stage(name, VisitBytes(w.config, l, visit));
  }
  copy(s.d_block_out, carry, plane * model::kCarryPlanes);
  result.num_block_out = count;
  if (s.run_lm_head || (s.d_taps_out && s.end_visit == plan.size())) {
    aggregate(carry, count, hidden, FLINT_BF16, w.output_query, 1, fast ? nullptr : attn, nullptr,
              fast ? hidden : nullptr, {w.final_norm_weight});
    if (!fast) norm(attn, FLINT_F32, w.final_norm_weight, hidden);
    tap(3);
  }
  copy(s.d_hidden_out, hidden, plane);
  if (s.run_lm_head) {
    int rows = s.all_token_logits ? t : 1;
    int vocab = w.config.unpadded_vocab_size;
    // Bound head scratch when returning every logit row for long prompts.
    int tile = std::min(rows, 32);
    auto* rounded = ws.Take<uint16_t>(size_t(tile) * vocab);
    auto* winners = ws.Take<HeadWinner>(tile * FLINT_HEAD_BLOCKS);
    for (int row = 0; row < rows; row += tile) {
      int count = std::min(tile, rows - row);
      const auto* x = hidden + size_t(t - rows + row) * h;
      if (w.unembed_fp8.data)
        CheckCuda(flint_unembed_fp8(x, w.unembed_fp8, rounded, count, vocab, stream));
      else
        g.Multiply(x, w.unembed_weight, rounded, count, vocab, h, FLINT_BF16, FLINT_BF16, true);
      float* logits = o.return_logits ? s.d_logits_out + size_t(row) * vocab : nullptr;
      CheckCuda(flint_logit_softcap_argmax(
          {rounded, logits, s.d_next_token + row, count, vocab, vocab, FLINT_BF16, winners},
          stream));
    }
    uint64_t elements = uint64_t(h) * vocab;
    uint64_t weight_bytes = w.unembed_fp8.data
                                ? elements + elements / w.unembed_fp8.block_k * sizeof(float)
                                : 2 * elements;
    stage("lm_head", weight_bytes + 6ull * h);
  }
}

void InklingRunner::Impl::PrepareGraph(GraphSlot& slot, const ForwardRunSpec& batch,
                                       const ForwardOptions& opts) {
  // Capture topology is independent of the live KV position. Reset stays outside the graph.
  const bool prefill = batch.seq_len > 32;
  auto captured = batch;
  captured.pos_offset = 0;
  captured.reset_kv = 0;
  const GraphKey requested{
      .begin_visit = batch.begin_visit,
      .end_visit = batch.end_visit,
      .seq_len = batch.seq_len,
      .num_block_in = batch.num_block_in,
      .run_embed = batch.run_embed,
      .run_lm_head = batch.run_lm_head,
      .is_decode = batch.is_decode,
      .input_ids = batch.d_input_ids,
      .hidden_in = batch.d_hidden_in,
      .block_in = batch.d_block_in,
      .hidden_out = batch.d_hidden_out,
      .block_out = batch.d_block_out,
      .logits_out = batch.d_logits_out,
      .next_token = batch.d_next_token,
      .taps_out = batch.d_taps_out,
      .all_token_logits = batch.all_token_logits,
      .recording = recording,
      .moe_capture = recording && batch.seq_len == moe_capture_width ? moe_capture : nullptr,
      .use_cuda_graph = opts.use_cuda_graph,
      .use_speculative = opts.use_speculative,
      .return_logits = opts.return_logits,
      .enable_profiling = opts.enable_profiling,
      .profiler_range = prefill ? uint8_t{0} : opts.profiler_range};
  auto& [graph, source_graph, key, graph_output, position_node, last_position] = slot;
  if (graph && key == requested) return;
  if (graph) {
    CheckCuda(cudaGraphExecDestroy(graph));
    graph = nullptr;
  }
  if (source_graph) {
    CheckCuda(cudaGraphDestroy(source_graph));
    source_graph = nullptr;
  }
  graph_output = {};
  position_node = nullptr;
  last_position = 0;
  CheckCuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  try {
    // The first prefill node sets position on the execution stream. Replaying it
    // needs no transfer from pageable host memory while an earlier chunk is in flight.
    if (prefill) CheckCuda(cudaMemsetAsync(d_decode_pos, 0, sizeof(*d_decode_pos), stream));
    RunInkling(captured, opts, graph_output, nullptr, prefill ? d_decode_pos : nullptr);
  } catch (...) {
    cudaStreamEndCapture(stream, &source_graph);
    throw;
  }
  CheckCuda(cudaStreamEndCapture(stream, &source_graph));
  if (prefill) {
    size_t roots = 1;
    CheckCuda(cudaGraphGetRootNodes(source_graph, &position_node, &roots));
    if (roots != 1 || !position_node)
      throw std::runtime_error("missing prefill graph position node");
    auto pos = PositionNodeParams(d_decode_pos, 0);
    CheckCuda(cudaGraphMemsetNodeSetParams(position_node, &pos));
  }
  CheckCuda(cudaGraphInstantiate(&graph, source_graph, 0));
  key = requested;
  ++stats.captures;
}
ForwardRunResult InklingRunner::Run(const ForwardRunSpec& batch, const ForwardOptions& o,
                                    const ForwardCapture* capture) {
  ++impl_->forward_generation;
  return Enqueue(batch, o, capture, false);
}
ForwardRunResult InklingRunner::RunAsync(const ForwardRunSpec& batch, const ForwardOptions& o) {
  ++impl_->forward_generation;
  return Enqueue(batch, o, nullptr, true);
}
ForwardRunResult InklingRunner::Enqueue(const ForwardRunSpec& batch, const ForwardOptions& o,
                                        const ForwardCapture* capture, bool device_only) {
  auto& c = *impl_;
  auto s = batch;
  if (!s.seq_len || s.begin_visit > s.end_visit || s.end_visit > c.plan.size() || !s.d_hidden_out ||
      (s.run_embed ? !s.d_input_ids : !s.d_hidden_in) ||
      (s.run_lm_head && o.return_logits && !s.d_logits_out) ||
      size_t(s.seq_len) * c.weights.config.hidden_size > INT32_MAX ||
      s.pos_offset > c.kv.max_full_seq_len || s.seq_len > c.kv.max_full_seq_len - s.pos_offset)
    throw std::invalid_argument("invalid forward batch");
  if (c.verify_len && !c.recording) throw std::logic_error("commit pending verification first");
  if (s.run_lm_head && s.all_token_logits && s.seq_len > 1 && !s.d_next_token)
    throw std::invalid_argument("missing all-row token output");
  if (s.run_lm_head && !s.d_next_token) s.d_next_token = c.d_next_token;
  bool decode = s.is_decode && s.seq_len == 1;
  bool prefill = s.seq_len > 32 && !c.recording && !c.gemm->match_batched_reductions();
  bool graph = o.use_cuda_graph && (prefill || decode || (c.recording && s.seq_len <= 8)) &&
               !capture && !o.enable_profiling;
  auto* slot = c.recording ? &c.verify_graph : &c.decode_graph;
  if (graph && prefill) {
    auto it = std::find_if(c.prefill_graphs.begin(), c.prefill_graphs.end(), [&](const auto& g) {
      return g.graph && g.key.input_ids == s.d_input_ids;
    });
    slot = it != c.prefill_graphs.end()
               ? &*it
               : &c.prefill_graphs[c.next_prefill_slot++ % c.prefill_graphs.size()];
  }
  ForwardRunResult r{};
  if (graph) {
    c.PrepareGraph(*slot, s, o);
    r = slot->output;
  }
  if (o.profiler_range) CheckCuda(cudaProfilerStart());
  try {
    if (!device_only) CheckCuda(cudaEventRecord(c.start, c.stream));
    if (decode || c.recording)
      CheckCuda(cudaMemcpyAsync(c.d_decode_pos, &s.pos_offset, sizeof(int32_t),
                                cudaMemcpyHostToDevice, c.stream));
    if (graph) {
      if (s.reset_kv) CheckCuda(cudaMemsetAsync(c.kv.arena_base, 0, c.kv.arena_bytes, c.stream));
      if (slot->position_node && slot->last_position != s.pos_offset) {
        auto pos = PositionNodeParams(c.d_decode_pos, s.pos_offset);
        CheckCuda(cudaGraphExecMemsetNodeSetParams(slot->graph, slot->position_node, &pos));
        slot->last_position = s.pos_offset;
      }
      CheckCuda(cudaGraphLaunch(slot->graph, c.stream));
      ++c.stats.launches;
    } else
      c.RunInkling(s, o, r, capture);
    if (device_only) return r;
    if (s.run_lm_head)
      CheckCuda(cudaMemcpyAsync(c.host_token,
                                s.d_next_token + (s.all_token_logits ? s.seq_len - 1 : 0),
                                sizeof(int32_t), cudaMemcpyDeviceToHost, c.stream));
    CheckCuda(cudaEventRecord(c.stop, c.stream));
    CheckCuda(cudaEventSynchronize(c.stop));
    r.next_token_id = s.run_lm_head ? *c.host_token : -1;
    CheckCuda(cudaEventElapsedTime(&r.elapsed_ms, c.start, c.stop));
    for (unsigned i = 0; i < r.num_stages; ++i)
      CheckCuda(cudaEventElapsedTime(&r.stages[i].elapsed_ms, c.marks[i], c.marks[i + 1]));
  } catch (...) {
    if (o.profiler_range) cudaProfilerStop();
    throw;
  }
  if (o.profiler_range) CheckCuda(cudaProfilerStop());
  return r;
}
ForwardRunResult InklingRunner::RunVerify(ForwardRunSpec s, const ForwardOptions& o,
                                          bool device_only) {
  auto& c = *impl_;
  if (s.reset_kv) throw std::invalid_argument("cannot reset during verify");
  BeginExternalVerify(s.pos_offset, s.seq_len);
  s.begin_visit = 0;
  s.end_visit = model::kNumLogicalVisits;
  s.run_embed = s.run_lm_head = s.all_token_logits = 1;
  try {
    CheckCuda(flint_swa_kv_backup(c.kv.swa_kv, c.backup, s.pos_offset, s.seq_len, c.stream));
  } catch (...) {
    CancelExternalVerify();
    throw;
  }
  c.recording = true;
  try {
    auto result = Enqueue(s, o, nullptr, device_only && !o.enable_profiling && !o.profiler_range);
    c.recording = false;
    return result;
  } catch (...) {
    c.recording = false;
    CommitVerify(s.pos_offset, s.seq_len, 0);
    throw;
  }
}
void InklingRunner::PrepareInGraphVerify(uint32_t pos, uint32_t len) {
  auto& c = *impl_;
  if (!c.backup || c.verify_len || !len || len > 8 || pos > c.kv.max_full_seq_len ||
      len > c.kv.max_full_seq_len - pos)
    throw std::invalid_argument("invalid verify block");
  ++c.forward_generation;
  c.graph_committed.reset();
  c.verify_pos = pos;
}
void InklingRunner::BeginExternalVerify(uint32_t pos, uint32_t len) {
  PrepareInGraphVerify(pos, len);
  impl_->verify_len = len;
}
void InklingRunner::CancelExternalVerify() { impl_->verify_len = 0; }
void InklingRunner::EnqueueVerifyBody(ForwardRunSpec s, const ForwardOptions& o,
                                      const int32_t* d_pos, const SpecTreeMeta* tree) {
  auto& c = *impl_;
  s.begin_visit = 0;
  s.end_visit = model::kNumLogicalVisits;
  s.run_embed = s.run_lm_head = s.all_token_logits = 1;
  CheckCuda(flint_swa_kv_backup_device(c.kv.swa_kv, c.backup, d_pos, s.seq_len, c.stream));
  ForwardRunResult unused{};
  c.recording = true;
  try {
    c.RunInkling(s, o, unused, nullptr, d_pos, tree);
  } catch (...) {
    c.recording = false;
    // In capture this records a restore in the graph that the caller discards.
    CheckCuda(flint_swa_kv_restore(c.kv.swa_kv, c.backup, c.verify_pos, s.seq_len, 0, c.stream));
    throw;
  }
  c.recording = false;
}
uint64_t InklingRunner::forward_generation() const { return impl_->forward_generation; }

void InklingRunner::EnqueueCommitDevice(uint32_t len, const int32_t* d_pos,
                                        const int32_t* d_accepted_draft,
                                        const int32_t* d_error_code, const SpecAcceptPath* path) {
  auto& c = *impl_;
  if (path) {
    CheckCuda(flint_swa_kv_commit_tree_device(c.kv.swa_kv, c.backup, d_pos, len, d_accepted_draft,
                                              d_error_code, path, c.stream));
    if (c.kv.full_kv_format == FLINT_KV_NVFP4)
      CheckCuda(flint_full_kv_commit_tree_nvfp4_device(
          c.kv.full_kv, FullKvStride(c.kv), c.kv.full_kv_token_offset, d_pos, len, d_accepted_draft,
          d_error_code, path, c.stream));
    else
      CheckCuda(flint_full_kv_commit_tree_bf16_device(
          c.kv.full_kv, FullKvStride(c.kv), c.kv.full_kv_token_offset, d_pos, len, d_accepted_draft,
          d_error_code, path, c.stream));
    CheckCuda(flint_sconv_commit_tree_device(c.kv_trace, c.kv.kv_conv_state,
                                             2 * model::kNumLogicalVisits, model::kKvDim, len,
                                             d_accepted_draft, d_error_code, path, c.stream));
    CheckCuda(flint_sconv_commit_tree_device(c.sub_trace, c.kv.sublayer_conv_state,
                                             2 * model::kNumLogicalVisits, model::kHiddenSize, len,
                                             d_accepted_draft, d_error_code, path, c.stream));
    return;
  }
  CheckCuda(flint_swa_kv_restore_device(c.kv.swa_kv, c.backup, d_pos, len, d_accepted_draft,
                                        d_error_code, c.stream));
  CheckCuda(flint_sconv_commit_trace_device(c.kv_trace, c.kv.kv_conv_state,
                                            2 * model::kNumLogicalVisits, model::kKvDim, len,
                                            d_accepted_draft, d_error_code, c.stream));
  CheckCuda(flint_sconv_commit_trace_device(c.sub_trace, c.kv.sublayer_conv_state,
                                            2 * model::kNumLogicalVisits, model::kHiddenSize, len,
                                            d_accepted_draft, d_error_code, c.stream));
}
void InklingRunner::MarkInGraphCommitted(uint32_t pos, uint32_t len, uint32_t committed) {
  auto& c = *impl_;
  if (!len || len != c.verify_len || pos != c.verify_pos || committed > len)
    throw std::logic_error("invalid device commit");
  c.graph_committed = committed;
}
bool InklingRunner::RollbackInGraphVerify(uint32_t pos, uint32_t len, uint32_t committed,
                                          uint32_t graph_committed,
                                          const SpecAcceptPath* host_path) {
  auto& c = *impl_;
  if (!c.backup || c.verify_len || !len || len > 8 || pos > c.kv.max_full_seq_len ||
      len > c.kv.max_full_seq_len - pos || committed > graph_committed || graph_committed > len)
    throw std::invalid_argument("invalid in-graph verify rollback");
  if (committed == graph_committed) return false;
  CheckCuda(flint_swa_kv_restore_range(c.kv.swa_kv, c.backup, pos, len, committed, graph_committed,
                                       c.stream));
  if (host_path && !host_path->is_linear) {
    CheckCuda(flint_sconv_commit_tree_host(c.kv_trace, c.kv.kv_conv_state,
                                           2 * model::kNumLogicalVisits, model::kKvDim, len,
                                           committed, host_path, c.stream));
    CheckCuda(flint_sconv_commit_tree_host(c.sub_trace, c.kv.sublayer_conv_state,
                                           2 * model::kNumLogicalVisits, model::kHiddenSize, len,
                                           committed, host_path, c.stream));
  } else {
    CheckCuda(flint_sconv_commit_trace(c.kv_trace, c.kv.kv_conv_state, 2 * model::kNumLogicalVisits,
                                       model::kKvDim, len, committed, c.stream));
    CheckCuda(flint_sconv_commit_trace(c.sub_trace, c.kv.sublayer_conv_state,
                                       2 * model::kNumLogicalVisits, model::kHiddenSize, len,
                                       committed, c.stream));
  }
  return true;
}
bool InklingRunner::CommitVerify(uint32_t pos, uint32_t len, uint32_t accepted,
                                 const SpecAcceptPath* path) {
  auto& c = *impl_;
  const auto end = c.graph_committed.value_or(len);
  if (!len || len != c.verify_len || pos != c.verify_pos || accepted > end)
    throw std::invalid_argument("invalid verify commit");
  const bool restore = accepted < end;
  // A graph commit advanced live conv state. Even truncating to zero must
  // copy the three pre-round history rows back from the trace.
  const bool commit_conv = c.graph_committed ? restore : accepted > 0;
  if (restore)
    CheckCuda(flint_swa_kv_restore_range(c.kv.swa_kv, c.backup, pos, len, accepted, end, c.stream));
  if (commit_conv) {
    if (path && !path->is_linear) {
      CheckCuda(flint_sconv_commit_tree_host(c.kv_trace, c.kv.kv_conv_state,
                                             2 * model::kNumLogicalVisits, model::kKvDim, len,
                                             accepted, path, c.stream));
      CheckCuda(flint_sconv_commit_tree_host(c.sub_trace, c.kv.sublayer_conv_state,
                                             2 * model::kNumLogicalVisits, model::kHiddenSize, len,
                                             accepted, path, c.stream));
    } else {
      CheckCuda(flint_sconv_commit_trace(c.kv_trace, c.kv.kv_conv_state,
                                         2 * model::kNumLogicalVisits, model::kKvDim, len, accepted,
                                         c.stream));
      CheckCuda(flint_sconv_commit_trace(c.sub_trace, c.kv.sublayer_conv_state,
                                         2 * model::kNumLogicalVisits, model::kHiddenSize, len,
                                         accepted, c.stream));
    }
  }
  c.verify_len = 0;
  c.graph_committed.reset();
  return restore || commit_conv;
}
}  // namespace flint
