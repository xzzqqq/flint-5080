#include "model/spec_round.h"

#include <cuda_runtime.h>

#include <array>
#include <cmath>
#include <tuple>

#include "common/cuda_check.h"
#include "common/splitmix64.h"
#include "loader/scratch_workspace.h"

namespace flint {
namespace {
struct Inputs {
  ForwardDraftSpec draft;
  SpecVerifyInput verify;
};
struct Storage {
  Inputs input;
  SpecStopConfig stops;
  SpecVerifyOutput output;
};
auto GraphKey(const ForwardSpecRoundSpec& s) {
  return std::make_tuple(s.input.verify_len, s.d_input_ids, s.d_hidden_out, s.d_logits_out,
                         s.d_next_token, s.d_taps_out);
}
SpecSampleMode Validate(ForwardSpecRoundSpec& s, const ForwardOptions& opts, int vocab) {
  auto in = s.input;
  bool stochastic = in.temperature > 0;
  const bool return_logits = stochastic || opts.return_logits;
  if (!return_logits) s.d_logits_out = nullptr;
  if (in.anchor < 0 || in.anchor >= vocab || in.pos < 0 || in.verify_len < 2 ||
      !std::isfinite(in.temperature) || in.temperature < 0 || !std::isfinite(in.top_p) ||
      in.top_p < 0 || in.top_p > 1 || in.top_k < 0 || !s.d_input_ids || !s.d_hidden_out ||
      !s.d_next_token || !s.d_taps_out || (return_logits && !s.d_logits_out))
    throw std::invalid_argument("invalid speculative round");
  return !stochastic                                  ? SPEC_SAMPLE_GREEDY
         : in.top_k || (in.top_p > 0 && in.top_p < 1) ? SPEC_SAMPLE_STOCHASTIC_FILTERED
                                                      : SPEC_SAMPLE_STOCHASTIC_FULL;
}
struct SourceGraph {
  cudaGraph_t graph{};
  ~SourceGraph() {
    if (graph) cudaGraphDestroy(graph);
  }
};
struct Slot {
  cudaGraphExec_t graph{}, chained_graph{};
  decltype(GraphKey({})) key{};
  ~Slot() {
    if (chained_graph) cudaGraphExecDestroy(chained_graph);
    if (graph) cudaGraphExecDestroy(graph);
  }
};
}  // namespace
struct SpeculativeRunner::Impl {
  InklingRunner& target;
  Storage* device;
  DFlash2Runner draft;
  const int vocab;
  std::array<Slot, 3> slots{};
  Storage* host{};
  cudaEvent_t start{}, stop{};
  SpecVerifyOutput* host_outputs{};
  cudaEvent_t done_events[2]{};
  const Slot* async_slot{};
  int oldest{}, pending{};
  const uint32_t capacity;
  ForwardGraphStats stats{};

  Impl(const ModelWeightsView& w, const KvStateArenaView& kv, ScratchWorkspace ws,
       InklingRunner& target)
      : target(target),
        device(ws.Take<Storage>(1)),
        draft(w, kv, ws.rest, target.stream(), &target),
        vocab(w.config.unpadded_vocab_size),
        capacity(kv.max_full_seq_len) {}
  ~Impl() {
    if (async_slot) cudaStreamSynchronize(target.stream());
    for (auto event : done_events)
      if (event) cudaEventDestroy(event);
    if (host_outputs) cudaFreeHost(host_outputs);
    if (host) cudaFreeHost(host);
    if (start) cudaEventDestroy(start);
    if (stop) cudaEventDestroy(stop);
  }
  void Upload(SpecVerifyInput in, const SpecStopConfig* stops = nullptr) {
    host->input.draft = {in.anchor, in.pos, in.temperature, in.seed};
    if (in.temperature > 0) in.seed += kDraftTokens * kSplitMixIncrement;
    host->input.verify = in;
    if (stops) host->stops = *stops;
    CheckCuda(cudaMemcpyAsync(device, host, stops ? offsetof(Storage, output) : sizeof(Inputs),
                              cudaMemcpyHostToDevice, target.stream()));
  }
  void LaunchAsync(int slot, cudaGraphExec_t graph) {
    auto stream = target.stream();
    CheckCuda(cudaGraphLaunch(graph, stream));
    ++stats.launches;
    CheckCuda(cudaMemcpyAsync(host_outputs + slot, &device->output, sizeof(SpecVerifyOutput),
                              cudaMemcpyDeviceToHost, stream));
    CheckCuda(cudaEventRecord(done_events[slot], stream));
    ++pending;
  }
  void Enqueue(const ForwardSpecRoundSpec& s, SpecSampleMode mode, bool& backed_up) {
    auto stream = target.stream();
    auto& input = device->input;
    auto proposal = draft.device_result();
    auto len = s.input.verify_len;
    draft.EnqueueBlockAt(&input.draft);
    CheckCuda(
        flint_spec_prepare_verify_ids(&input.draft.anchor, proposal, s.d_input_ids, len, stream));
    target.EnqueueVerifyBody({.seq_len = len,
                              .d_input_ids = s.d_input_ids,
                              .d_hidden_out = s.d_hidden_out,
                              .d_logits_out = s.d_logits_out,
                              .d_next_token = s.d_next_token,
                              .d_taps_out = s.d_taps_out},
                             {.return_logits = s.d_logits_out != nullptr}, &input.draft.pos);
    backed_up = true;
    auto ws = target.scratch_tail();
    CheckCuda(flint_spec_verify_accept(proposal, s.d_next_token, s.d_logits_out, &input.verify,
                                       &device->output, ws.device_ptr, ws.bytes, len, vocab, mode,
                                       stream));
    auto& out = device->output;
    target.EnqueueCommitDevice(len, &input.draft.pos, &out.accepted_draft_count, &out.error_code);
    draft.EnqueueStoreContextDevice(s.d_taps_out, len, &input.draft.pos, &out.accepted_draft_count,
                                    &out.error_code);
  }
  const Slot& Prepare(const ForwardSpecRoundSpec& s, SpecSampleMode mode) {
    auto& slot = slots[mode];
    auto key = GraphKey(s);
    if (slot.graph && slot.key == key) return slot;
    auto stream = target.stream();
    SourceGraph body, chained;
    CheckCuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    try {
      bool unused{};
      Enqueue(s, mode, unused);
    } catch (...) {
      cudaStreamEndCapture(stream, &body.graph);
      throw;
    }
    CheckCuda(cudaStreamEndCapture(stream, &body.graph));
    Slot next;
    CheckCuda(cudaGraphInstantiate(&next.graph, body.graph, 0));
    CheckCuda(cudaGraphCreate(&chained.graph, 0));
    CheckCuda(flint_spec_advance_input_cond(chained.graph, body.graph, &device->input.draft,
                                            &device->input.verify, &device->output,
                                            &device->stops));
    CheckCuda(cudaGraphInstantiate(&next.chained_graph, chained.graph, 0));
    std::swap(slot.graph, next.graph);
    std::swap(slot.chained_graph, next.chained_graph);
    slot.key = key;
    ++stats.captures;
    return slot;
  }
};
SpeculativeRunner::SpeculativeRunner(const ModelWeightsView& w, const KvStateArenaView& kv,
                                     ScratchArenaView scratch, InklingRunner& target)
    : impl_(std::make_unique<Impl>(w, kv, ScratchWorkspace(scratch), target)) {
  CheckCuda(cudaHostAlloc(&impl_->host, sizeof(Storage), cudaHostAllocDefault));
  CheckCuda(
      cudaHostAlloc(&impl_->host_outputs, 2 * sizeof(SpecVerifyOutput), cudaHostAllocDefault));
  for (auto& event : impl_->done_events)
    CheckCuda(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
  CheckCuda(cudaEventCreate(&impl_->start));
  CheckCuda(cudaEventCreate(&impl_->stop));
}
SpeculativeRunner::~SpeculativeRunner() = default;
DFlash2Runner& SpeculativeRunner::draft() { return impl_->draft; }
ForwardGraphStats SpeculativeRunner::graph_stats() const { return impl_->stats; }

bool SpeculativeRunner::BeginAsync(const ForwardSpecRoundSpec& request, const ForwardOptions& opts,
                                   const SpecStopConfig& stops, int slot) {
  auto& c = *impl_;
  if (c.async_slot) throw std::logic_error("async round still active");
  if (!opts.use_cuda_graph || !request.cache_graph) return false;
  auto s = request;
  auto mode = Validate(s, opts, c.vocab);
  if (slot < 0 || slot > 1 || stops.num_stops < 0 || stops.num_stops > 16 ||
      stops.stochastic != (s.input.temperature > 0) || stops.max_context < s.input.pos ||
      uint32_t(stops.max_context) > c.capacity ||
      s.input.verify_len > uint32_t(stops.max_context - s.input.pos))
    throw std::invalid_argument("invalid async round");
  c.target.BeginExternalVerify(s.input.pos, s.input.verify_len);
  c.draft.ClearStoredContext();
  try {
    c.async_slot = &c.Prepare(s, mode);
    c.oldest = slot;
    c.Upload(s.input, &stops);
    c.LaunchAsync(slot, c.async_slot->graph);
  } catch (...) {
    c.target.CancelExternalVerify();
    DrainAsync();
    throw;
  }
  // Async rounds commit on device. Only a shortened final round needs the
  // host commit protocol, after its trace is known to be the most recent.
  c.target.CancelExternalVerify();
  return true;
}

void SpeculativeRunner::ChainAsync(int slot) {
  auto& c = *impl_;
  if (c.pending != 1 || slot != 1 - c.oldest) throw std::logic_error("invalid async chain");
  c.LaunchAsync(slot, c.async_slot->chained_graph);
}

SpecVerifyOutput SpeculativeRunner::WaitAsync(int slot) {
  auto& c = *impl_;
  if (!c.pending || slot != c.oldest) throw std::logic_error("invalid async wait");
  CheckCuda(cudaEventSynchronize(c.done_events[slot]));
  auto out = c.host_outputs[slot];
  c.oldest = 1 - slot;
  if (!--c.pending) c.async_slot = nullptr;
  return out;
}

void SpeculativeRunner::DrainAsync() {
  auto& c = *impl_;
  if (c.async_slot) CheckCuda(cudaStreamSynchronize(c.target.stream()));
  c.pending = 0;
  c.async_slot = nullptr;
}

ForwardSpecRoundResult SpeculativeRunner::Run(const ForwardSpecRoundSpec& request,
                                              const ForwardOptions& opts) {
  auto& c = *impl_;
  auto s = request;
  if (c.async_slot) throw std::logic_error("async round still active");
  auto mode = Validate(s, opts, c.vocab);
  const auto& in = s.input;
  auto stream = c.target.stream();
  c.target.BeginExternalVerify(in.pos, in.verify_len);
  c.draft.ClearStoredContext();
  bool backed_up = false;
  try {
    auto graph = opts.use_cuda_graph && s.cache_graph ? c.Prepare(s, mode).graph : nullptr;
    c.Upload(in);
    CheckCuda(cudaEventRecord(c.start, stream));
    if (graph) {
      CheckCuda(cudaGraphLaunch(graph, stream));
      backed_up = true;
      ++c.stats.launches;
    } else {
      c.Enqueue(s, mode, backed_up);
    }
    CheckCuda(cudaEventRecord(c.stop, stream));
    CheckCuda(cudaMemcpyAsync(&c.host->output, &c.device->output, sizeof(SpecVerifyOutput),
                              cudaMemcpyDeviceToHost, stream));
    CheckCuda(cudaStreamSynchronize(stream));
    ForwardSpecRoundResult result{c.host->output};
    CheckCuda(cudaEventElapsedTime(&result.elapsed_ms, c.start, c.stop));
    const auto& out = result.output;
    uint32_t committed = out.error_code == SPEC_VERIFY_OK ? out.accepted_draft_count + 1 : 0;
    c.target.MarkInGraphCommitted(in.pos, in.verify_len, committed);
    c.draft.MarkInGraphStored(s.d_taps_out, in.pos, committed);
    return result;
  } catch (...) {
    if (backed_up) {
      // A launch or readback can fail after either conv commit was queued.
      // The complete verify trace and backup can undo the whole round.
      c.target.MarkInGraphCommitted(in.pos, in.verify_len, in.verify_len);
      c.target.CommitVerify(in.pos, in.verify_len, 0);
    } else {
      c.target.CancelExternalVerify();
    }
    // Finish any queued input upload before the pinned packet can be reused.
    CheckCuda(cudaStreamSynchronize(stream));
    throw;
  }
}
}  // namespace flint
