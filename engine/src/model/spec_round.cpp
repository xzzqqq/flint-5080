#include "model/spec_round.h"

#include <cuda_runtime.h>

#include <array>
#include <cmath>
#include <tuple>
#include <utility>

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
  SpecTreeMeta tree;
  SpecAcceptPath path;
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
  SpecAcceptPath* host_paths{};
  SpecAcceptPath last_path{};
  bool slot_used_tree[2]{};
  bool last_used_tree = false;
  cudaEvent_t done_events[2]{};
  const Slot* async_slot{};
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
    if (host_paths) cudaFreeHost(host_paths);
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
  bool UseTree(uint32_t len, SpecSampleMode mode) const {
    return len == kDraftBlockSize && mode == SPEC_SAMPLE_GREEDY &&
           !target.match_batched_reductions();
  }
  void LaunchAsync(int slot, cudaGraphExec_t graph, bool use_tree) {
    auto stream = target.stream();
    slot_used_tree[slot] = use_tree;
    CheckCuda(cudaGraphLaunch(graph, stream));
    ++stats.launches;
    CheckCuda(cudaMemcpyAsync(host_outputs + slot, &device->output, sizeof(SpecVerifyOutput),
                              cudaMemcpyDeviceToHost, stream));
    if (use_tree)
      CheckCuda(cudaMemcpyAsync(host_paths + slot, &device->path, sizeof(SpecAcceptPath),
                                cudaMemcpyDeviceToHost, stream));
    CheckCuda(cudaEventRecord(done_events[slot], stream));
  }
  void Enqueue(const ForwardSpecRoundSpec& s, SpecSampleMode mode, bool& backed_up) {
    auto stream = target.stream();
    auto& input = device->input;
    auto proposal = draft.device_result();
    auto len = s.input.verify_len;
    const bool use_tree = (len == kDraftBlockSize && mode == SPEC_SAMPLE_GREEDY &&
                           !target.match_batched_reductions());
    SpecTreeMeta* tree = use_tree ? &device->tree : nullptr;
    SpecAcceptPath* path = use_tree ? &device->path : nullptr;
    draft.EnqueueBlockAt(&input.draft, tree);
    CheckCuda(
        flint_spec_prepare_verify_ids(&input.draft.anchor, proposal, s.d_input_ids, len, stream));
    target.EnqueueVerifyBody({.seq_len = len,
                              .d_input_ids = s.d_input_ids,
                              .d_hidden_out = s.d_hidden_out,
                              .d_logits_out = s.d_logits_out,
                              .d_next_token = s.d_next_token,
                              .d_taps_out = s.d_taps_out},
                             {.return_logits = s.d_logits_out != nullptr}, &input.draft.pos, tree);
    backed_up = true;
    auto ws = target.scratch_tail();
    CheckCuda(flint_spec_verify_accept_tree(proposal, s.d_next_token, s.d_logits_out, &input.verify,
                                            &device->output, tree, path, ws.device_ptr, ws.bytes,
                                            len, vocab, mode, stream));
    auto& out = device->output;
    target.EnqueueCommitDevice(len, &input.draft.pos, &out.accepted_draft_count, &out.error_code,
                               path);
    draft.EnqueueStoreContextDevice(s.d_taps_out, len, &input.draft.pos, &out.accepted_draft_count,
                                    &out.error_code, path);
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
  CheckCuda(cudaHostAlloc(&impl_->host_paths, 2 * sizeof(SpecAcceptPath), cudaHostAllocDefault));
  for (auto& event : impl_->done_events)
    CheckCuda(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
  CheckCuda(cudaEventCreate(&impl_->start));
  CheckCuda(cudaEventCreate(&impl_->stop));
}
SpeculativeRunner::~SpeculativeRunner() = default;
DFlash2Runner& SpeculativeRunner::draft() { return impl_->draft; }
ForwardGraphStats SpeculativeRunner::graph_stats() const { return impl_->stats; }

SpeculativeRunner::AsyncSession SpeculativeRunner::StartAsync(const ForwardSpecRoundSpec& request,
                                                              const ForwardOptions& opts,
                                                              const SpecStopConfig& stops) {
  auto& c = *impl_;
  if (!opts.use_cuda_graph || !request.cache_graph) return {};
  if (c.async_slot) throw std::logic_error("async session still active");
  auto s = request;
  auto mode = Validate(s, opts, c.vocab);
  if (stops.num_stops < 0 || stops.num_stops > 16 ||
      stops.stochastic != (s.input.temperature > 0) || stops.max_context < s.input.pos ||
      uint32_t(stops.max_context) > c.capacity ||
      s.input.verify_len > uint32_t(stops.max_context - s.input.pos))
    throw std::invalid_argument("invalid async round");
  c.target.PrepareInGraphVerify(s.input.pos, s.input.verify_len);
  c.draft.ClearStoredContext();
  c.async_slot = &c.Prepare(s, mode);
  AsyncSession session(c, s.input.pos, s.input.verify_len);
  c.Upload(s.input, &stops);
  c.LaunchAsync(0, c.async_slot->graph, c.UseTree(s.input.verify_len, mode));
  return session;
}

SpeculativeRunner::AsyncSession::AsyncSession(Impl& runner, uint32_t pos, uint32_t len)
    : runner_(&runner), state_(AsyncState::kOneInFlight), pos_(pos), len_(len) {}

SpeculativeRunner::AsyncSession::~AsyncSession() { Release(); }
void SpeculativeRunner::AsyncSession::Release() noexcept {
  if (!runner_) return;
  // A failed launch/readback may have queued work without recording its completion event.
  if (state_ != AsyncState::kIdle) cudaStreamSynchronize(runner_->target.stream());
  runner_->async_slot = nullptr;
  runner_ = nullptr;
}
SpeculativeRunner::AsyncSession::AsyncSession(AsyncSession&& other) noexcept {
  *this = std::move(other);
}
SpeculativeRunner::AsyncSession& SpeculativeRunner::AsyncSession::operator=(
    AsyncSession&& other) noexcept {
  if (this != &other) {
    Release();
    runner_ = std::exchange(other.runner_, nullptr);
    state_ = other.state_;
    oldest_ = other.oldest_;
    pos_ = other.pos_;
    len_ = other.len_;
    last_committed_ = other.last_committed_;
  }
  return *this;
}

SpecVerifyOutput SpeculativeRunner::AsyncSession::WaitOldest() {
  if (!active() || state_ == AsyncState::kIdle)
    throw std::logic_error("no async round to wait for");
  CheckCuda(cudaEventSynchronize(runner_->done_events[oldest_]));
  auto out = runner_->host_outputs[oldest_];
  runner_->last_used_tree = runner_->slot_used_tree[oldest_];
  if (runner_->last_used_tree) runner_->last_path = runner_->host_paths[oldest_];
  oldest_ = 1 - oldest_;
  state_ = state_ == AsyncState::kTwoInFlight ? AsyncState::kOneInFlight : AsyncState::kIdle;
  return out;
}

SpeculativeRunner::AsyncRound SpeculativeRunner::AsyncSession::Step(bool chain_next) {
  if (!active() || state_ != AsyncState::kOneInFlight)
    throw std::logic_error("async step requires one in-flight round");
  if (chain_next) {
    state_ = AsyncState::kTwoInFlight;
    runner_->LaunchAsync(1 - oldest_, runner_->async_slot->chained_graph,
                         runner_->slot_used_tree[oldest_]);
  }
  AsyncRound round{WaitOldest(), pos_, len_, chain_next};
  last_committed_ = 0;
  if (round.output.error_code == SPEC_VERIFY_OK) {
    if (uint32_t(round.output.accepted_draft_count) >= len_)
      throw std::logic_error("invalid async accepted token count");
    last_committed_ = round.output.accepted_draft_count + 1;
    pos_ += last_committed_;
  }
  return round;
}

void SpeculativeRunner::AsyncSession::ExpectLookaheadSkipped() {
  if (!active() || state_ != AsyncState::kOneInFlight || !last_committed_)
    throw std::logic_error("no chained lookahead to verify");
  if (WaitOldest().error_code != SPEC_VERIFY_SKIPPED) {
    last_committed_ = 0;
    throw std::logic_error("terminal lookahead executed");
  }
}

void SpeculativeRunner::AsyncSession::RollbackShortened(uint32_t pos, uint32_t len,
                                                        uint32_t committed,
                                                        uint32_t graph_committed) {
  if (!active() || state_ != AsyncState::kIdle || !last_committed_ ||
      pos != pos_ - last_committed_ || len != len_ || graph_committed != last_committed_)
    throw std::logic_error("rollback requires the most recent completed round");
  if (runner_->target.RollbackInGraphVerify(
          pos, len, committed, graph_committed,
          runner_->last_used_tree ? &runner_->last_path : nullptr))
    CheckCuda(cudaStreamSynchronize(runner_->target.stream()));
  last_committed_ = 0;
}

void SpeculativeRunner::AsyncSession::DrainLookahead() {
  if (!active() || state_ != AsyncState::kOneInFlight)
    throw std::logic_error("no in-flight round to drain");
  WaitOldest();
  last_committed_ = 0;
}

void SpeculativeRunner::CommitSync(uint32_t pos, uint32_t len, uint32_t committed,
                                   const void* taps) {
  auto& c = *impl_;
  if (c.async_slot) throw std::logic_error("async session still active");
  const bool target_work =
      c.target.CommitVerify(pos, len, committed, c.last_used_tree ? &c.last_path : nullptr);
  c.last_used_tree = false;
  const bool draft_work = c.draft.StoreContextKv(taps, committed, pos);
  if (target_work || draft_work) CheckCuda(cudaStreamSynchronize(c.target.stream()));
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
    const bool use_tree = c.UseTree(in.verify_len, mode);
    CheckCuda(cudaMemcpyAsync(&c.host->output, &c.device->output, sizeof(SpecVerifyOutput),
                              cudaMemcpyDeviceToHost, stream));
    if (use_tree)
      CheckCuda(cudaMemcpyAsync(&c.host->path, &c.device->path, sizeof(SpecAcceptPath),
                                cudaMemcpyDeviceToHost, stream));
    CheckCuda(cudaStreamSynchronize(stream));
    c.last_used_tree = use_tree;
    if (use_tree) c.last_path = c.host->path;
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
