#include "runtime/engine_runtime.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <optional>
#include <random>
#include <span>
#include <thread>
#include <unordered_map>
#include <vector>

#include "common/cuda_check.h"
#include "common/json_output.h"
#include "loader/arenas.h"
#include "loader/kv_layout.h"
#include "loader/scratch_workspace.h"
#include "model/dflash2_forward.h"
#include "model/inkling2_forward.h"
#include "model/spec_round.h"
#include "ops/stub_ops.h"
#include "runtime/config.h"
#include "runtime/prefix_cache.h"
#include "runtime/sampler.h"

namespace flint {
namespace {
using Clock = std::chrono::steady_clock;
double Milliseconds(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
uint64_t NewSeed() {
  static std::atomic<uint64_t> sequence{(uint64_t(std::random_device{}()) << 32) ^
                                        uint64_t(Clock::now().time_since_epoch().count())};
  uint64_t seed;
  do {
    seed = ++sequence;
  } while (!seed);
  return seed;
}
struct Request {
  uint64_t id{};
  RequestParams params{};
  std::vector<int32_t> prompt, stops;
  std::optional<int32_t> eos_token_id;
  TokenCallback callback;
  void* data;
  std::atomic<bool> cancelled{};
  EngineTelemetry telemetry{};
  uint32_t prefill_chunks{};
  EngineStatus status = ENGINE_OK;
  EngineStopReason stop_reason = ENGINE_STOP_NONE;
  const char* error{};
  void Fail(EngineStatus code, const char* reason) {
    status = code;
    error = reason;
  }
  // Compute the visible prefix before publishing or committing a verify block.
  std::span<const int32_t> LimitBatch(std::span<const int32_t> tokens) {
    auto count = std::min<size_t>(tokens.size(), params.max_tokens - telemetry.decode_tokens);
    for (size_t i = 0; i < count; ++i) {
      if (tokens[i] == eos_token_id)
        stop_reason = ENGINE_STOP_EOS;
      else if (std::ranges::find(stops, tokens[i]) != stops.end())
        stop_reason = ENGINE_STOP_STOP_TOKEN;
      if (stop_reason != ENGINE_STOP_NONE) return tokens.first(i);
    }
    if (telemetry.decode_tokens + count == params.max_tokens) stop_reason = ENGINE_STOP_MAX_TOKENS;
    return tokens.first(count);
  }
  void EmitBatch(std::span<const int32_t> visible,
                 std::optional<uint32_t> accepted = std::nullopt) {
    if (cancelled) visible = {};
    if (accepted) {
      const auto emitted = std::min<size_t>(*accepted, visible.size());
      telemetry.spec_accepted += emitted;
      ++telemetry.spec_accept_hist[emitted];
    }
    if (visible.empty()) return;
    telemetry.decode_tokens += visible.size();
    EngineEvent event{.req_id = id,
                      .kind = ENGINE_EVENT_TOKENS,
                      .stop_reason = ENGINE_STOP_NONE,
                      .token_ids = visible.data(),
                      .n_tokens = visible.size(),
                      .telemetry = telemetry};
    callback(&event, data);
  }
};
struct Stream {
  cudaStream_t handle{};
  ~Stream() {
    if (handle) cudaStreamDestroy(handle);
  }
};
struct FreePinned {
  void operator()(void* ptr) const noexcept { cudaFreeHost(ptr); }
};

template <class T>
std::unique_ptr<T, FreePinned> AllocatePinned(size_t count) {
  T* ptr;
  CheckCuda(cudaHostAlloc(&ptr, count * sizeof(T), cudaHostAllocDefault));
  return std::unique_ptr<T, FreePinned>(ptr);
}

constexpr uint32_t kBlock = model::kDraftConfig.block_size;
constexpr size_t kTap = 4 * model::kHiddenSize;
constexpr size_t kVocab = model::kUnpaddedVocabSize;
PrefixCache AllocatePrefixCache(RuntimeConfig& cfg, const ModelConfig& c, bool with_draft) {
  size_t free, total;
  CheckCuda(cudaMemGetInfo(&free, &total));
  size_t budget = free - std::min(free, cfg.vram_reserve_bytes);
  size_t fixed = ComputeKvArenaSizes(c, with_draft).Fixed();
  if (cfg.prefix_cache_slots > budget / fixed)
    throw std::invalid_argument("prefix_cache_slots exceed free VRAM budget");
  auto capacity = KvStateArena::MaxFullSeqLenForBudget(c, budget - fixed * cfg.prefix_cache_slots,
                                                       with_draft, cfg.full_kv_format);
  if (!capacity || cfg.max_context > capacity)
    throw std::invalid_argument("max_context exceeds free KV VRAM budget");
  if (!cfg.max_context) cfg.max_context = capacity;
  return PrefixCache(cfg.prefix_cache_slots, c, cfg.max_context, with_draft);
}
struct DecodeState {
  uint32_t position;
  int32_t token;
};

class ModelExecutor {
 public:
  ModelExecutor(RuntimeConfig& cfg, cudaStream_t stream)
      : config_(cfg),
        stream_(stream),
        weights_(WeightsArena::Load(cfg.model_dir, stream,
                                    cfg.use_speculative ? cfg.draft_model_dir : "")),
        active_(weights_.view().has_draft),
        rows_(active_ ? std::max(kBlock, cfg.prefill_chunk_size) : cfg.prefill_chunk_size),
        scratch_(ScratchArena::Allocate(
            active_ ? std::max(cfg.scratch_bytes, (size_t{64} << 20) + DFlash2Runner::kScratchBytes)
                    : cfg.scratch_bytes)),
        target_scratch_(scratch_.view()),
        draft_scratch_(active_ ? DFlash2Runner::ReserveScratch(target_scratch_)
                               : ScratchArenaView{}),
        io_(ScratchArena::Allocate(
            rows_ * (model::kHiddenSize * sizeof(uint16_t) + 2 * sizeof(int32_t)) +
            kVocab * sizeof(float) * (active_ ? kBlock : 1) + 2048 +
            (active_ ? rows_ * kTap * sizeof(uint16_t) : 0))),
        cache_(AllocatePrefixCache(cfg, model_config(), active_)),
        host_ids_(AllocatePinned<int32_t>(2 * rows_)),
        host_logits_(AllocatePinned<float>(kVocab)),
        kv_(KvStateArena::Allocate(model_config(), cfg.max_context, active_, cfg.full_kv_format)),
        runner_(weights_.view(), kv_.view(), target_scratch_, stream,
                cfg.match_batched_reductions) {
    ScratchWorkspace ws(io_.view());
    ids_ = ws.Take<int32_t>(2 * rows_);
    hidden_ = ws.Take<uint16_t>(rows_ * model::kHiddenSize);
    logits_ = ws.Take<float>(kVocab * (active_ ? kBlock : 1));
    next_ = ws.Take<int32_t>(active_ ? kBlock : 1);
    for (auto& ev : prefill_done_) CheckCuda(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
    if (active_) {
      taps_ = ws.Take<uint16_t>(rows_ * kTap);
      speculative_.emplace(weights_.view(), kv_.view(), draft_scratch_, runner_);
    }
  }
  ~ModelExecutor() {
    for (auto ev : prefill_done_)
      if (ev) cudaEventDestroy(ev);
  }

  [[nodiscard]] const ModelConfig& model_config() const { return weights_.view().config; }
  bool speculative_active() const { return active_; }
  [[nodiscard]] PrefixCacheStats cache_stats() const { return cache_.stats(); }
  void InvalidateCache() { cache_.InvalidateAll(); }
  [[nodiscard]] ForwardGraphStats graph_stats() const {
    std::lock_guard lock(graph_mutex_);
    return graphs_;
  }
  [[nodiscard]] DecodeState Prefill(Request& r);
  void Decode(Request& r, DecodeState state);

 private:
  enum class Phase { kPrefill, kDecode };
  int32_t Forward(RequestParams&, std::span<const int32_t> input, uint32_t position, Phase,
                  bool head, bool capture_taps, bool async_prefill = false, int id_slot = 0);
  int32_t Sample(RequestParams& params, std::span<const float> logits) {
    return sampler_.Sample(logits, params.temperature, params.top_k, params.top_p, params.seed);
  }
  std::span<const float> HostLogits() const {
    return {host_logits_.get(), model_config().unpadded_vocab_size};
  }

  bool StoreContext(uint32_t rows, uint32_t pos) {
    return speculative_->draft().StoreContextKv(taps_, rows, pos);
  }
  void SpecRound(Request&, uint32_t& pos, int32_t& anchor, Clock::time_point decode_start);
  void PublishGraphs() {
    std::lock_guard lock(graph_mutex_);
    graphs_ =
        runner_.graph_stats() + (speculative_ ? speculative_->graph_stats() : ForwardGraphStats{});
  }
  const RuntimeConfig& config_;
  cudaStream_t stream_;
  WeightsArena weights_;
  const bool active_;
  const size_t rows_;
  ScratchArena scratch_;
  ScratchArenaView target_scratch_, draft_scratch_;
  ScratchArena io_;
  PrefixCache cache_;
  std::unique_ptr<int32_t, FreePinned> host_ids_;
  std::unique_ptr<float, FreePinned> host_logits_;
  KvStateArena kv_;
  InklingRunner runner_;
  std::optional<SpeculativeRunner> speculative_;
  uint16_t* taps_{};
  Sampler sampler_;
  int32_t *ids_, *next_;
  uint16_t* hidden_;
  float* logits_;
  cudaEvent_t prefill_done_[2]{};
  mutable std::mutex graph_mutex_;
  ForwardGraphStats graphs_{};
};

int32_t ModelExecutor::Forward(RequestParams& params, std::span<const int32_t> input,
                               uint32_t position, Phase phase, bool head, bool capture_taps,
                               bool async_prefill, int id_slot) {
  auto* host_slot = host_ids_.get() + size_t(id_slot) * rows_;
  auto* dev_slot = ids_ + size_t(id_slot) * rows_;
  std::ranges::copy(input, host_slot);
  CheckCuda(
      cudaMemcpyAsync(dev_slot, host_slot, input.size_bytes(), cudaMemcpyHostToDevice, stream_));
  const bool decode = phase == Phase::kDecode;
  const bool stochastic = params.temperature > 0;
  const ForwardRunSpec spec{.end_visit = model::kNumLogicalVisits,
                            .run_embed = 1,
                            .run_lm_head = head,
                            .is_decode = decode,
                            .reset_kv = position == 0,
                            .seq_len = static_cast<uint32_t>(input.size()),
                            .pos_offset = position,
                            .d_input_ids = dev_slot,
                            .d_hidden_out = hidden_,
                            .d_logits_out = logits_,
                            .d_next_token = next_,
                            .d_taps_out = capture_taps ? taps_ : nullptr};
  const ForwardOptions opts{
      .use_cuda_graph =
          config_.use_cuda_graph &&
          (decode || (input.size() > 32 && input.size() == config_.prefill_chunk_size)),
      .return_logits = head && (stochastic || (!decode && cache_.has_snapshots()))};
  if (async_prefill && !head) {
    runner_.RunAsync(spec, opts);
    if (opts.use_cuda_graph) PublishGraphs();
    return -1;
  }
  const auto out = runner_.Run(spec, opts);
  if (opts.use_cuda_graph) PublishGraphs();
  if (!opts.return_logits) return out.next_token_id;
  CheckCuda(cudaMemcpyAsync(host_logits_.get(), logits_, HostLogits().size_bytes(),
                            cudaMemcpyDeviceToHost, stream_));
  CheckCuda(cudaStreamSynchronize(stream_));
  return stochastic ? Sample(params, HostLogits()) : out.next_token_id;
}
DecodeState ModelExecutor::Prefill(Request& r) {
  auto& t = r.telemetry;
  auto start_prefill = Clock::now();
  const std::span<const int32_t> prompt(r.prompt);
  auto plan = cache_.Match(prompt);
  uint32_t pos = plan.matched_tokens;
  t.cached_prefix_tokens = t.prefill_tokens = pos;
  bool copied_state = plan.restore_slot >= 0;
  if (copied_state) cache_.Restore(plan.restore_slot, kv_.view(), stream_);
  int32_t token = 0;
  if (plan.use_cached_logits) {
    token = Sample(r.params, cache_.SlotLogits(plan.logits_slot));
  } else {
    cache_.OnKvWrite(pos);
    uint32_t last_complete_pos = pos;
    uint32_t draft_contiguous_from = model::DraftContextStart(pos);
    bool slot_pending[2]{false, false};
    int slot = 0;
    while (pos < prompt.size() && !r.cancelled) {
      if (slot_pending[slot]) {
        CheckCuda(cudaEventSynchronize(prefill_done_[slot]));
        slot_pending[slot] = false;
      }
      uint32_t chunk = std::min(config_.prefill_chunk_size, uint32_t(prompt.size()) - pos);
      if (plan.pin_pos > pos) chunk = std::min(chunk, plan.pin_pos - pos);
      auto input = prompt.subspan(pos, chunk);
      const uint32_t end = pos + chunk;
      const bool last = end == prompt.size();
      const uint32_t target_end =
          cache_.has_snapshots() && end <= plan.pin_pos ? plan.pin_pos : prompt.size();
      const uint32_t lo = std::max(pos, model::DraftContextStart(target_end));
      const bool capture = active_ && lo < end;
      const bool async_chunk = !last && !(cache_.has_snapshots() && end == plan.pin_pos);
      token = Forward(r.params, input, pos, Phase::kPrefill, last, capture, async_chunk, slot);
      if (capture)
        speculative_->draft().StoreContextKv(taps_ + size_t(lo - pos) * kTap, end - lo, lo);
      if (async_chunk) {
        CheckCuda(cudaEventRecord(prefill_done_[slot], stream_));
        slot_pending[slot] = true;
        slot ^= 1;
      } else {
        slot_pending[0] = slot_pending[1] = false;
      }
      if (lo > pos) draft_contiguous_from = std::min(lo, end);
      if (draft_contiguous_from <= model::DraftContextStart(end)) last_complete_pos = end;
      ++r.prefill_chunks;
      pos += chunk;
      cache_.AppendLive(input);
      t.prefill_tokens = pos;
      if (cache_.has_snapshots() && (pos == plan.pin_pos || last) && !r.cancelled) {
        std::span<const float> logits;
        if (last) logits = HostLogits();
        cache_.Save(prompt.first(pos), kv_.view(), logits, stream_);
        copied_state = true;
      }
    }
    if (slot_pending[0] || slot_pending[1]) CheckCuda(cudaStreamSynchronize(stream_));
    if (active_ && r.cancelled && pos != last_complete_pos) {
      cache_.OnKvWrite(last_complete_pos);
      // The live convolution and ring states have advanced beyond the rewind.
      // Only a saved snapshot can resume from a nonzero earlier boundary.
      cache_.DiscardLive();
    }
  }
  if (copied_state || active_) CheckCuda(cudaStreamSynchronize(stream_));
  t.prefill_ms = Milliseconds(start_prefill);
  return {.position = pos, .token = token};
}

void CheckVerifyResult(int error) {
  switch (error) {
    case SPEC_VERIFY_OK:
      break;
    case SPEC_VERIFY_INVALID_PARAM:
      throw std::invalid_argument("invalid verification parameters");
    case SPEC_VERIFY_NO_FINITE_LOGITS:
      throw std::invalid_argument("no finite logits");
    case SPEC_VERIFY_DRAFT_OUTSIDE_SUPPORT:
      throw std::invalid_argument("draft outside proposal support");
    case SPEC_VERIFY_INVALID_CANDIDATE:
      throw std::invalid_argument("invalid candidate ID");
    case SPEC_VERIFY_EMPTY_RESIDUAL:
      throw std::logic_error("empty residual distribution");
    default:
      throw std::logic_error("unknown verification error");
  }
}

void ModelExecutor::SpecRound(Request& r, uint32_t& pos, int32_t& anchor,
                              Clock::time_point decode_start) {
  auto& p = r.params;
  auto& t = r.telemetry;
  const uint32_t len = std::min(config_.spec_verify_len, config_.max_context - pos);
  auto can_chain = [&] {
    return config_.max_context - pos >= 2 * len && p.max_tokens - t.decode_tokens > len + 1 &&
           !r.cancelled;
  };
  const ForwardSpecRoundSpec spec{
      .input = {anchor, int(pos), len, p.temperature, std::max(0.f, p.top_p), p.top_k, p.seed},
      .d_input_ids = ids_,
      .d_hidden_out = hidden_,
      .d_logits_out = logits_,
      .d_next_token = next_,
      .d_taps_out = taps_,
      .cache_graph = len == config_.spec_verify_len};
  const ForwardOptions opts{.use_cuda_graph = config_.use_cuda_graph};
  int slot = 0;
  bool async = false;
  if (opts.use_cuda_graph && spec.cache_graph && r.stops.size() <= 16 && can_chain()) {
    SpecStopConfig stops{.eos_token_id = r.eos_token_id.value_or(-1),
                         .num_stops = int(r.stops.size()),
                         .max_context = int(config_.max_context),
                         .stochastic = p.temperature > 0};
    std::ranges::copy(r.stops, stops.stop_token_ids);
    async = speculative_->BeginAsync(spec, opts, stops, slot);
  }
  try {
    do {
      const bool ahead = async && can_chain();
      if (ahead) speculative_->ChainAsync(1 - slot);
      auto out = async ? speculative_->WaitAsync(slot) : speculative_->Run(spec, opts).output;
      if (opts.use_cuda_graph) PublishGraphs();
      if (out.error_code != SPEC_VERIFY_OK) {
        if (!async) runner_.CommitVerify(pos, len, 0);
        CheckVerifyResult(out.error_code);
      }
      p.seed = out.next_seed;
      const uint32_t accepted = out.accepted_draft_count;
      const auto tokens = std::span(out.tokens).first(accepted + 1);
      auto visible = r.LimitBatch(tokens);
      // A stop prediction consumes its predecessor, including when it is hidden.
      const uint32_t committed = visible.size() + (r.stop_reason == ENGINE_STOP_EOS ||
                                                   r.stop_reason == ENGINE_STOP_STOP_TOKEN);
      const bool shortened = committed < tokens.size();
      // A terminal token is known before callbacks. Drain the veto before
      // using the preceding round's backup and traces for a shorter commit.
      const bool terminal_ahead =
          ahead && (r.stop_reason == ENGINE_STOP_EOS || r.stop_reason == ENGINE_STOP_STOP_TOKEN);
      if (terminal_ahead && speculative_->WaitAsync(1 - slot).error_code != SPEC_VERIFY_SKIPPED)
        throw std::logic_error("terminal lookahead executed");
      if (!async || (shortened && (!ahead || terminal_ahead))) {
        if (async) {
          runner_.BeginExternalVerify(pos, len);
          runner_.MarkInGraphCommitted(pos, len, tokens.size());
        }
        const bool target_work = runner_.CommitVerify(pos, len, committed);
        const bool draft_work = !async && StoreContext(committed, pos);
        if (target_work || draft_work) CheckCuda(cudaStreamSynchronize(stream_));
      }
      cache_.OnKvWrite(pos);
      cache_.AppendLive({&anchor, 1});
      cache_.AppendLive(tokens.first(committed - 1));
      pos += committed;
      anchor = tokens.back();
      ++t.decode_rounds;
      t.decode_ms = Milliseconds(decode_start);
      r.EmitBatch(visible, accepted);
      if (!ahead || terminal_ahead) break;
      slot = 1 - slot;
      if (r.cancelled || r.stop_reason != ENGINE_STOP_NONE) {
        speculative_->WaitAsync(slot);
        // Host cancellation can race a round which already updated live state.
        cache_.DiscardLive();
        break;
      }
    } while (true);
  } catch (...) {
    speculative_->DrainAsync();
    throw;
  }
}

void ModelExecutor::Decode(Request& r, DecodeState state) {
  auto [pos, token] = state;
  auto& t = r.telemetry;
  r.EmitBatch(r.LimitBatch({&token, 1}));
  const auto decode_start = Clock::now();
  while (!r.cancelled && r.stop_reason == ENGINE_STOP_NONE) {
    if (pos >= config_.max_context) {
      r.stop_reason = ENGINE_STOP_CONTEXT_LIMIT;
      break;
    }
    if (active_ && r.params.max_tokens - t.decode_tokens > 1 && config_.max_context - pos > 1) {
      SpecRound(r, pos, token, decode_start);
      continue;
    }
    auto fed_token = token;
    token = Forward(r.params, {&fed_token, 1}, pos, Phase::kDecode, true, active_);
    if (active_) {
      StoreContext(1, pos);
      CheckCuda(cudaStreamSynchronize(stream_));
    }
    cache_.OnKvWrite(pos);
    cache_.AppendLive({&fed_token, 1});
    ++pos;
    ++t.decode_rounds;
    t.decode_ms = Milliseconds(decode_start);
    r.EmitBatch(r.LimitBatch({&token, 1}));
  }
  if (t.decode_rounds) t.decode_ms = Milliseconds(decode_start);
}
void RunSmoke(ScratchArenaView scratch, cudaStream_t stream, Request& r) {
  auto p = static_cast<float*>(scratch.device_ptr);
  auto start = Clock::now();
  CheckCuda(cudaMemsetAsync(p, 0, sizeof(float), stream));
  CheckCuda(cudaStreamSynchronize(stream));
  r.telemetry.prefill_ms = Milliseconds(start);
  r.telemetry.prefill_tokens = r.prompt.size();
  start = Clock::now();
  SmokeAddParams add{.input = p, .output = p + 1, .n = 1, .bias = 42.f};
  CheckCuda(flint_launch_smoke_add_f32(&add, stream));
  float value;
  CheckCuda(cudaMemcpyAsync(&value, p + 1, sizeof(value), cudaMemcpyDeviceToHost, stream));
  CheckCuda(cudaStreamSynchronize(stream));
  if (value != 42.f) throw std::runtime_error("smoke_add returned unexpected value");
  r.telemetry.decode_ms = Milliseconds(start);
  r.telemetry.decode_rounds = 1;
  int32_t token = static_cast<int32_t>(value);
  r.EmitBatch(r.LimitBatch({&token, 1}));
  if (!r.telemetry.decode_tokens) {
    r.telemetry.decode_rounds = 0;
    return;
  }
  r.stop_reason =
      r.telemetry.decode_tokens >= r.params.max_tokens ? ENGINE_STOP_MAX_TOKENS : ENGINE_STOP_EOS;
}
}  // namespace

struct EngineRuntime::Impl {
  RuntimeConfig config;
  cudaDeviceProp gpu{};
  Stream stream;
  std::optional<ModelExecutor> model;
  std::optional<ScratchArena> smoke;
  std::mutex mutex;
  std::condition_variable ready;
  std::deque<std::unique_ptr<Request>> queue;
  std::unordered_map<uint64_t, Request*> pending;
  bool stopping = false;
  uint64_t submitted{}, completed{}, cancellations{};
  uint64_t total_prefill_chunks{}, total_prefill_tokens{}, total_cached_prefix_tokens{},
      total_decode_tokens{}, total_decode_rounds{}, total_spec_accepted{};
  PrefixCacheStats cache_stats{};  // Published with completed_requests under mutex.
  std::thread worker;

  explicit Impl(const char* json);
  ~Impl();
  void CopyRequest(Request& r, const RequestParams* params, const int32_t* ids, size_t count,
                   size_t media_count) const;
  void Execute(Request& r);
  void Finish(Request& r);
  void Work();
};
void EngineRuntime::Impl::Execute(Request& r) {
  if (r.status != ENGINE_OK || r.cancelled) return;
  if (!r.params.max_tokens) {
    r.telemetry.prefill_tokens = r.prompt.size();
    r.stop_reason = ENGINE_STOP_MAX_TOKENS;
    return;
  }
  if (model) {
    auto state = model->Prefill(r);
    model->Decode(r, state);
  } else {
    RunSmoke(smoke->view(), stream.handle, r);
  }
}
void EngineRuntime::Impl::Finish(Request& r) {
  {
    std::lock_guard lock(mutex);
    pending.erase(r.id);
    ++completed;
    total_prefill_chunks += r.prefill_chunks;
    total_prefill_tokens += r.telemetry.prefill_tokens;
    total_cached_prefix_tokens += r.telemetry.cached_prefix_tokens;
    total_decode_tokens += r.telemetry.decode_tokens;
    total_decode_rounds += r.telemetry.decode_rounds;
    total_spec_accepted += r.telemetry.spec_accepted;
    if (model) cache_stats = model->cache_stats();
    if (r.cancelled) r.Fail(ENGINE_ERR_CANCELLED, "request cancelled");
  }
  EngineEvent terminal{.req_id = r.id,
                       .kind = r.status == ENGINE_OK ? ENGINE_EVENT_DONE : ENGINE_EVENT_ERROR,
                       .status = r.status,
                       .stop_reason = r.status == ENGINE_OK ? r.stop_reason : ENGINE_STOP_NONE,
                       .telemetry = r.telemetry,
                       .error_message = r.error};
  r.callback(&terminal, r.data);
}
void EngineRuntime::Impl::Work() {
  auto device_status = cudaSetDevice(0);
  for (;;) {
    std::unique_ptr<Request> r;
    {
      std::unique_lock lock(mutex);
      ready.wait(lock, [&] { return stopping || !queue.empty(); });
      if (queue.empty()) return;
      r = std::move(queue.front());
      queue.pop_front();
    }
    try {
      CheckCuda(device_status);
      Execute(*r);
    } catch (const std::exception& err) {
      if (model) model->InvalidateCache();
      cudaStreamSynchronize(stream.handle);
      r->Fail(ENGINE_ERR_INTERNAL, err.what());
      Finish(*r);
      continue;
    }
    Finish(*r);
  }
}
void EngineRuntime::Impl::CopyRequest(Request& r, const RequestParams* p, const int32_t* ids,
                                      size_t n, size_t media) const {
  if (!p || !ids || !n || media || (p->n_stop_token_ids && !p->stop_token_ids) ||
      std::isnan(p->temperature) || p->temperature < 0 || std::isnan(p->top_p) || p->top_p > 1 ||
      p->top_k < 0)
    return r.Fail(ENGINE_ERR_INVALID_INPUT, "invalid text request or sampling parameters");
  if (n > UINT32_MAX || (model && n > config.max_context))
    return r.Fail(ENGINE_ERR_CONTEXT_OVERFLOW, "prompt exceeds context capacity");
  if (model && std::any_of(ids, ids + n, [&](int32_t id) {
        return id < 0 || uint32_t(id) >= model->model_config().vocab_size;
      }))
    return r.Fail(ENGINE_ERR_INVALID_INPUT, "prompt token outside vocabulary");
  r.prompt.assign(ids, ids + n);
  if (p->n_stop_token_ids)
    r.stops.assign(p->stop_token_ids, p->stop_token_ids + p->n_stop_token_ids);
  if (model && !p->ignore_eos) r.eos_token_id = model->model_config().eos_token_id;
  r.params = *p;
  r.params.stop_token_ids = r.stops.data();
  if (!r.params.seed) r.params.seed = NewSeed();
}
EngineRuntime::Impl::Impl(const char* json) : config(RuntimeConfig::Parse(json)) {
  CheckCuda(cudaSetDevice(0));
  CheckCuda(cudaGetDeviceProperties(&gpu, 0));
  CheckCuda(cudaStreamCreateWithFlags(&stream.handle, cudaStreamNonBlocking));
  if (config.model_dir.empty())
    smoke.emplace(ScratchArena::Allocate(2 * sizeof(float)));
  else
    model.emplace(config, stream.handle);
  worker = std::thread(&Impl::Work, this);
}

EngineRuntime::Impl::~Impl() {
  {
    std::lock_guard lock(mutex);
    stopping = true;
    for (auto [id, r] : pending) r->cancelled = true;
  }
  ready.notify_one();
  worker.join();
}

EngineRuntime::EngineRuntime(const char* json) : impl_(std::make_unique<Impl>(json)) {}
EngineRuntime::~EngineRuntime() = default;

uint64_t EngineRuntime::Submit(const RequestParams* params, const int32_t* ids, size_t n,
                               size_t media, TokenCallback cb, void* data) {
  auto r = std::make_unique<Request>();
  r->callback = cb;
  r->data = data;
  impl_->CopyRequest(*r, params, ids, n, media);
  std::lock_guard lock(impl_->mutex);
  if (impl_->stopping) return 0;
  const uint64_t id = impl_->submitted + 1;
  r->id = id;
  impl_->pending.emplace(id, r.get());
  try {
    impl_->queue.push_back(std::move(r));
  } catch (...) {
    impl_->pending.erase(id);
    throw;
  }
  impl_->submitted = id;
  impl_->ready.notify_one();
  return id;
}
void EngineRuntime::Cancel(uint64_t id) {
  std::lock_guard lock(impl_->mutex);
  if (!id || id > impl_->submitted) return;
  ++impl_->cancellations;
  if (auto it = impl_->pending.find(id); it != impl_->pending.end()) it->second->cancelled = true;
}
std::string EngineRuntime::StatsJson() const {
  size_t free, total;
  CheckCuda(cudaSetDevice(0));
  CheckCuda(cudaMemGetInfo(&free, &total));
  auto& e = *impl_;
  std::lock_guard lock(e.mutex);
  const auto graphs = e.model ? e.model->graph_stats() : ForwardGraphStats{};
  const char* full_kv_format = e.config.full_kv_format == FLINT_KV_NVFP4 ? "nvfp4" : "bf16";
  return Encode(Object{{"abi_version", FLINT_ENGINE_ABI_VERSION},
                       {"mode", e.model ? "model" : "smoke"},
                       {"gpu_name", e.gpu.name},
                       {"sm_major", e.gpu.major},
                       {"sm_minor", e.gpu.minor},
                       {"vram_total_bytes", total},
                       {"vram_free_bytes", free},
                       {"vram_reserve_bytes", e.config.vram_reserve_bytes},
                       {"max_context", e.config.max_context},
                       {"full_kv_format", full_kv_format},
                       {"prefill_chunk_size", e.config.prefill_chunk_size},
                       {"use_cuda_graph", e.config.use_cuda_graph},
                       {"use_speculative", e.config.use_speculative},
                       {"spec_verify_len", e.config.spec_verify_len},
                       {"speculative_active", e.model && e.model->speculative_active()},
                       {"total_prefill_chunks", e.total_prefill_chunks},
                       {"total_prefill_tokens", e.total_prefill_tokens},
                       {"total_cached_prefix_tokens", e.total_cached_prefix_tokens},
                       {"total_decode_tokens", e.total_decode_tokens},
                       {"total_decode_rounds", e.total_decode_rounds},
                       {"total_spec_accepted", e.total_spec_accepted},
                       {"prefix_cache_slots", e.model ? e.config.prefix_cache_slots : 0},
                       {"prefix_cache_used_slots", e.cache_stats.used_slots},
                       {"prefix_cache_hits", e.cache_stats.hits},
                       {"prefix_cache_misses", e.cache_stats.misses},
                       {"prefix_cache_saved_tokens", e.cache_stats.saved_tokens},
                       {"submitted_requests", e.submitted},
                       {"completed_requests", e.completed},
                       {"cancelled_requests", e.cancellations},
                       {"queued_requests", e.queue.size()},
                       {"active_requests", e.pending.size() - e.queue.size()},
                       {"graph_captures", graphs.captures},
                       {"graph_launches", graphs.launches}});
}
}  // namespace flint
