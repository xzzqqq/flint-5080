#include "runtime/model_executor.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <random>

#include "common/cuda_check.h"
#include "loader/kv_layout.h"
#include "loader/scratch_workspace.h"
#include "ops/stub_ops.h"

namespace flint {
namespace {
using Clock = std::chrono::steady_clock;
uint64_t NewSeed() {
  static std::atomic<uint64_t> sequence{(uint64_t(std::random_device{}()) << 32) ^
                                        uint64_t(Clock::now().time_since_epoch().count())};
  uint64_t seed;
  do {
    seed = ++sequence;
  } while (!seed);
  return seed;
}
double Milliseconds(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
constexpr uint32_t kBlock = model::kDraftConfig.block_size;
constexpr size_t kTap = 4 * model::kHiddenSize;
constexpr size_t kVocab = model::kUnpaddedVocabSize;
PrefixCache AllocatePrefixCache(RuntimeConfig& cfg, const ModelConfig& c, bool with_draft,
                                uint32_t& fixed_slots) {
  size_t free, total;
  CheckCuda(cudaMemGetInfo(&free, &total));
  size_t budget = free - std::min(free, cfg.vram_reserve_bytes);
  size_t fixed = ComputeKvArenaSizes(c, with_draft).Fixed();
  if (cfg.prefix_cache_slots > budget / fixed)
    throw std::invalid_argument("prefix_cache_slots exceed free VRAM budget");
  auto capacity_for = [&](uint32_t slots) {
    return KvStateArena::MaxFullSeqLenForBudget(c, budget - fixed * cfg.prefix_cache_slots,
                                                with_draft, cfg.full_kv_format, slots);
  };
  auto capacity = capacity_for(fixed_slots);
  if (fixed_slots == 2 && !cfg.max_context && capacity < 2 * kNvfp4BlockTokens) {
    fixed_slots = 1;
    capacity = capacity_for(fixed_slots);
  }
  if (!capacity || cfg.max_context > capacity)
    throw std::invalid_argument("max_context exceeds free KV VRAM budget");
  if (!cfg.max_context) cfg.max_context = capacity;
  return PrefixCache(cfg.prefix_cache_slots, c, cfg.max_context, with_draft, cfg.full_kv_format,
                     {cfg.host_cache_bytes, cfg.host_cache_min_tokens, fixed_slots});
}
size_t ScratchBudget(const RuntimeConfig& cfg, bool active, size_t c2_min) {
  if (!active) return cfg.scratch_bytes;
  constexpr size_t draft = DFlash2Runner::kScratchBytes;
  const size_t c1_target = 64ull << 20;
  const size_t c2_target = c2_min ? c2_min + draft : 0;
  return std::max(cfg.scratch_bytes, draft + std::max(c1_target, c2_target));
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
}  // namespace

void Request::CopyInputs(const RequestParams* p, const int32_t* ids, size_t n, size_t media,
                         const ModelConfig* model, uint32_t max_context) {
  if (!p || !ids || !n || media || (p->n_stop_token_ids && !p->stop_token_ids) ||
      !std::isfinite(p->temperature) || p->temperature < 0 || std::isnan(p->top_p) ||
      p->top_p > 1 || p->top_k < 0)
    return Fail(ENGINE_ERR_INVALID_INPUT, "invalid text request or sampling parameters");
  if (n > UINT32_MAX || (model && n > max_context))
    return Fail(ENGINE_ERR_CONTEXT_OVERFLOW, "prompt exceeds context capacity");
  if (model && std::any_of(ids, ids + n,
                           [&](int32_t id) { return id < 0 || uint32_t(id) >= model->vocab_size; }))
    return Fail(ENGINE_ERR_INVALID_INPUT, "prompt token outside vocabulary");
  prompt.assign(ids, ids + n);
  if (p->n_stop_token_ids) stops.assign(p->stop_token_ids, p->stop_token_ids + p->n_stop_token_ids);
  if (model && !p->ignore_eos) eos_token_id = model->eos_token_id;
  params = *p;
  params.stop_token_ids = stops.data();
  if (!params.seed) params.seed = NewSeed();
}

// Compute the visible prefix before publishing or committing a verify block.
std::span<const int32_t> Request::LimitBatch(std::span<const int32_t> tokens) {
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
void Request::EmitBatch(std::span<const int32_t> visible, std::optional<uint32_t> accepted) {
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
template <class T>
std::unique_ptr<T, ModelExecutor::FreePinned> ModelExecutor::AllocatePinned(size_t count) {
  T* ptr;
  CheckCuda(cudaHostAlloc(&ptr, count * sizeof(T), cudaHostAllocDefault));
  return std::unique_ptr<T, FreePinned>(ptr);
}
ModelExecutor::ModelExecutor(RuntimeConfig& cfg, cudaStream_t stream,
                             const std::atomic<bool>& waiting)
    : config_(cfg),
      has_waiting_request_(waiting),
      stream_(stream),
      weights_(WeightsArena::Load(cfg.model_dir, stream,
                                  cfg.use_speculative ? cfg.draft_model_dir : "")),
      active_(weights_.view().has_draft),
      fixed_slots_(cfg.max_context && cfg.max_context < 2 * kNvfp4BlockTokens ? 1
                                                                              : cfg.max_concurrent),
      rows_(active_ ? std::max(kBlock, cfg.prefill_chunk_size) : cfg.prefill_chunk_size),
      c2_scratch_min_(
          active_ && fixed_slots_ == 2 ? C2BatchRunner::SpecScratchBytes(cfg.spec_verify_len) : 0),
      scratch_(ScratchArena::Allocate(ScratchBudget(cfg, active_, c2_scratch_min_))),
      target_scratch_(scratch_.view()),
      draft_scratch_(active_ ? DFlash2Runner::ReserveScratch(target_scratch_) : ScratchArenaView{}),
      io_(ScratchArena::Allocate(rows_ *
                                     (model::kHiddenSize * sizeof(uint16_t) + 2 * sizeof(int32_t)) +
                                 kVocab * sizeof(float) * (active_ ? kBlock : 1) * fixed_slots_ +
                                 2048 + (active_ ? rows_ * kTap * sizeof(uint16_t) : 0))),
      cache_(AllocatePrefixCache(cfg, model_config(), active_, fixed_slots_)),
      host_ids_(AllocatePinned<int32_t>(2 * rows_)),
      host_logits_(AllocatePinned<float>(kVocab)),
      kv_(KvStateArena::Allocate(model_config(), cfg.max_context, active_, cfg.full_kv_format,
                                 fixed_slots_)),
      half_cap_(fixed_slots_ == 2 ? (cfg.max_context / 2) & ~(kNvfp4BlockTokens - 1) : 0),
      full_(kv_.slot_view(0, 0, cfg.max_context)),
      windows_{half_cap_ ? kv_.slot_view(0, 0, half_cap_) : full_,
               half_cap_ ? kv_.slot_view(1, half_cap_, cfg.max_context - half_cap_)
                         : KvStateArenaView{}} {
  ScratchWorkspace ws(io_.view());
  ids_ = ws.Take<int32_t>(2 * rows_);
  hidden_ = ws.Take<uint16_t>(rows_ * model::kHiddenSize);
  logits_ = ws.Take<float>(kVocab * (active_ ? kBlock : 1) * fixed_slots_);
  next_ = ws.Take<int32_t>(active_ ? kBlock : 1);
  runner_[0].emplace(weights_.view(), full_, target_scratch_, stream, cfg.match_batched_reductions);
  if (active_) {
    taps_ = ws.Take<uint16_t>(rows_ * kTap);
    speculative_[0].emplace(weights_.view(), full_, draft_scratch_, *runner_[0]);
  }
  if (half_cap_) {
    auto head = target_scratch_;
    ScratchArenaView tail{};
    if (active_) {
      // Round the split down for arbitrary byte budgets. Keep the full target view for C1.
      constexpr auto bytes = DFlash2Runner::kScratchBytes;
      if (head.bytes < bytes) throw std::length_error("insufficient second draft scratch");
      head.bytes = (head.bytes - bytes) & ~size_t{255};
      if (head.bytes < c2_scratch_min_)
        throw std::length_error("C2 target overlaps second draft scratch");
      tail = {static_cast<std::byte*>(head.device_ptr) + head.bytes, bytes};
    }
    runner_[1].emplace(weights_.view(), windows_[1], head, stream, cfg.match_batched_reductions);
    if (active_) speculative_[1].emplace(weights_.view(), windows_[1], tail, *runner_[1]);
    c2_.emplace(weights_.view(), windows_,
                std::array<DFlash2Runner*, 2>{active_ ? &speculative_[0]->draft() : nullptr,
                                              active_ ? &speculative_[1]->draft() : nullptr},
                head, logits_, stream, cfg.match_batched_reductions);
  }
  for (auto& ev : prefill_done_) CheckCuda(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
}
ModelExecutor::~ModelExecutor() {
  for (auto ev : prefill_done_)
    if (ev) cudaEventDestroy(ev);
}
void ModelExecutor::FailSlot(int s) {
  runner_[s]->CancelExternalVerify();
  cudaStreamSynchronize(stream_);
  cache_.InvalidateSlot(s);
}
void ModelExecutor::CancelSlot(int s, const ActiveSlot& slot) {
  // Preserve the legacy live-only AR prefill resume at a completed chunk.
  if (config_.max_concurrent == 1 && !config_.host_cache_bytes && !cache_.has_snapshots() &&
      !active_ && slot.phase == Phase::kPrefill)
    return;
  cache_.DiscardLive(s);
}
ForwardGraphStats ModelExecutor::graph_stats() const {
  std::lock_guard lock(graph_mutex_);
  return graphs_;
}
void ModelExecutor::PublishGraphs() {
  std::lock_guard lock(graph_mutex_);
  graphs_ = {};
  for (int s = 0; s < 2; ++s) {
    if (runner_[s]) graphs_ = graphs_ + runner_[s]->graph_stats();
    if (speculative_[s]) graphs_ = graphs_ + speculative_[s]->graph_stats();
  }
  if (c2_) graphs_ = graphs_ + c2_->graph_stats();
}
int32_t ModelExecutor::Forward(int s, RequestParams& params, std::span<const int32_t> input,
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
                            .reset_kv = position == 0 && !half_cap_,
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
      .return_logits =
          head && (stochastic || (!decode && ((!s && cache_.has_snapshots()) ||
                                              cache_.ShouldSaveHost(position + input.size()))))};
  if (async_prefill && !head) {
    runner_[s]->RunAsync(spec, opts);
    if (opts.use_cuda_graph) PublishGraphs();
    return -1;
  }
  const auto out = runner_[s]->Run(spec, opts);
  if (opts.use_cuda_graph) PublishGraphs();
  if (!opts.return_logits) return out.next_token_id;
  CheckCuda(cudaMemcpyAsync(host_logits_.get(), logits_, HostLogits().size_bytes(),
                            cudaMemcpyDeviceToHost, stream_));
  CheckCuda(cudaStreamSynchronize(stream_));
  return stochastic ? Sample(params, HostLogits()) : out.next_token_id;
}
// Slot 1 and long solo histories share the upper token window. Transfer ownership
// before touching it, including when a host checkpoint restores directly into it.
void ModelExecutor::OwnUpper(int s) {
  if (!half_cap_ || s == upper_owner_) return;
  int old = upper_owner_;
  uint32_t boundary = old ? 0 : half_cap_;
  cache_.SpillBeforeKvWrite(old, boundary, View(old), target_scratch_, stream_);
  cache_.OnKvWrite(boundary, old);
  if (old) cache_.DiscardLive(old);
  upper_owner_ = s;
}

void ModelExecutor::Begin(int s, ActiveSlot& slot) {
  auto& r = *slot.req;
  slot.phase = Phase::kPrefill;
  slot.prefill_start = Clock::now();
  if (s || r.prompt.size() > half_cap_) OwnUpper(s);
  auto& plan = slot.plan;
  plan = cache_.Match(r.prompt, s);
  auto& kv = View(s);
  // RestoreHost protects the matched entry while spilling other destination
  // residents and calls OnKvWrite(0,s) before unpacking the first block.
  if (plan.host_entry >= 0)
    cache_.RestoreHost(plan.host_entry, kv, s, plan.restore_full_kv, target_scratch_, stream_);
  else if (plan.restore_slot >= 0)
    cache_.Restore(plan.restore_slot, kv, stream_);
  slot.pos = plan.matched_tokens;
  r.telemetry.prefill_tokens = r.telemetry.cached_prefix_tokens = slot.pos;
  slot.last_complete_pos = slot.pos;
  slot.draft_contiguous_from = model::DraftContextStart(slot.pos);
  if (plan.use_cached_logits)
    slot.token = Sample(r.params, plan.host_exact_logits ? cache_.HostEntryLogits(plan.host_entry)
                                                         : cache_.SlotLogits(plan.logits_slot));
  // An exact logits hit may also branch before the end of an older resident checkpoint.
  if (!plan.use_cached_logits || (config_.host_cache_bytes && r.params.max_tokens > 1)) {
    cache_.SpillBeforeKvWrite(s, slot.pos, kv, target_scratch_, stream_);
    cache_.OnKvWrite(slot.pos, s);
  }
  if (!slot.pos && half_cap_) {
    // InklingRunner's reset covers the entire allocation. Full KV is write-before-read.
    ZeroFixedKv(kv, ComputeKvArenaSizes(model_config(), active_), stream_);
  }
}

void ModelExecutor::Prefill(int s, ActiveSlot& slot, uint32_t ceiling, bool paired) {
  auto& r = *slot.req;
  auto& t = r.telemetry;
  const std::span<const int32_t> prompt(r.prompt);
  auto& pos = slot.pos;
  const auto& plan = slot.plan;
  const auto& kv = View(s);
  bool copied_state = plan.host_entry >= 0 || plan.restore_slot >= 0;
  bool pending[2]{};
  int buffer = 0;
  const bool l1 = !s && cache_.has_snapshots();
  const bool pin_checkpoint = plan.pin_pos && (l1 || cache_.ShouldSaveHost(plan.pin_pos));
  if (!s && !paired && prompt.size() > half_cap_) OwnUpper(0);
  const uint32_t chunk_limit =
      paired ? std::min(512u, config_.prefill_chunk_size) : config_.prefill_chunk_size;
  while (pos < prompt.size() && pos < ceiling && !r.cancelled) {
    if (pending[buffer]) CheckCuda(cudaEventSynchronize(prefill_done_[buffer]));
    uint32_t chunk = std::min({chunk_limit, uint32_t(prompt.size()) - pos, ceiling - pos});
    if (pin_checkpoint && plan.pin_pos > pos) chunk = std::min(chunk, plan.pin_pos - pos);
    const auto end = pos + chunk;
    const bool last = end == prompt.size();
    const bool pin = pin_checkpoint && end == plan.pin_pos;
    const auto target_end =
        pin_checkpoint && end <= plan.pin_pos ? plan.pin_pos : uint32_t(prompt.size());
    const auto lo = std::max(pos, model::DraftContextStart(target_end));
    const bool capture = active_ && lo < end;
    const bool async = !last && !pin && !paired;
    auto input = prompt.subspan(pos, chunk);
    slot.token = Forward(s, r.params, input, pos, Phase::kPrefill, last, capture, async, buffer);
    if (capture)
      speculative_[s]->draft().StoreContextKv(taps_ + size_t(lo - pos) * kTap, end - lo, lo);
    if (async) {
      CheckCuda(cudaEventRecord(prefill_done_[buffer], stream_));
      pending[buffer] = true;
      buffer ^= 1;
    } else
      pending[0] = pending[1] = false;
    if (lo > pos) slot.draft_contiguous_from = std::min(lo, end);
    if (slot.draft_contiguous_from <= model::DraftContextStart(end)) slot.last_complete_pos = end;
    ++r.prefill_chunks;
    t.prefill_tokens = pos = end;
    cache_.AppendLive(input, s);
    if ((last || pin) && !r.cancelled) {
      auto logits = last ? HostLogits() : std::span<const float>{};
      if (l1) cache_.Save(prompt.first(pos), kv, logits, stream_);
      if (cache_.ShouldSaveHost(pos)) cache_.SaveHost(prompt.first(pos), kv, s, logits, stream_);
      copied_state |= l1 || cache_.ShouldSaveHost(pos);
    }
    if (paired || (half_cap_ && has_waiting_request_.load(std::memory_order_relaxed))) break;
  }
  if (pending[0] || pending[1] || copied_state || active_)
    CheckCuda(cudaStreamSynchronize(stream_));
  t.prefill_ms = Milliseconds(slot.prefill_start);
  if (r.cancelled) {
    if (active_ && slot.last_complete_pos != pos) cache_.DiscardLive(s);
    return;
  }
  if (pos == prompt.size()) {
    slot.phase = Phase::kDecode;
    r.EmitBatch(r.LimitBatch({&slot.token, 1}));
    slot.decode_start = Clock::now();
  }
}

void ModelExecutor::SpecRound(int s, ActiveSlot& state, uint32_t ceiling, bool paired) {
  auto& r = *state.req;
  auto& pos = state.pos;
  auto& anchor = state.token;
  auto decode_start = state.decode_start;
  auto& p = r.params;
  auto& t = r.telemetry;
  const uint32_t len = std::min(config_.spec_verify_len, ceiling - pos);
  auto can_chain = [&] {
    return ceiling - pos >= 2 * len && p.max_tokens - t.decode_tokens > len + 1 && !r.cancelled &&
           !(half_cap_ && has_waiting_request_.load(std::memory_order_relaxed));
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
  auto& runner = *speculative_[s];
  SpeculativeRunner::AsyncSession session;
  if (!paired && opts.use_cuda_graph && spec.cache_graph && can_chain()) {
    if (r.stops.size() > 16) {
      spec_async_fallbacks_.fetch_add(1, std::memory_order_relaxed);
    } else {
      SpecStopConfig stops{.eos_token_id = r.eos_token_id.value_or(-1),
                           .num_stops = int(r.stops.size()),
                           .max_context = int(ceiling),
                           .stochastic = p.temperature > 0};
      std::ranges::copy(r.stops, stops.stop_token_ids);
      session = runner.StartAsync(spec, opts, stops);
    }
  }
  for (;;) {
    const auto round = session.active() ? session.Step(can_chain())
                                        : SpeculativeRunner::AsyncRound{
                                              runner.Run(spec, opts).output, pos, len, false};
    const auto& out = round.output;
    if (opts.use_cuda_graph) PublishGraphs();
    if (out.error_code != SPEC_VERIFY_OK) {
      if (!session.active()) runner.CommitSync(round.pos, round.len, 0, taps_);
      CheckVerifyResult(out.error_code);
    }
    p.seed = out.next_seed;
    const uint32_t accepted = out.accepted_draft_count;
    const auto tokens = std::span(out.tokens).first(accepted + 1);
    auto visible = r.LimitBatch(tokens);
    // A stop prediction consumes its predecessor, including when it is hidden.
    const bool terminal =
        r.stop_reason == ENGINE_STOP_EOS || r.stop_reason == ENGINE_STOP_STOP_TOKEN;
    const uint32_t committed = visible.size() + terminal;
    if (terminal && round.lookahead_launched) session.ExpectLookaheadSkipped();
    if (!session.active())
      runner.CommitSync(round.pos, round.len, committed, taps_);
    else if (committed < tokens.size() && (!round.lookahead_launched || terminal))
      session.RollbackShortened(round.pos, round.len, committed, tokens.size());
    cache_.OnKvWrite(pos, s);
    cache_.AppendLive({&anchor, 1}, s);
    cache_.AppendLive(tokens.first(committed - 1), s);
    pos += committed;
    anchor = tokens.back();
    ++t.decode_rounds;
    t.decode_ms = Milliseconds(decode_start);
    r.EmitBatch(visible, accepted);
    if (!round.lookahead_launched || terminal) break;
    if (r.cancelled || r.stop_reason != ENGINE_STOP_NONE) {
      session.DrainLookahead();
      // Host cancellation can race a round which already updated live state.
      cache_.DiscardLive(s);
      break;
    }
  }
}

void ModelExecutor::Decode(int s, ActiveSlot& state, uint32_t ceiling, bool paired, bool ar_only) {
  auto& r = *state.req;
  auto& pos = state.pos;
  auto& token = state.token;
  auto& t = r.telemetry;
  do {
    if (pos >= ceiling) {
      r.stop_reason = ENGINE_STOP_CONTEXT_LIMIT;
      break;
    }
    const bool spec = active_ && !ar_only && state.remaining() > 1 && ceiling - pos > 1;
    uint32_t chain_ceiling = ceiling;
    if (!s && !paired && upper_owner_) {
      // Keep a dormant slot 1 resident until a real write crosses the split.
      // Conditional lookahead observes the same boundary as the host.
      const auto width = spec ? std::min(config_.spec_verify_len, ceiling - pos) : 1u;
      if (uint64_t(pos) + width > half_cap_)
        OwnUpper(0);
      else
        chain_ceiling = half_cap_;
    }
    if (spec) {
      SpecRound(s, state, chain_ceiling, paired);
    } else {
      auto fed = token;
      token = Forward(s, r.params, {&fed, 1}, pos, Phase::kDecode, true, active_);
      if (active_) {
        speculative_[s]->draft().StoreContextKv(taps_, 1, pos);
        CheckCuda(cudaStreamSynchronize(stream_));
      }
      cache_.OnKvWrite(pos, s);
      cache_.AppendLive({&fed, 1}, s);
      ++pos;
      ++t.decode_rounds;
      t.decode_ms = Milliseconds(state.decode_start);
      r.EmitBatch(r.LimitBatch({&token, 1}));
    }
    if (paired || (half_cap_ && has_waiting_request_.load(std::memory_order_relaxed))) break;
  } while (!state.done());
  if (t.decode_rounds) t.decode_ms = Milliseconds(state.decode_start);
}

void ModelExecutor::Batch(std::array<ActiveSlot, 2>& slots) {
  const auto len = config_.spec_verify_len;
  const bool graph = config_.use_cuda_graph;
  auto finish_step = [&](int s, std::span<const int32_t> tokens, std::optional<uint32_t> accepted) {
    auto& state = slots[s];
    auto& r = *state.req;
    auto visible = r.LimitBatch(tokens);
    auto committed = uint32_t(visible.size()) +
                     (r.stop_reason == ENGINE_STOP_EOS || r.stop_reason == ENGINE_STOP_STOP_TOKEN);
    if (accepted && committed < tokens.size())
      c2_->RollbackShortened(s, state.pos, len, committed, tokens.size());
    cache_.OnKvWrite(state.pos, s);
    cache_.AppendLive({&state.token, 1}, s);
    cache_.AppendLive(tokens.first(committed - 1), s);
    state.pos += committed;
    state.token = tokens[committed - 1];
    ++r.telemetry.decode_rounds;
    r.telemetry.decode_ms = Milliseconds(state.decode_start);
    r.EmitBatch(visible, accepted);
  };
  std::array<SpecVerifyOutput, 2> verify{};
  std::array<C2BatchRunner::ArOutput, 2> ar{};
  if (active_) {
    std::array<SpecVerifyInput, 2> in;
    std::array<SpecSampleMode, 2> mode;
    for (int s = 0; s < 2; ++s) {
      auto& p = slots[s].req->params;
      in[s] = {slots[s].token,         int(slots[s].pos), len,   p.temperature,
               std::max(0.f, p.top_p), p.top_k,           p.seed};
      mode[s] = p.temperature == 0                        ? SPEC_SAMPLE_GREEDY
                : p.top_k || (p.top_p > 0 && p.top_p < 1) ? SPEC_SAMPLE_STOCHASTIC_FILTERED
                                                          : SPEC_SAMPLE_STOCHASTIC_FULL;
    }
    verify = c2_->RunSpecRound(in, mode, len, graph);
  } else {
    ar = c2_->RunArStep(
        {slots[0].token, slots[1].token}, {slots[0].pos, slots[1].pos},
        {slots[0].req->params.temperature > 0, slots[1].req->params.temperature > 0}, graph);
  }
  c2_rounds_.fetch_add(1, std::memory_order_relaxed);
  if (graph) PublishGraphs();
  for (int s = 0; s < 2; ++s) {
    auto& r = *slots[s].req;
    try {
      if (active_) {
        const auto& out = verify[s];
        CheckVerifyResult(out.error_code);
        if (out.accepted_draft_count < 0 || uint32_t(out.accepted_draft_count) >= len)
          throw std::runtime_error("invalid C2 accepted token count");
        r.params.seed = out.next_seed;
        finish_step(s, std::span(out.tokens).first(out.accepted_draft_count + 1),
                    out.accepted_draft_count);
      } else {
        const auto& out = ar[s];
        auto token = out.logits.empty() ? out.token : Sample(r.params, out.logits);
        finish_step(s, {&token, 1}, std::nullopt);
      }
    } catch (const std::exception& err) {
      FailSlot(s);
      r.Fail(ENGINE_ERR_INTERNAL, err.what());
    }
  }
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
}  // namespace flint
