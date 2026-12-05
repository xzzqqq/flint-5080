#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "engine_api.h"
#include "loader/arenas.h"
#include "model/c2_runner.h"
#include "model/spec_round.h"
#include "runtime/config.h"
#include "runtime/prefix_cache.h"
#include "runtime/sampler.h"

namespace flint {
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
  std::string error;
  void CopyInputs(const RequestParams* p, const int32_t* ids, size_t n, size_t media,
                  const ModelConfig* model, uint32_t max_context);
  void Fail(EngineStatus code, const char* reason) {
    status = code;
    error = reason;
  }
  std::span<const int32_t> LimitBatch(std::span<const int32_t> tokens);
  void EmitBatch(std::span<const int32_t> visible, std::optional<uint32_t> accepted = std::nullopt);
};

enum class Phase { kEmpty, kPrefill, kDecode };
struct ActiveSlot {
  std::unique_ptr<Request> req;
  Phase phase = Phase::kEmpty;
  PrefixPlan plan{};
  uint32_t pos{}, draft_contiguous_from{}, last_complete_pos{};
  std::chrono::steady_clock::time_point prefill_start{}, decode_start{};
  int32_t token{};
  bool paused_for_half_cap{};
  bool done() const {
    return req->cancelled || req->status != ENGINE_OK || req->stop_reason != ENGINE_STOP_NONE;
  }
  uint32_t remaining() const { return req->params.max_tokens - req->telemetry.decode_tokens; }
};

void RunSmoke(ScratchArenaView scratch, cudaStream_t stream, Request& r);

class ModelExecutor {
 public:
  ModelExecutor(RuntimeConfig& cfg, cudaStream_t stream, const std::atomic<bool>& waiting);
  ~ModelExecutor();
  [[nodiscard]] const ModelConfig& model_config() const { return weights_.view().config; }
  bool speculative_active() const { return active_; }
  uint32_t half_cap() const { return half_cap_; }
  uint32_t effective_max_concurrent() const { return half_cap_ ? 2u : 1u; }
  uint64_t c2_rounds() const { return c2_rounds_.load(std::memory_order_relaxed); }
  [[nodiscard]] PrefixCacheStats cache_stats() const { return cache_.stats(); }
  uint64_t spec_async_fallbacks() const {
    return spec_async_fallbacks_.load(std::memory_order_relaxed);
  }
  void FailSlot(int s);
  void CancelSlot(int s, const ActiveSlot& slot);
  [[nodiscard]] ForwardGraphStats graph_stats() const;
  void Begin(int s, ActiveSlot& slot);
  void Prefill(int s, ActiveSlot& slot, uint32_t ceiling, bool paired);
  void Decode(int s, ActiveSlot& slot, uint32_t ceiling, bool paired, bool ar_only = false);
  void Batch(std::array<ActiveSlot, 2>& slots);

 private:
  void OwnUpper(int s);
  const KvStateArenaView& View(int s) const { return s ? windows_[1] : full_; }
  int32_t Forward(int s, RequestParams&, std::span<const int32_t> input, uint32_t position, Phase,
                  bool head, bool capture_taps, bool async_prefill = false, int id_slot = 0);
  int32_t Sample(RequestParams& params, std::span<const float> logits) {
    return sampler_.Sample(logits, params.temperature, params.top_k, params.top_p, params.seed);
  }
  std::span<const float> HostLogits() const {
    return {host_logits_.get(), model_config().unpadded_vocab_size};
  }

  void SpecRound(int s, ActiveSlot&, uint32_t ceiling, bool paired);
  void PublishGraphs();
  struct FreePinned {
    void operator()(void* ptr) const noexcept { cudaFreeHost(ptr); }
  };
  template <class T>
  static std::unique_ptr<T, FreePinned> AllocatePinned(size_t count);
  const RuntimeConfig& config_;
  const std::atomic<bool>& has_waiting_request_;
  cudaStream_t stream_;
  WeightsArena weights_;
  const bool active_;
  uint32_t fixed_slots_;
  const size_t rows_, c2_scratch_min_;
  ScratchArena scratch_;
  ScratchArenaView target_scratch_, draft_scratch_;
  ScratchArena io_;
  PrefixCache cache_;
  std::unique_ptr<int32_t, FreePinned> host_ids_;
  std::unique_ptr<float, FreePinned> host_logits_;
  KvStateArena kv_;
  const uint32_t half_cap_;
  const KvStateArenaView full_;
  const std::array<KvStateArenaView, 2> windows_;
  int upper_owner_ = 0;
  std::array<std::optional<InklingRunner>, 2> runner_;
  std::array<std::optional<SpeculativeRunner>, 2> speculative_;
  std::optional<C2BatchRunner> c2_;
  std::atomic<uint64_t> c2_rounds_{}, spec_async_fallbacks_{};
  uint16_t* taps_{};
  Sampler sampler_;
  int32_t *ids_, *next_;
  uint16_t* hidden_;
  float* logits_;
  cudaEvent_t prefill_done_[2]{};
  mutable std::mutex graph_mutex_;
  ForwardGraphStats graphs_{};
};
}  // namespace flint
