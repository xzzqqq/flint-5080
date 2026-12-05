#include "runtime/engine_runtime.h"

#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <optional>
#include <thread>
#include <unordered_map>

#include "common/cuda_check.h"
#include "common/json_output.h"
#include "runtime/model_executor.h"

namespace flint {
namespace {
struct Stream {
  cudaStream_t handle{};
  ~Stream() {
    if (handle) cudaStreamDestroy(handle);
  }
};
}  // namespace

struct EngineRuntime::Impl {
  RuntimeConfig config;
  cudaDeviceProp gpu{};
  Stream stream;
  // Admission hint for the worker. Queue transitions and deferrals are serialized by mutex.
  std::atomic<bool> has_waiting_request_{false};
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
  using Slots = std::array<ActiveSlot, 2>;
  bool Admit(Slots&);
  void Finish(Request&, int slot, const ActiveSlot&);
  void Work();
};
void EngineRuntime::Impl::Finish(Request& r, int s, const ActiveSlot& slot) {
  {
    std::lock_guard lock(mutex);
    pending.erase(r.id);
    has_waiting_request_.store(!queue.empty(), std::memory_order_relaxed);
    ++completed;
    total_prefill_chunks += r.prefill_chunks;
    total_prefill_tokens += r.telemetry.prefill_tokens;
    total_cached_prefix_tokens += r.telemetry.cached_prefix_tokens;
    total_decode_tokens += r.telemetry.decode_tokens;
    total_decode_rounds += r.telemetry.decode_rounds;
    total_spec_accepted += r.telemetry.spec_accepted;
    if (model) cache_stats = model->cache_stats();
    if (r.cancelled) {
      if (model && slot.phase != Phase::kEmpty) model->CancelSlot(s, slot);
      r.Fail(ENGINE_ERR_CANCELLED, "request cancelled");
    }
  }
  EngineEvent terminal{.req_id = r.id,
                       .kind = r.status == ENGINE_OK ? ENGINE_EVENT_DONE : ENGINE_EVENT_ERROR,
                       .status = r.status,
                       .stop_reason = r.status == ENGINE_OK ? r.stop_reason : ENGINE_STOP_NONE,
                       .telemetry = r.telemetry,
                       .error_message = r.error.empty() ? nullptr : r.error.c_str()};
  r.callback(&terminal, r.data);
}
bool EngineRuntime::Impl::Admit(Slots& slots) {
  bool idle = !slots[0].req && !slots[1].req;
  if (!idle && (!model || !model->half_cap() || (slots[0].req && slots[1].req) ||
                !has_waiting_request_.load(std::memory_order_relaxed)))
    return true;
  int s = slots[0].req ? 1 : 0;
  std::unique_lock lock(mutex);
  if (idle) ready.wait(lock, [&] { return stopping || !queue.empty(); });
  if (queue.empty()) return !idle;
  auto& front = *queue.front();
  if (!idle && !front.cancelled && front.status == ENGINE_OK && front.params.max_tokens) {
    const auto& peer = slots[1 - s];
    if (peer.phase == Phase::kEmpty) return true;
    if (peer.paused_for_half_cap ||
        uint64_t(peer.pos) + model::kDraftConfig.block_size + 1 > model->half_cap() ||
        front.prompt.size() >= model->half_cap()) {
      has_waiting_request_.store(false, std::memory_order_relaxed);
      return true;
    }
  }
  slots[s].req = std::move(queue.front());
  queue.pop_front();
  has_waiting_request_.store(!queue.empty(), std::memory_order_relaxed);
  return true;
}

void EngineRuntime::Impl::Work() {
  auto device_status = cudaSetDevice(0);
  Slots slots;
  // Each operation owns one slot, except for the batched forward which owns both.
  auto run = [&](int s, auto operation) {
    try {
      CheckCuda(device_status);
      operation();
    } catch (const std::exception& e) {
      for (int b = 0; b < 2; ++b)
        if (s == b || s < 0) {
          if (model) model->FailSlot(b);
          slots[b].req->Fail(ENGINE_ERR_INTERNAL, e.what());
        }
    }
  };
  for (;;) {
    for (int s = 0; s < 2; ++s) {
      auto& slot = slots[s];
      if (slot.req && slot.done()) {
        Finish(*slot.req, s, slot);
        slot = {};
        slots[1 - s].paused_for_half_cap = false;
      }
    }
    if (!Admit(slots)) return;
    bool began = false;
    for (int s = 0; s < 2; ++s) {
      auto& slot = slots[s];
      if (!slot.req || slot.phase != Phase::kEmpty || slot.done()) continue;
      auto& r = *slot.req;
      run(s, [&] {
        if (!r.params.max_tokens) {
          r.telemetry.prefill_tokens = r.prompt.size();
          r.stop_reason = ENGINE_STOP_MAX_TOKENS;
        } else if (model) {
          model->Begin(s, slot);
          began = true;
        } else
          RunSmoke(smoke->view(), stream.handle, r);
      });
    }
    if (!model || (slots[0].req && slots[0].done()) || (slots[1].req && slots[1].done())) continue;
    const bool paired = slots[0].req && slots[1].req;
    auto advance = [&](int s, bool ar_only = false) {
      auto& slot = slots[s];
      uint32_t ceiling = paired || s ? model->half_cap() : config.max_context;
      run(s, [&] {
        if (slot.phase == Phase::kPrefill)
          model->Prefill(s, slot, ceiling, paired);
        else
          model->Decode(s, slot, ceiling, paired, ar_only);
      });
    };
    if (!paired) {
      if (began && model->half_cap() && has_waiting_request_.load(std::memory_order_relaxed))
        continue;
      advance(slots[0].req ? 0 : 1);
      continue;
    }
    const uint32_t cap = model->half_cap();
    const uint32_t width = model->speculative_active() ? config.spec_verify_len : 1;
    auto pause_zero = [&] {
      return slots[0].phase == Phase::kDecode ? cap - slots[0].pos <= width : slots[0].pos == cap;
    };
    slots[0].paused_for_half_cap = pause_zero();
    if (slots[0].paused_for_half_cap) {
      advance(1);
    } else if (slots[0].phase == Phase::kPrefill && slots[1].phase == Phase::kPrefill) {
      advance(0);
      advance(1);
    } else if (slots[0].phase == Phase::kPrefill || slots[1].phase == Phase::kPrefill) {
      int p = slots[0].phase == Phase::kPrefill ? 0 : 1, d = 1 - p;
      advance(p);
      for (int i = 0; i < 4 && !slots[d].done() && !slots[p].done() &&
                      slots[p].phase == Phase::kPrefill && (d || !pause_zero());
           ++i)
        advance(d);
    } else if (slots[1].pos == cap) {
      slots[1].req->stop_reason = ENGINE_STOP_CONTEXT_LIMIT;
    } else if (model->speculative_active() &&
               (slots[0].remaining() == 1 || slots[1].remaining() == 1 ||
                cap - slots[1].pos < width)) {
      advance(slots[0].remaining() == 1 ? 0 : 1, true);
    } else
      run(-1, [&] { model->Batch(slots); });
  }
}
EngineRuntime::Impl::Impl(const char* json) : config(RuntimeConfig::Parse(json)) {
  CheckCuda(cudaSetDevice(0));
  CheckCuda(cudaGetDeviceProperties(&gpu, 0));
  CheckCuda(cudaStreamCreateWithFlags(&stream.handle, cudaStreamNonBlocking));
  if (config.model_dir.empty())
    smoke.emplace(ScratchArena::Allocate(2 * sizeof(float)));
  else
    model.emplace(config, stream.handle, has_waiting_request_);
  if (model) cache_stats = model->cache_stats();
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
  r->CopyInputs(params, ids, n, media, impl_->model ? &impl_->model->model_config() : nullptr,
                impl_->config.max_context);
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
  if (impl_->queue.size() == 1) impl_->has_waiting_request_.store(true, std::memory_order_relaxed);
  impl_->submitted = id;
  impl_->ready.notify_one();
  return id;
}
void EngineRuntime::Cancel(uint64_t id) {
  std::lock_guard lock(impl_->mutex);
  if (!id || id > impl_->submitted) return;
  ++impl_->cancellations;
  if (auto it = impl_->pending.find(id); it != impl_->pending.end()) it->second->cancelled = true;
  if (!impl_->queue.empty() && impl_->queue.front()->id == id)
    impl_->has_waiting_request_.store(true, std::memory_order_relaxed);
}
std::string EngineRuntime::StatsJson() const {
  size_t free, total;
  CheckCuda(cudaSetDevice(0));
  CheckCuda(cudaMemGetInfo(&free, &total));
  auto& e = *impl_;
  std::lock_guard lock(e.mutex);
  const auto graphs = e.model ? e.model->graph_stats() : ForwardGraphStats{};
  const auto max_concurrent =
      e.model ? e.model->effective_max_concurrent() : e.config.max_concurrent;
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
                       {"max_concurrent", max_concurrent},
                       {"c2_rounds", e.model ? e.model->c2_rounds() : 0},
                       {"host_cache_bytes", e.cache_stats.host_cache_bytes},
                       {"host_cache_used_bytes", e.cache_stats.host_cache_used_bytes},
                       {"host_cache_fixed_slots", e.cache_stats.host_fixed_slots},
                       {"host_cache_used_fixed_slots", e.cache_stats.host_used_fixed_slots},
                       {"host_cache_blocks_total", e.cache_stats.host_blocks_total},
                       {"host_cache_blocks_used", e.cache_stats.host_blocks_used},
                       {"host_cache_hits", e.cache_stats.host_hits},
                       {"host_cache_fixed_only_restores", e.cache_stats.host_fixed_only_restores},
                       {"host_cache_full_restores", e.cache_stats.host_full_restores},
                       {"host_cache_spills", e.cache_stats.host_spills},
                       {"host_cache_saved_tokens", e.cache_stats.host_saved_tokens},
                       {"full_kv_format", full_kv_format},
                       {"prefill_chunk_size", e.config.prefill_chunk_size},
                       {"use_cuda_graph", e.config.use_cuda_graph},
                       {"use_speculative", e.config.use_speculative},
                       {"spec_async_fallbacks", e.model ? e.model->spec_async_fallbacks() : 0},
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
