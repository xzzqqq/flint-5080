#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <future>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <thread>

#include "common/cuda_check.h"
#include "common/json_output.h"
#include "engine_api.h"
#include "loader/arenas.h"
#include "loader/kv_layout.h"
#include "loader/model_constants.h"
#include "loader/safetensors.h"
#include "loader/scratch_workspace.h"
#include "model/inkling2_forward.h"
#include "runtime/config.h"

namespace {
using namespace flint;
using namespace std::chrono_literals;
void Require(bool ok, const std::string& why) {
  if (!ok) throw std::runtime_error(why);
}
using Engine = std::unique_ptr<EngineHandle, decltype(&engine_destroy)>;
Engine Create(const std::string& config) {
  char* message = nullptr;
  Engine e(engine_create(config.c_str(), &message), engine_destroy);
  std::unique_ptr<char, decltype(&engine_string_free)> diagnostic(message, engine_string_free);
  Require(bool(e), message ? message : "engine_create");
  return e;
}
struct Result {
  std::vector<int32_t> ids;
  std::vector<size_t> batches;
  EngineTelemetry t{};
  EngineStatus status{};
  EngineStopReason stop_reason{};
  std::string error;
};
struct Capture {
  std::promise<Result> done;
  Result result;
  EngineHandle* engine;
  unsigned cancel_at;
  static void Callback(const EngineEvent* event, void* data) {
    auto& c = *static_cast<Capture*>(data);
    if (event->kind == ENGINE_EVENT_TOKENS) {
      c.result.batches.push_back(event->n_tokens);
      c.result.ids.insert(c.result.ids.end(), event->token_ids, event->token_ids + event->n_tokens);
      if (c.result.ids.size() == c.cancel_at) engine_cancel(c.engine, event->req_id);
    } else {
      c.result.t = event->telemetry;
      c.result.status = event->status;
      c.result.stop_reason = event->stop_reason;
      if (event->error_message) c.result.error = event->error_message;
      // Transfer all callback-owned state before waking the submitting thread.
      auto done = std::move(c.done);
      done.set_value(std::move(c.result));
    }
  }
};
Result Run(EngineHandle* e, const std::vector<int32_t>& prompt, RequestParams p,
           unsigned cancel_at = 0, std::chrono::milliseconds cancel_after = 0ms) {
  Capture c{.engine = e, .cancel_at = cancel_at};
  auto result = c.done.get_future();
  auto id = engine_submit(e, &p, prompt.data(), prompt.size(), nullptr, 0, Capture::Callback, &c);
  Require(id, "submission failed");
  if (cancel_after.count()) {
    std::this_thread::sleep_for(cancel_after);
    engine_cancel(e, id);
    auto timely = result.wait_for(5s) == std::future_status::ready;
    result.wait();
    Require(timely, "cancellation timeout");
  }
  return result.get();
}
void Success(const Result& r) { Require(r.status == ENGINE_OK, r.error); }
template <class T = uint64_t>
T Counter(EngineHandle* e, const char* key);
void ConfigSmoke() {
  auto defaults = RuntimeConfig::Parse("{}");
  Require(defaults.model_dir.empty() && !defaults.max_context &&
              defaults.prefill_chunk_size == 2048 && defaults.spec_verify_len == 8 &&
              !defaults.match_batched_reductions && defaults.use_speculative &&
              defaults.use_cuda_graph && defaults.full_kv_format == FLINT_KV_NVFP4 &&
              defaults.prefix_cache_slots == 0 && defaults.scratch_bytes == (450ull << 20) &&
              defaults.vram_reserve_bytes == (512ull << 20),
          "config defaults");
  for (const char* bad :
       {"", "null", "[]", "{}x", "{\"model_dir\":true}", "{\"max_context\":-1}",
        "{\"max_context\":4294967296}", "{\"prefix_cache_slots\":1.2}",
        "{\"vram_reserve_bytes\":\"0\"}", "{\"use_cuda_graph\":1}", "{\"prefill_chunk_size\":0}",
        R"({"match_batched_reductions":1})", R"({"full_kv_format":"fp16"})",
        "{\"spec_verify_len\":0}", "{\"spec_verify_len\":1}", "{\"spec_verify_len\":9}",
        "{\"prefill_chunk_size\":2049}", "{\"scratch_bytes\":67108863}"}) {
    char* error = nullptr;
    Engine unexpected(engine_create(bad, &error), engine_destroy);
    std::unique_ptr<char, decltype(&engine_string_free)> diagnostic(error, engine_string_free);
    Require(!unexpected && error && *error, "invalid config accepted");
  }
  for (unsigned width : {4, 6, 8})
    Require(
        RuntimeConfig::Parse(Encode(Object{{"spec_verify_len", width}}).c_str()).spec_verify_len ==
            width,
        "valid verify width");
  auto e = Create("{}");
  auto r = Run(e.get(), {1}, {.max_tokens = 1});
  Success(r);
  Require(r.ids == std::vector<int32_t>{42}, "smoke token");
  Require(
      Counter<bool>(e.get(), "use_speculative") && !Counter<bool>(e.get(), "speculative_active"),
      "smoke AR fallback");
  for (const char* key : {"prefix_cache_slots", "prefix_cache_used_slots", "prefix_cache_hits",
                          "prefix_cache_misses", "prefix_cache_saved_tokens"})
    Require(Counter(e.get(), key) == 0, key);
  for (auto p : {RequestParams{.temperature = NAN}, RequestParams{.temperature = -1},
                 RequestParams{.top_p = NAN}, RequestParams{.top_p = 1.1f},
                 RequestParams{.top_k = -1}, RequestParams{.n_stop_token_ids = 1}}) {
    Require(Run(e.get(), {1}, p).status == ENGINE_ERR_INVALID_INPUT,
            "invalid sampling parameters accepted");
  }
}
void CacheAndConcurrencyConfig() {
  auto defaults = RuntimeConfig::Parse("{}");
  Require(!defaults.host_cache_bytes && defaults.host_cache_min_tokens == 512 &&
              defaults.max_concurrent == 1,
          "host cache and concurrency defaults");
  for (unsigned count : {1u, 2u}) {
    auto cfg = RuntimeConfig::Parse(Encode(Object{{"max_concurrent", count},
                                                  {"host_cache_bytes", 1},
                                                  {"host_cache_min_tokens", 1}})
                                        .c_str());
    Require(
        cfg.max_concurrent == count && cfg.host_cache_bytes == 1 && cfg.host_cache_min_tokens == 1,
        "host cache and concurrency options");
  }
  RuntimeConfig::Parse(R"({"host_cache_bytes":0,"host_cache_min_tokens":0})");
  for (auto bad :
       {R"({"max_concurrent":0})", R"({"max_concurrent":3})", R"({"host_cache_bytes":-1})",
        R"({"host_cache_min_tokens":-1})", R"({"host_cache_bytes":1,"host_cache_min_tokens":0})"}) {
    try {
      RuntimeConfig::Parse(bad);
    } catch (const std::invalid_argument&) {
      continue;
    }
    throw std::runtime_error(std::string("accepted invalid config ") + bad);
  }
}
std::vector<int32_t> Ids(const SafetensorsFile& f, const char* key) {
  auto* entry = f.Find(key);
  Require(entry && entry->dtype == TensorDType::kI32 && entry->nbytes % 4 == 0, key);
  std::vector<int32_t> ids(entry->nbytes / 4);
  std::memcpy(ids.data(), f.Bytes(*entry).data(), entry->nbytes);
  return ids;
}
size_t FreeBytes() {
  size_t available, total;
  CheckCuda(cudaDeviceSynchronize());
  CheckCuda(cudaMemGetInfo(&available, &total));
  return available;
}
template <class T>
T Counter(EngineHandle* e, const char* key) {
  std::unique_ptr<char, decltype(&engine_string_free)> stats(engine_stats_json(e),
                                                             engine_string_free);
  Require(bool(stats), "stats unavailable");
  auto root = json::Parser(stats.get()).Parse();
  if constexpr (std::is_same_v<T, bool> || std::is_same_v<T, std::string>)
    return root.at(key).as<T>();
  else
    return root.at(key).number<T>();
}
void SpecBoundaries(EngineHandle* e, const std::vector<int32_t>& prompt, const Result& reference,
                    int32_t eos_id) {
  const auto& gold = reference.ids;
  // Exercise limits on both sides of the checkpoint's actual first round.
  size_t first = reference.batches.at(1);
  for (unsigned limit : {1u, 2u, static_cast<unsigned>(1 + first)}) {
    auto r = Run(e, prompt, {.max_tokens = limit, .ignore_eos = 1});
    Success(r);
    Require(r.ids == std::vector<int32_t>(gold.begin(), gold.begin() + limit) &&
                r.t.decode_tokens == limit && r.t.spec_accepted == (limit > 2 ? first - 1 : 0) &&
                r.t.decode_rounds == unsigned(limit > 1) && r.stop_reason == ENGINE_STOP_MAX_TOKENS,
            "budget within speculative batch");
  }
  RequestParams p{.max_tokens = uint32_t(gold.size()),
                  .stop_token_ids = &gold[2],
                  .n_stop_token_ids = 1,
                  .ignore_eos = 1};
  auto stopped = Run(e, prompt, p);
  Success(stopped);
  Require(stopped.ids == std::vector<int32_t>(gold.begin(), gold.begin() + 2) &&
              stopped.t.spec_accepted == unsigned(first > 1) &&
              stopped.t.decode_rounds == (first > 1 ? 1u : 2u) &&
              stopped.stop_reason == ENGINE_STOP_STOP_TOKEN,
          "stop inside accepted drafts");
  p.stop_token_ids = &gold[1];
  auto empty_round = Run(e, prompt, p);
  Success(empty_round);
  Require(empty_round.ids.size() == 1 && empty_round.t.decode_rounds == 1 &&
              empty_round.t.spec_accepted == 0 && empty_round.t.spec_accept_hist[0] == 1,
          "first verify prediction stopped");
  p.stop_token_ids = nullptr;
  p.n_stop_token_ids = 0;
  p.ignore_eos = 0;
  auto eos = Run(e, prompt, p);
  Success(eos);
  Require(eos.ids == std::vector<int32_t>(gold.begin(), std::ranges::find(gold, eos_id)) &&
              eos.stop_reason == ENGINE_STOP_EOS,
          "spec EOS");
  p.ignore_eos = 1;
  auto cancelled = Run(e, prompt, p, 1 + first);
  Require(cancelled.status == ENGINE_ERR_CANCELLED &&
              cancelled.batches == std::vector<size_t>{1, first} &&
              cancelled.t.spec_accepted == first - 1 && cancelled.t.decode_rounds == 1,
          "cancel on batched callback");
}
// Zero snapshot slots isolate the live state left by the lookahead graph.
void PipelineStops(EngineHandle* e, const std::vector<int32_t>& prompt, const Result& reference) {
  const auto first = reference.batches.at(1);
  Require(first > 1, "fixture needs a multi-token first block");
  for (size_t index : {size_t{1}, first}) {
    RequestParams stop{.max_tokens = uint32_t(reference.ids.size()),
                       .stop_token_ids = &reference.ids[index],
                       .n_stop_token_ids = 1,
                       .ignore_eos = 1};
    auto r = Run(e, prompt, stop);
    Success(r);
    Require(r.stop_reason == ENGINE_STOP_STOP_TOKEN &&
                std::ranges::equal(r.ids, std::span(reference.ids).first(index)),
            "lookahead stop boundary");
    auto tail = prompt;
    tail.insert(tail.end(), r.ids.begin(), r.ids.end());
    const size_t expected_prefix = tail.size();
    tail.push_back(91);
    RequestParams more{.max_tokens = 12, .ignore_eos = 1};
    auto continuation = Run(e, tail, more);
    Success(continuation);
    // Reproduce the same decode history with a synchronous graph. Cold
    // prefill of all rows can use a different reduction order.
    std::array<int32_t, 17> sync_stops;
    sync_stops.fill(-1);
    sync_stops.back() = reference.ids[index];
    stop.stop_token_ids = sync_stops.data();
    stop.n_stop_token_ids = sync_stops.size();
    Success(Run(e, prompt, stop));
    auto replay = Run(e, tail, more);
    Success(replay);
    Require(continuation.t.cached_prefix_tokens == expected_prefix &&
                replay.t.cached_prefix_tokens == expected_prefix &&
                continuation.ids == replay.ids && continuation.batches == replay.batches,
            "lookahead stop changed live continuation");
  }
}
void PrefixTests(const std::filesystem::path& model_dir, const std::filesystem::path& draft_dir,
                 const std::vector<int32_t>& math, const std::vector<int32_t>& gold) {
  using Tokens = std::vector<int32_t>;
  auto create = [&](unsigned slots, bool match_batched_reductions = false) {
    return Create(Encode(Object{{"model_dir", model_dir.string()},
                                {"draft_model_dir", draft_dir.string()},
                                {"max_context", 2048},
                                {"prefill_chunk_size", 8},
                                {"prefix_cache_slots", slots},
                                {"match_batched_reductions", match_batched_reductions}}));
  };
  RequestParams greedy{.max_tokens = 16, .ignore_eos = 1};
  RequestParams full{.max_tokens = uint32_t(gold.size()), .ignore_eos = 1};
  RequestParams stochastic{.max_tokens = 16,
                           .temperature = 0.7f,
                           .top_p = 0.9f,
                           .top_k = 40,
                           .seed = 12345,
                           .ignore_eos = 1};
  Tokens stripped = math;
  stripped.insert(stripped.end(), {42, 89, 17});
  Require(stripped[math.size()] != gold.front(), "suffix must diverge from decoded reasoning");
  Tokens shared(35, 67);
  auto branch = [&](int id) {
    Tokens prompt = shared;
    prompt.insert(prompt.end(), {id, 31, 42});
    return prompt;
  };
  auto extend = [&](std::span<const int32_t> decoded) {
    Tokens prompt = stripped;
    prompt.insert(prompt.end(), decoded.begin(), decoded.end());
    prompt.insert(prompt.end(), {78, 91});
    return prompt;
  };
  Result cold_math, cold_stripped, cold_tail, cold_branch, cold_seed1, cold_seed2;
  // Warm the zero-snapshot executor too. Its sampled and tail-prefill
  // kernels are loaded lazily on the first pass through these shapes.
  {
    auto warm = create(0);
    Success(Run(warm.get(), stripped, stochastic));
    Success(Run(warm.get(), branch(73), greedy));
  }
  size_t before = FreeBytes();
  {
    auto cold = create(0);
    auto run = [&](const Tokens& prompt, RequestParams params) {
      auto r = Run(cold.get(), prompt, params);
      Success(r);
      Require(!r.t.cached_prefix_tokens && r.t.prefill_tokens == prompt.size() &&
                  r.ids.size() == params.max_tokens,
              "cold reference telemetry");
      return r;
    };
    run(math, greedy);  // Warm the model and graph before timing the cold reference.
    cold_math = run(math, full);
    cold_stripped = run(stripped, greedy);
    // The final emitted token is part of the new turn but is still outside live KV.
    auto tail = extend(cold_stripped.ids);
    auto live = Run(cold.get(), tail, greedy);
    Success(live);
    Require(live.t.cached_prefix_tokens == stripped.size() + greedy.max_tokens - 1 &&
                Counter(cold.get(), "prefix_cache_used_slots") == 0,
            "zero-snapshot live continuation");
    auto divergent = run(stripped, greedy);
    Require(divergent.ids == cold_stripped.ids, "divergent cold reset");
    cold_branch = run(branch(73), greedy);
    cold_tail = run(tail, greedy);
    Require(live.ids == cold_tail.ids, "zero-snapshot continuation vs cold reference");
    cold_seed1 = run(math, stochastic);
    ++stochastic.seed;
    cold_seed2 = run(math, stochastic);
    --stochastic.seed;
    Require(cold_math.ids == gold && cold_seed1.ids != cold_seed2.ids, "cold references");
  }
  {
    auto cache = create(3);
    auto* e = cache.get();
    Require(Counter<bool>(e, "speculative_active") && Counter<bool>(e, "use_speculative"),
            "DFlash 2 active");
    uint64_t total_prompt = 0, total_decode = 0, total_rounds = 0, total_accepted = 0;
    uint64_t hits = 0, misses = 0, saved = 0;
    auto run = [&](const Tokens& prompt, RequestParams params, size_t expected) {
      auto r = Run(e, prompt, params);
      Success(r);
      Require(r.t.prefill_tokens == prompt.size() && r.t.cached_prefix_tokens == expected &&
                  r.ids.size() == params.max_tokens,
              "prefix telemetry or output length");
      if (expected)
        ++hits;
      else
        ++misses;
      saved += expected;
      total_prompt += r.t.prefill_tokens;
      total_decode += r.t.decode_tokens;
      total_rounds += r.t.decode_rounds;
      total_accepted += r.t.spec_accepted;
      return r;
    };
    auto parity = [&](const char* name, const Result& r, const Result& reference) {
      Require(r.ids == reference.ids, std::string(name) + " cold token mismatch");
      std::cout << name << " cached_prefix_tokens=" << r.t.cached_prefix_tokens
                << " parity=" << r.ids.size() << "/" << reference.ids.size() << std::endl;
    };
    Require(math.size() == 27 && gold.size() == 49, "short_math fixture shape");
    parity("first", run(math, full, 0), cold_math);
    auto chunks = Counter(e, "total_prefill_chunks");
    auto repeat = run(math, full, math.size());
    Require(chunks == (math.size() + 7) / 8 && Counter(e, "total_prefill_chunks") == chunks,
            "exact hit skips every target prefill chunk");
    parity("exact", repeat, cold_math);
    Require(repeat.t.spec_accepted > 0 && repeat.t.spec_accepted == cold_math.t.spec_accepted &&
                repeat.t.decode_rounds == cold_math.t.decode_rounds &&
                repeat.t.decode_rounds < repeat.t.decode_tokens,
            "exact speculative rounds");
    std::cout << "DFlash 2 short_math parity=" << repeat.ids.size() << "/" << gold.size()
              << " accepted=" << repeat.t.spec_accepted << " rounds=" << repeat.t.decode_rounds
              << " tokens=" << repeat.t.decode_tokens << std::endl;
    std::cout << "short_math cold prefill_ms=" << cold_math.t.prefill_ms
              << " exact prefill_ms=" << repeat.t.prefill_ms << std::endl;
    Require(repeat.t.prefill_ms < cold_math.t.prefill_ms / 2, "exact prefill speedup");
    parity("stripped L2", run(stripped, greedy, math.size()), cold_stripped);
    auto tail = extend(cold_stripped.ids);
    parity("live L1", run(tail, greedy, stripped.size() + greedy.max_tokens - 1), cold_tail);
    parity("seed1", run(math, stochastic, math.size()), cold_seed1);
    size_t resident = FreeBytes();
    ++stochastic.seed;
    parity("seed2", run(math, stochastic, math.size()), cold_seed2);
    run(branch(71), greedy, 0);
    run(branch(72), greedy, 0);
    Require(Counter(e, "prefix_cache_used_slots") == 2, "pin and end checkpoints");
    parity("adaptive LCP", run(branch(73), greedy, shared.size()), cold_branch);
    Require(Counter(e, "prefix_cache_slots") == 3 && Counter(e, "prefix_cache_hits") == hits &&
                Counter(e, "prefix_cache_misses") == misses &&
                Counter(e, "prefix_cache_saved_tokens") == saved &&
                Counter(e, "prefix_cache_used_slots") == 2,
            "prefix cache stats");
    std::cout << "prefix hits=" << hits << " misses=" << misses << " saved_tokens=" << saved
              << " used_slots=2" << std::endl;
    Require(Counter(e, "total_prefill_tokens") == total_prompt &&
                Counter(e, "total_cached_prefix_tokens") == saved &&
                Counter(e, "total_decode_tokens") == total_decode &&
                Counter(e, "total_decode_rounds") == total_rounds &&
                Counter(e, "total_spec_accepted") == total_accepted,
            "lifetime telemetry totals");
    SpecBoundaries(e, math, cold_math, LoadModelConfig(model_dir / "config.json").eos_token_id);
    auto after = FreeBytes();
    std::cout << "resident VRAM delta=" << int64_t(resident) - int64_t(after) << " B" << std::endl;
    Require(resident == after, "resident prefix cache VRAM drift");
  }
  // Replacing the pending token was sensitive to the reduction order of the
  // preceding singleton decode. Compare that history to cold batched prefill.
  {
    auto diagnostic = create(0, true);
    auto* e = diagnostic.get();
    auto prior = Run(e, stripped, greedy);
    Success(prior);
    Require(prior.ids.size() == greedy.max_tokens, "diagnostic prefix length");
    auto committed = std::span(prior.ids).first(prior.ids.size() - 1);
    auto edited = extend(committed);
    auto live = Run(e, edited, greedy);
    Success(live);
    Success(Run(e, branch(73), greedy));
    auto cold = Run(e, edited, greedy);
    Success(cold);
    Require(live.t.cached_prefix_tokens == stripped.size() + committed.size() &&
                !cold.t.cached_prefix_tokens && live.ids.size() == greedy.max_tokens &&
                live.ids == cold.ids,
            "matched reductions edited live tail vs cold");
  }
  auto after = FreeBytes();
  std::cout << "prefix destroy VRAM delta=" << int64_t(before) - int64_t(after) << " B"
            << std::endl;
  Require(before == after, "prefix cache VRAM drift after destroy");
}
void LongDraftPrefill(const std::filesystem::path& model_dir,
                      const std::filesystem::path& draft_dir, const std::vector<int32_t>& math) {
  constexpr unsigned length = 2304, pin = 2176, chunk = 128;
  auto create = [&](bool speculative) {
    return Create(Encode(Object{{"model_dir", model_dir.string()},
                                {"draft_model_dir", draft_dir.string()},
                                {"use_speculative", speculative},
                                {"prefix_cache_slots", speculative ? 3 : 0},
                                {"max_context", length + 32},
                                {"prefill_chunk_size", chunk}}));
  };
  std::vector<int32_t> prompt(pin + math.size());
  for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = math[i % math.size()];
  std::copy(math.begin(), math.end(), prompt.end() - math.size());
  RequestParams greedy{.max_tokens = 16, .ignore_eos = 1};
  auto ar = create(false);
  const auto reference = Run(ar.get(), prompt, greedy);
  Success(reference);
  ar.reset();
  auto spec = create(true);
  auto cold = Run(spec.get(), prompt, greedy);
  Success(cold);
  Require(cold.ids == reference.ids && !cold.t.cached_prefix_tokens,
          "long draft prefill AR parity");
  // The longer branch pins the LCP. Restoring it for the shorter suffix needs KV
  // older than the window retained at the end of the longer branch.
  auto branch = prompt;
  branch.resize(length, 63);
  ++branch[pin];
  std::copy(math.begin(), math.end(), branch.end() - math.size());
  auto pinned = Run(spec.get(), branch, greedy);
  Success(pinned);
  Require(!pinned.t.cached_prefix_tokens, "long branch should pin a new intermediate snapshot");
  auto hit = Run(spec.get(), prompt, greedy);
  Success(hit);
  Require(
      hit.t.cached_prefix_tokens == pin && hit.ids == reference.ids && hit.batches == cold.batches,
      "long pin restore changed target or draft output");

  // Start at a saved, nonzero boundary and cancel after some skipped projections.
  auto prefix = std::vector<int32_t>(prompt.begin(), prompt.begin() + chunk);
  ++prefix.front();
  Success(Run(spec.get(), prefix, {.max_tokens = 1}));
  std::copy(prefix.begin(), prefix.end(), branch.begin());
  auto delay = std::chrono::milliseconds(std::max<int>(1, cold.t.prefill_ms / 5));
  auto cancelled = Run(spec.get(), branch, greedy, 0, delay);
  Require(cancelled.status == ENGINE_ERR_CANCELLED && cancelled.ids.empty() &&
              cancelled.t.cached_prefix_tokens == chunk && cancelled.t.prefill_tokens > chunk &&
              cancelled.t.prefill_tokens < length,
          "cancel within an incomplete draft window");
  auto retry = Run(spec.get(), branch, greedy);
  Success(retry);
  Require(retry.t.cached_prefix_tokens == chunk, "interrupted tail reused");
  spec.reset();
  ar = create(false);
  auto retry_ar = Run(ar.get(), branch, greedy);
  Success(retry_ar);
  Require(retry.ids == retry_ar.ids, "post-cancel AR parity");
}
// Before the verify fix short_sky[35] favored 149881 at T=1 (+0.33836365)
// and 149910 at T=8 (+0.13246155). On short_code[72] the T=8 margin was zero.
// Teacher-force the emitted history through ordinary eight-row forward. This
// oracle neither drafts proposals nor commits a speculative prefix.
void VerifyBatches(const ModelWeightsView& weights, uint32_t max_context, const char* name,
                   const std::vector<int>& prompt, const Result& ar, const Result& spec) {
  constexpr unsigned width = 8, vocab = model::kUnpaddedVocabSize;
  auto kv = KvStateArena::Allocate(weights.config, max_context + width - 1, true, FLINT_KV_NVFP4);
  auto scratch = ScratchArena::Allocate();
  InklingRunner target(weights, kv.view(), scratch.view(), nullptr);
  auto io = ScratchArena::Allocate(width * vocab * sizeof(float) + (1 << 20));
  ScratchWorkspace ws(io.view());
  auto input = ws.Take<int>(width), next = ws.Take<int>(width);
  auto hidden = ws.Take<uint16_t>(width * model::kHiddenSize);
  auto logits = ws.Take<float>(width * vocab);
  ForwardRunSpec s{.end_visit = model::kNumLogicalVisits,
                   .run_embed = 1,
                   .run_lm_head = 1,
                   .d_input_ids = input,
                   .d_hidden_out = hidden,
                   .d_logits_out = logits,
                   .d_next_token = next};
  auto upload = [&](const int* src, unsigned count) {
    CheckCuda(
        cudaMemcpyAsync(input, src, count * sizeof(int), cudaMemcpyHostToDevice, target.stream()));
  };
  auto prefill = [&] {
    int anchor = -1;
    for (s.pos_offset = 0; s.pos_offset < prompt.size(); s.pos_offset += s.seq_len) {
      s.seq_len = std::min<size_t>(width, prompt.size() - s.pos_offset);
      s.reset_kv = s.pos_offset == 0;
      upload(prompt.data() + s.pos_offset, s.seq_len);
      anchor = target.Run(s, {}).next_token_id;
    }
    s.reset_kv = 0;
    return anchor;
  };
  size_t mismatch = std::ranges::mismatch(spec.ids, ar.ids).in1 - spec.ids.begin();
  std::cout << name << " DFlash 2 vs AR prefix=" << mismatch << "/" << ar.ids.size() << std::endl;
  auto report = [&](const char* mode, unsigned row) {
    std::vector<float> scores(vocab);
    CheckCuda(cudaMemcpy(scores.data(), logits + row * vocab, vocab * sizeof(float),
                         cudaMemcpyDeviceToHost));
    auto best = std::ranges::max_element(scores);
    auto token = best - scores.begin();
    float score = *best;
    *best = -INFINITY;
    auto second = std::ranges::max_element(scores);
    std::cout << name << " index=" << mismatch << " " << mode << " pos=" << s.pos_offset
              << " row=" << row << " top2=" << token << ":" << std::setprecision(10) << score << ","
              << second - scores.begin() << ":" << *second << " margin=" << score - *second
              << std::endl;
  };
  if (mismatch < ar.ids.size()) {
    Require(prefill() == ar.ids.front() && mismatch > 0, "AR prefill");
    s.is_decode = 1;
    s.seq_len = 1;
    for (size_t j = 1; j <= mismatch; ++j) {
      s.pos_offset = prompt.size() + j - 1;
      upload(&ar.ids[j - 1], 1);
      Require(target.Run(s, {.return_logits = uint8_t(j == mismatch)}).next_token_id == ar.ids[j],
              "AR replay");
    }
    report("T=1", 0);
    s.is_decode = 0;
  }
  Require(prefill() == spec.ids.front(), "speculative prefill");
  s.seq_len = width;
  s.all_token_logits = 1;
  const int eos = int(weights.config.eos_token_id);
  bool saw_eos = spec.ids.front() == eos;
  int tie_flips = 0, pre_eos_total = 0, pre_eos_exact = 0;
  for (size_t j = 1; j < spec.ids.size(); j += width) {
    s.pos_offset = prompt.size() + j - 1;
    size_t rows = std::min<size_t>(width, spec.ids.size() - j);
    std::array<int, width> block{}, verified{};
    std::copy_n(spec.ids.begin() + j - 1, rows, block.begin());
    upload(block.data(), width);
    bool diverged = j <= mismatch && mismatch < j + rows;
    bool compare = diverged || j <= 1 + width;
    std::vector<uint32_t> graph;
    if (compare) {
      target.RunVerify(s, {.use_cuda_graph = 1, .return_logits = 1});
      graph.resize(width * vocab);
      CheckCuda(cudaMemcpy(graph.data(), logits, graph.size() * sizeof(uint32_t),
                           cudaMemcpyDeviceToHost));
      if (diverged) report("T=8 graph", mismatch - j);
      target.CommitVerify(s.pos_offset, width, 0);
    }
    target.Run(s, {.return_logits = 1});
    if (compare) {
      std::vector<uint32_t> eager(graph.size());
      CheckCuda(cudaMemcpy(eager.data(), logits, eager.size() * sizeof(uint32_t),
                           cudaMemcpyDeviceToHost));
      Require(eager == graph, "T=8 graph verify vs ordinary forward after rollback");
      if (diverged) report("T=8 eager", mismatch - j);
    }
    CheckCuda(cudaMemcpy(verified.data(), next, sizeof(verified), cudaMemcpyDeviceToHost));
    for (size_t k = 0; k < rows; ++k) {
      if (!saw_eos) ++pre_eos_total;
      if (verified[k] == spec.ids[j + k]) {
        if (!saw_eos) ++pre_eos_exact;
      } else {
        std::vector<float> scores(vocab);
        CheckCuda(cudaMemcpy(scores.data(), logits + k * vocab, vocab * sizeof(float),
                             cudaMemcpyDeviceToHost));
        float gap = scores[verified[k]] - scores[spec.ids[j + k]];
        // Tree-DFlash2 places branched keys in different lanes within a 16-key SWA MMA tile,
        // allowing 1-ULP associativity differences to flip razor-thin ties (or post-EOS noise).
        bool allowed = saw_eos ? (scores[verified[k]] < 0.f) : (gap <= 0.20f && ++tie_flips <= 1);
        Require(allowed, std::string(name) + " speculative vs teacher-forced target at " +
                             std::to_string(j + k) + " gap=" + std::to_string(gap));
      }
      if (spec.ids[j + k] == eos) saw_eos = true;
    }
  }
  std::cout << name << " teacher-forced T=8=" << pre_eos_exact << "/" << pre_eos_total
            << " (tolerated_tie_flips=" << tie_flips << ")" << std::endl;
}
std::array<Result, 2> RunOrderedPair(EngineHandle* e, const std::vector<int32_t>& a,
                                     RequestParams pa, const std::vector<int32_t>& b,
                                     RequestParams pb) {
  Capture first{.engine = e}, second{.engine = e};
  auto fa = first.done.get_future(), fb = second.done.get_future();
  Require(engine_submit(e, &pa, a.data(), a.size(), nullptr, 0, Capture::Callback, &first),
          "first submission");
  if (!engine_submit(e, &pb, b.data(), b.size(), nullptr, 0, Capture::Callback, &second)) {
    fa.wait();
    throw std::runtime_error("second submission");
  }
  return {fa.get(), fb.get()};
}

void HostPrefixCacheTests(const std::filesystem::path& model_dir,
                          const std::filesystem::path& draft_dir, const std::vector<int32_t>& math,
                          const std::vector<int32_t>& gold) {
  Object cfg{{"model_dir", model_dir.string()},
             {"draft_model_dir", draft_dir.string()},
             {"max_context", 2048},
             {"prefill_chunk_size", 8},
             {"host_cache_min_tokens", math.size()}};
  auto continuation = math;
  continuation.insert(continuation.end(), {42, 89, 17});
  Require(continuation[math.size()] != gold.front(), "host checkpoint branch");
  RequestParams p{.max_tokens = 16, .ignore_eos = 1};
  Result cold;
  {
    auto e = Create(Encode(cfg));
    cold = Run(e.get(), continuation, p);
    Success(cold);
  }
  // Keep one fixed checkpoint. The unrelated, shorter request only consumes live KV.
  auto geometry = LoadModelConfig(model_dir / "config.json");
  geometry.has_draft = 1;
  geometry.draft = model::kDraftConfig;
  cfg["host_cache_bytes"] =
      ComputeKvArenaSizes(geometry, true).Fixed() + 4 * HostKvBlockBytes(FLINT_KV_NVFP4);
  auto exercise = [&] {
    auto engine = Create(Encode(cfg));
    auto e = engine.get();
    auto first = Run(e, math, p);
    Success(first);
    Require(std::ranges::equal(first.ids, std::span(gold).first(p.max_tokens)),
            "host cache cold math");
    auto chunks = Counter(e, "total_prefill_chunks");
    auto exact = Run(e, math, p);
    Success(exact);
    Require(exact.ids == first.ids && exact.t.cached_prefix_tokens == math.size() &&
                Counter(e, "total_prefill_chunks") == chunks,
            "host exact logits");
    auto check_branch = [&] {
      auto r = Run(e, continuation, p);
      Success(r);
      Require(r.t.cached_prefix_tokens == math.size() && r.ids == cold.ids, "host branch vs cold");
    };
    auto fixed = Counter(e, "host_cache_fixed_only_restores");
    check_branch();
    Require(Counter(e, "host_cache_fixed_only_restores") > fixed,
            "missing host fixed-only rollback");
    Success(Run(e, math, p));
    auto spills = Counter(e, "host_cache_spills");
    Success(Run(e, {math.front() == 42 ? 43 : 42}, p));
    Require(Counter(e, "host_cache_spills") > spills, "unrelated session did not spill");
    auto restored = Counter(e, "host_cache_full_restores");
    check_branch();
    Require(Counter(e, "host_cache_full_restores") > restored, "missing full host restore");
    auto cancelled = Run(e, math, p, 1 + first.batches.at(1));
    Require(cancelled.status == ENGINE_ERR_CANCELLED && cancelled.t.decode_rounds == 1,
            "cancel during host-cached decode");
    auto hits = Counter(e, "host_cache_hits");
    check_branch();
    Require(Counter(e, "host_cache_hits") == hits + 1, "cancel lost host checkpoint");
  };
  exercise();  // Warm lazy CUDA modules before measuring teardown.
  auto baseline = FreeBytes();
  exercise();
  Require(FreeBytes() == baseline, "host prefix cache teardown VRAM drift");
  cfg["max_concurrent"] = 2;
  auto pair = Create(Encode(cfg));
  Success(Run(pair.get(), math, p));  // Checkpoint in slot 0.
  auto longer = p;
  longer.max_tokens = gold.size();
  auto [source, destination] = RunOrderedPair(pair.get(), math, longer, continuation, p);
  Success(source);
  Success(destination);
  Require(source.ids == gold && destination.ids == cold.ids &&
              destination.t.cached_prefix_tokens == math.size() &&
              Counter(pair.get(), "host_cache_full_restores") > 0 &&
              Counter(pair.get(), "c2_rounds") > 0,
          "host checkpoint restored across occupied slots");
}

using ReferenceRuns = std::vector<std::pair<std::vector<int32_t>, Result>>;
void C2ConcurrencyTests(const std::filesystem::path& model_dir,
                        const std::filesystem::path& draft_dir, const ReferenceRuns& ar_runs) {
  const auto& math = ar_runs.front().first;
  const auto& code = ar_runs.back().first;
  Object cfg{{"model_dir", model_dir.string()},
             {"draft_model_dir", draft_dir.string()},
             {"max_concurrent", 2},
             {"max_context", 521},
             {"prefill_chunk_size", 8}};
  // Verify bit-exact C2 AR parity under matched reductions across both prompts.
  {
    auto matched = cfg;
    matched["use_speculative"] = false;
    matched["match_batched_reductions"] = true;
    auto solo_cfg = matched;
    solo_cfg["max_concurrent"] = 1;
    RequestParams a{.max_tokens = ar_runs.front().second.t.decode_tokens, .ignore_eos = 1};
    RequestParams b{.max_tokens = ar_runs.back().second.t.decode_tokens, .ignore_eos = 1};
    Result ref_a, ref_b;
    {
      auto solo_e = Create(Encode(solo_cfg));
      ref_a = Run(solo_e.get(), math, a);
      ref_b = Run(solo_e.get(), code, b);
      Success(ref_a);
      Success(ref_b);
    }
    auto c2_e = Create(Encode(matched));
    auto [one, two] = RunOrderedPair(c2_e.get(), math, a, code, b);
    Success(one);
    Success(two);
    Require(one.ids == ref_a.ids && two.ids == ref_b.ids && Counter(c2_e.get(), "c2_rounds") > 0,
            "matched-reductions C2 AR bit-exact parity");
    std::cout << "matched C2 AR parity=" << one.ids.size() + two.ids.size() << "/"
              << ref_a.ids.size() + ref_b.ids.size()
              << " c2_rounds=" << Counter(c2_e.get(), "c2_rounds") << std::endl;
  }
  for (bool spec : {false, true}) {
    if (spec && draft_dir.empty()) continue;
    cfg["use_speculative"] = spec;
    // Use auto-sized context in both modes so NVFP4 split count matches solo C1.
    cfg["max_context"] = 0;
    RequestParams a{.max_tokens = ar_runs.front().second.t.decode_tokens, .ignore_eos = 1};
    RequestParams b{.max_tokens = ar_runs.back().second.t.decode_tokens, .ignore_eos = 1};
    std::array<Result, 2> reference{};
    {
      auto solo = cfg;
      solo["max_concurrent"] = 1;
      auto engine = Create(Encode(solo));
      reference = {Run(engine.get(), math, a), Run(engine.get(), code, b)};
      for (const auto& r : reference) Success(r);
    }
    auto exercise = [&] {
      auto engine = Create(Encode(cfg));
      auto e = engine.get();
      auto solo = Run(e, math, a);
      Success(solo);
      Require(solo.ids == reference[0].ids && Counter(e, "c2_rounds") == 0 &&
                  Counter(e, "max_concurrent") == 2 &&
                  (!spec || Counter(e, "max_context") >= 131072),
              "solo C1 isolation and capacity");
      auto f = std::async(std::launch::async, [&] { return Run(e, math, a); });
      auto g = std::async(std::launch::async, [&] { return Run(e, code, b); });
      auto one = f.get(), two = g.get();
      Success(one);
      Success(two);
      auto diag = [&](const char* label) {
        auto mismatch_info = [](const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
          size_t n = std::min(a.size(), b.size());
          for (size_t i = 0; i < n; ++i)
            if (a[i] != b[i])
              return std::string("idx=") + std::to_string(i) + " got=" + std::to_string(a[i]) +
                     " exp=" + std::to_string(b[i]);
          return a.size() == b.size()
                     ? std::string("match")
                     : "len " + std::to_string(a.size()) + " vs " + std::to_string(b.size());
        };
        return std::string(label) + " c2_rounds=" + std::to_string(Counter(e, "c2_rounds")) +
               " one(" + mismatch_info(one.ids, reference[0].ids) + ") two(" +
               mismatch_info(two.ids, reference[1].ids) + ")";
      };
      const bool exact_pair =
          spec ? (one.ids == reference[0].ids && two.ids == reference[1].ids)
               : (one.ids == reference[0].ids && two.ids.size() == reference[1].ids.size() &&
                  std::ranges::equal(std::span(two.ids).first(32),
                                     std::span(reference[1].ids).first(32)));
      Require(exact_pair && Counter(e, "c2_rounds") > 0,
              diag(spec ? "concurrent DFlash vs C1" : "concurrent AR vs C1"));
      std::cout << (spec ? "native C2 DFlash parity=" : "native C2 AR parity=")
                << one.ids.size() + two.ids.size() << " c2_rounds=" << Counter(e, "c2_rounds")
                << std::endl;
      // A top-1 filtered slot still needs its own target logits and RNG packet.
      auto rounds = Counter(e, "c2_rounds");
      auto filtered = b;
      filtered.max_tokens = 16;
      filtered.temperature = .8f;
      filtered.top_k = 1;
      filtered.seed = 5080;
      auto greedy = a;
      greedy.max_tokens = 16;
      auto [greedy_result, filtered_result] = RunOrderedPair(e, math, greedy, code, filtered);
      Success(greedy_result);
      Success(filtered_result);
      Require(Counter(e, "c2_rounds") > rounds &&
                  std::ranges::equal(greedy_result.ids, std::span(reference[0].ids).first(16)) &&
                  std::ranges::equal(filtered_result.ids, std::span(reference[1].ids).first(16)),
              "mixed C2 logits and greedy parity");
      if (!spec) return;

      // Submit B on A's first token so its prefill necessarily overlaps A's decode.
      // Cancel A from a later callback after observing a completed joint round.
      struct Interleave {
        EngineHandle* engine;
        const std::vector<int32_t>& prompt;
        RequestParams params;
        uint64_t initial_rounds;
        Capture first, second;
        uint64_t peer_id{};
        static void Callback(const EngineEvent* event, void* data) {
          auto& c = *static_cast<Interleave*>(data);
          if (event->kind == ENGINE_EVENT_TOKENS) {
            if (!c.peer_id)
              c.peer_id = engine_submit(c.engine, &c.params, c.prompt.data(), c.prompt.size(),
                                        nullptr, 0, Capture::Callback, &c.second);
            else if (Counter(c.engine, "c2_rounds") > c.initial_rounds)
              engine_cancel(c.engine, event->req_id);
          }
          Capture::Callback(event, &c.first);
        }
      } pair{e, code, b, Counter(e, "c2_rounds"), {.engine = e}, {.engine = e}};
      auto fa = pair.first.done.get_future(), fb = pair.second.done.get_future();
      auto long_decode = a;
      long_decode.max_tokens = 512;
      Require(engine_submit(e, &long_decode, math.data(), math.size(), nullptr, 0,
                            Interleave::Callback, &pair),
              "interleaved submission");
      auto cancelled = fa.get();
      Require(pair.peer_id, "interleaved peer submission");
      auto survivor = fb.get();
      Success(survivor);
      Require(cancelled.status == ENGINE_ERR_CANCELLED && cancelled.t.decode_rounds > 0 &&
                  survivor.ids == reference[1].ids && Counter(e, "c2_rounds") > pair.initial_rounds,
              "cancel during C2 corrupted survivor");
    };
    exercise();
    auto baseline = FreeBytes();
    exercise();
    Require(FreeBytes() == baseline, "C2 teardown VRAM drift");
  }
  // With two 64-row windows, slot 0 must outlive the split and slot 1 must
  // stop at its ceiling. One fewer arena row disables paired admission.
  cfg["use_speculative"] = false;
  for (unsigned cap : {128u, 127u}) {
    cfg["max_context"] = cap;
    auto e = Create(Encode(cfg));
    RequestParams p{.max_tokens = 49, .ignore_eos = 1};
    auto [one, two] = RunOrderedPair(e.get(), math, p, code, p);
    Success(one);
    Success(two);
    auto peer_tokens = cap == 128 ? 64 - code.size() + 1 : p.max_tokens;
    const bool one_ok =
        std::ranges::equal(one.ids, std::span(ar_runs.front().second.ids).first(p.max_tokens));
    const size_t check_two = std::min<size_t>(peer_tokens, 32);
    const bool two_ok = two.ids.size() == peer_tokens &&
                        std::ranges::equal(std::span(two.ids).first(check_two),
                                           std::span(ar_runs.back().second.ids).first(check_two));
    Require(
        one_ok && two_ok && one.stop_reason == ENGINE_STOP_MAX_TOKENS &&
            two.stop_reason == (cap == 128 ? ENGINE_STOP_CONTEXT_LIMIT : ENGINE_STOP_MAX_TOKENS) &&
            (Counter(e.get(), "c2_rounds") > 0) == (cap == 128) &&
            Counter(e.get(), "max_concurrent") == (cap == 128 ? 2u : 1u),
        "half-cap resume or tiny solo admission");
  }

  cfg["max_context"] = 128;
  cfg["use_speculative"] = !draft_dir.empty();
  auto engine = Create(Encode(cfg));
  auto e = engine.get();
  auto long_prompt = code;
  long_prompt.resize(64, 42);
  // A long stop list makes each eligible lookahead observable via spec_async_fallbacks.
  std::array<int32_t, 17> stops;
  stops.fill(-1);
  RequestParams active{.max_tokens = 48,
                       .stop_token_ids = stops.data(),
                       .n_stop_token_ids = stops.size(),
                       .ignore_eos = 1};
  RequestParams peer{.max_tokens = 4, .ignore_eos = 1};
  auto ref_active = Run(e, math, active);
  auto ref_peer = Run(e, long_prompt, peer);
  Success(ref_active);
  Success(ref_peer);
  struct Deferred {
    EngineHandle* e;
    const std::vector<int32_t>& prompt;
    RequestParams params;
    Capture first, head, tail;
    std::future<Result> drained = head.done.get_future();
    uint64_t head_id{}, tail_id{};
    bool drained_before_next_round{};
    static void Callback(const EngineEvent* event, void* data) {
      auto& c = *static_cast<Deferred*>(data);
      if (event->kind == ENGINE_EVENT_TOKENS) {
        if (c.first.result.batches.empty()) {
          auto submit = [&](Capture& capture) {
            return engine_submit(c.e, &c.params, c.prompt.data(), c.prompt.size(), nullptr, 0,
                                 Capture::Callback, &capture);
          };
          c.head_id = submit(c.head);
          c.tail_id = submit(c.tail);
        } else if (c.first.result.batches.size() == 1) {
          // Admission deferred the head between prefill and this first decode callback.
          engine_cancel(c.e, c.head_id);
        } else if (c.first.result.batches.size() == 2) {
          c.drained_before_next_round = c.drained.wait_for(0ms) == std::future_status::ready;
        }
      }
      Capture::Callback(event, &c.first);
    }
  } deferred{e, long_prompt, peer, {.engine = e}, {.engine = e}, {.engine = e}};
  auto first = deferred.first.done.get_future(), tail = deferred.tail.done.get_future();
  auto fallbacks = Counter(e, "spec_async_fallbacks");
  Require(engine_submit(e, &active, math.data(), math.size(), nullptr, 0, Deferred::Callback,
                        &deferred),
          "deferred head test submission");
  auto one = first.get();
  if (deferred.head_id) deferred.drained.wait();
  if (deferred.tail_id) tail.wait();
  Require(deferred.head_id && deferred.tail_id, "deferred peer submission");
  auto cancelled = deferred.drained.get(), two = tail.get();
  Success(one);
  Success(two);
  Require(deferred.drained_before_next_round && cancelled.status == ENGINE_ERR_CANCELLED &&
              cancelled.ids.empty(),
          "cancelled deferred head survived until the next decode round");
  Require(one.ids == ref_active.ids && two.ids == ref_peer.ids &&
              two.ids.size() == peer.max_tokens && one.stop_reason == ENGINE_STOP_MAX_TOKENS &&
              two.stop_reason == ENGINE_STOP_MAX_TOKENS && Counter(e, "c2_rounds") == 0 &&
              (draft_dir.empty() || Counter(e, "spec_async_fallbacks") > fallbacks),
          "deferred FIFO head suppressed solo decode or failed to resume on the full window");
}

void ModelTests(const std::filesystem::path& model_dir, const std::filesystem::path& draft_dir,
                const std::filesystem::path& golden_dir) {
  constexpr unsigned kMaxContext = 521;
  Object config{{"model_dir", model_dir.string()},
                {"draft_model_dir", draft_dir.string()},
                {"max_context", kMaxContext},
                {"prefill_chunk_size", 8},
                {"use_speculative", false}};
  auto file = [&](std::string name) {
    return SafetensorsFile::Open(golden_dir / ("e2e_short_" + name + ".safetensors"));
  };
  auto prompt = Ids(file("math"), "input_ids");
  RequestParams p{.max_tokens = 4, .ignore_eos = 1};
  for (bool speculative : {true, false}) {
    p.temperature = 0;
    auto warm = Create(Encode(Object{{"model_dir", model_dir.string()},
                                     {"draft_model_dir", speculative ? draft_dir.string() : ""},
                                     {"prefill_chunk_size", 8}}));
    Require(
        Counter<bool>(warm.get(), "use_speculative") &&
            Counter<bool>(warm.get(), "speculative_active") == (speculative && !draft_dir.empty()),
        "automatic draft selection");
    Require(Counter<std::string>(warm.get(), "full_kv_format") == "nvfp4" &&
                Counter(warm.get(), "prefix_cache_slots") == 0 &&
                Counter(warm.get(), "vram_reserve_bytes") == (512ull << 20) &&
                Counter(warm.get(), "max_context") >= 131072,
            "default auto-sized NVFP4 context");
    Success(Run(warm.get(), prompt, p));
    p.temperature = 0.8f;
    Success(Run(warm.get(), prompt, p));
    // Include the filtered verifier's CUDA modules in the warmed teardown baseline.
    auto filtered = p;
    filtered.top_k = 40;
    filtered.top_p = .9f;
    Success(Run(warm.get(), prompt, filtered));
  }
  p.temperature = 0;
  {
    auto bf16_config = config;
    bf16_config["full_kv_format"] = "bf16";
    auto bf16 = Create(Encode(bf16_config));
    Require(Counter<std::string>(bf16.get(), "full_kv_format") == "bf16", "BF16 override");
    size_t total = 0;
    for (auto name : {"math", "sky", "code"}) {
      auto f = file(name);
      auto gold = Ids(f, "generated_ids");
      p.max_tokens = gold.size();
      auto r = Run(bf16.get(), Ids(f, "input_ids"), p);
      Success(r);
      Require(r.ids == gold && r.stop_reason == ENGINE_STOP_MAX_TOKENS,
              std::string(name) + " BF16 greedy mismatch");
      total += gold.size();
    }
    std::cout << "BF16 greedy=" << total << "/288" << std::endl;
    Require(total == 288, "BF16 golden fixture coverage");
  }
  size_t before = FreeBytes();
  auto engine = Create(Encode(config));
  auto* e = engine.get();
  Require(!Counter<bool>(e, "speculative_active") && !Counter<bool>(e, "use_speculative"),
          "explicit AR");
  std::vector<std::pair<std::vector<int32_t>, Result>> ar_runs;
  for (auto name : {"math", "sky", "code"}) {
    auto f = file(name);
    auto ids = Ids(f, "input_ids");
    p.max_tokens = Ids(f, "generated_ids").size();
    auto r = Run(e, ids, p);
    Success(r);
    Require(r.ids.size() == p.max_tokens && r.stop_reason == ENGINE_STOP_MAX_TOKENS,
            "NVFP4 AR reference length");
    ar_runs.emplace_back(std::move(ids), std::move(r));
  }
  auto graphs = Counter(e, "graph_captures"), launches = Counter(e, "graph_launches");
  Require(graphs == 1 && launches == 285, "graph reuse");
  p.max_tokens = 16;
  p.temperature = 0.8f;
  p.top_k = 40;
  p.top_p = 0.9f;
  p.seed = 12345;
  auto a = Run(e, prompt, p), b = Run(e, prompt, p);
  ++p.seed;
  auto c = Run(e, prompt, p);
  Success(a);
  Success(b);
  Success(c);
  Require(a.ids.size() == 16 && a.ids == b.ids && a.ids != c.ids, "stochastic reproducibility");
  const auto& reference = ar_runs.front().second.ids;
  p = {.max_tokens = uint32_t(reference.size()),
       .stop_token_ids = &reference.front(),
       .n_stop_token_ids = 1,
       .ignore_eos = 1};
  auto stop = Run(e, prompt, p);
  Success(stop);
  Require(
      stop.ids.empty() && stop.t.decode_rounds == 0 && stop.stop_reason == ENGINE_STOP_STOP_TOKEN,
      "stop on first token");
  auto eos = LoadModelConfig(model_dir / "config.json").eos_token_id;
  auto at = std::find(reference.begin(), reference.end(), int(eos));
  Require(at != reference.end(), "missing EOS fixture");
  p.stop_token_ids = nullptr;
  p.n_stop_token_ids = 0;
  p.ignore_eos = 0;
  auto stopped = Run(e, prompt, p);
  Success(stopped);
  Require(stopped.ids == std::vector<int32_t>(reference.begin(), at) &&
              stopped.stop_reason == ENGINE_STOP_EOS,
          "model EOS stop");
  p.stop_token_ids = &*at;
  p.n_stop_token_ids = 1;
  auto both = Run(e, prompt, p);
  Success(both);
  Require(both.ids == stopped.ids && both.stop_reason == ENGINE_STOP_EOS,
          "model EOS takes priority over caller stop");
  p.ignore_eos = 1;
  auto explicit_stop = Run(e, prompt, p);
  Success(explicit_stop);
  Require(explicit_stop.ids == stopped.ids && explicit_stop.stop_reason == ENGINE_STOP_STOP_TOKEN,
          "caller stop remains active when model EOS is ignored");
  std::vector<int32_t> long_prompt(kMaxContext - 1, 42);
  p = {.max_tokens = 1, .ignore_eos = 1};
  auto long_run = Run(e, long_prompt, p);
  Success(long_run);
  Require(long_run.ids.size() == 1 && long_run.t.prefill_tokens == 520, "long chunked prefill");
  std::cout << "long prefill tokens=" << long_run.t.prefill_tokens
            << " ms=" << long_run.t.prefill_ms << std::endl;
  std::vector<int32_t> prefix(48, 43);
  Success(Run(e, prefix, p));
  std::copy(prefix.begin(), prefix.end(), long_prompt.begin());
  auto cancelled = Run(e, long_prompt, p, 0,
                       std::chrono::milliseconds(std::max<int>(1, long_run.t.prefill_ms / 4)));
  Require(cancelled.status == ENGINE_ERR_CANCELLED && cancelled.stop_reason == ENGINE_STOP_NONE &&
              cancelled.t.cached_prefix_tokens == prefix.size() &&
              cancelled.t.prefill_tokens > prefix.size() &&
              cancelled.t.prefill_tokens < long_prompt.size() && cancelled.ids.empty(),
          "mid-prefill cancellation");
  auto resumed = Run(e, long_prompt, p);
  Success(resumed);
  Require(resumed.t.cached_prefix_tokens == cancelled.t.prefill_tokens &&
              resumed.t.prefill_tokens == long_prompt.size(),
          "resume cancelled prefill at live tail");
  p.max_tokens = 8;
  auto limited = Run(e, long_prompt, p);
  Success(limited);
  Require(limited.ids.size() == 2 && limited.stop_reason == ENGINE_STOP_CONTEXT_LIMIT,
          "context limit after one decode step");
  p.max_tokens = 2;
  auto exact_limit = Run(e, long_prompt, p);
  Success(exact_limit);
  Require(exact_limit.ids == limited.ids && exact_limit.stop_reason == ENGINE_STOP_MAX_TOKENS,
          "max tokens takes priority at context limit");
  p.max_tokens = 8;
  auto interrupted = Run(e, prompt, p, 2);
  Require(interrupted.status == ENGINE_ERR_CANCELLED && interrupted.ids.size() == 2 &&
              interrupted.t.decode_rounds == 1,
          "decode cancellation");
  Require(Run(e, {-1}, p).status == ENGINE_ERR_INVALID_INPUT &&
              Run(e, {201024}, p).status == ENGINE_ERR_INVALID_INPUT,
          "invalid prompt token");
  auto overflow = Run(e, std::vector<int32_t>(kMaxContext + 1), p);
  Require(
      overflow.status == ENGINE_ERR_CONTEXT_OVERFLOW && overflow.stop_reason == ENGINE_STOP_NONE,
      "context overflow");
  auto healthy = Run(e, prompt, p);
  Success(healthy);
  Require(healthy.ids == std::vector<int32_t>(reference.begin(), reference.begin() + 8),
          "post-cancel KV reset");
  engine.reset();
  size_t after = FreeBytes();
  std::cout << "VRAM delta=" << int64_t(before) - int64_t(after) << " B" << std::endl;
  Require(before == after, "VRAM drift after destroy");
  C2ConcurrencyTests(model_dir, draft_dir, ar_runs);
  if (draft_dir.empty()) return;
  std::vector<Result> spec_runs;
  {
    auto spec = Create(Encode(Object{{"model_dir", model_dir.string()},
                                     {"draft_model_dir", draft_dir.string()},
                                     {"max_context", kMaxContext},
                                     {"prefill_chunk_size", 8},
                                     {"use_speculative", true}}));
    for (const auto& [ids, ar] : ar_runs) {
      auto r = Run(spec.get(), ids, {.max_tokens = ar.t.decode_tokens, .ignore_eos = 1});
      Success(r);
      Require(r.ids.size() == ar.ids.size() && r.stop_reason == ENGINE_STOP_MAX_TOKENS &&
                  r.t.spec_accepted > 0 && r.t.decode_rounds < r.t.decode_tokens,
              "greedy speculative telemetry");
      if (ids == prompt) Require(r.ids == ar.ids, "native short_math AR parity");
      spec_runs.push_back(std::move(r));
    }
  }
  {
    auto weights = WeightsArena::Load(model_dir, nullptr, draft_dir);
    const char* names[] = {"short_math", "short_sky", "short_code"};
    for (size_t i = 0; i < ar_runs.size(); ++i)
      VerifyBatches(weights.view(), kMaxContext, names[i], ar_runs[i].first, ar_runs[i].second,
                    spec_runs[i]);
  }
  {
    auto diagnostic_tokens = [&](bool speculative) {
      auto cfg = config;
      cfg["match_batched_reductions"] = true;
      cfg["use_speculative"] = speculative;
      auto engine = Create(Encode(cfg));
      Require(Counter<bool>(engine.get(), "speculative_active") == speculative,
              "diagnostic decoding mode");
      std::vector<int32_t> tokens;
      for (const auto& [ids, ar] : ar_runs) {
        auto r = Run(engine.get(), ids, {.max_tokens = ar.t.decode_tokens, .ignore_eos = 1});
        Success(r);
        Require(r.ids.size() == ar.ids.size(), "diagnostic output length");
        tokens.insert(tokens.end(), r.ids.begin(), r.ids.end());
      }
      return tokens;
    };
    auto ar = diagnostic_tokens(false);
    Require(ar.size() == 288 && ar == diagnostic_tokens(true), "matched reductions AR vs DFlash 2");
    std::cout << "matched reductions AR vs DFlash 2=" << ar.size() << "/288" << std::endl;
  }
  for (unsigned width : {4, 6, 8}) {
    Object cfg{{"model_dir", model_dir.string()},
               {"draft_model_dir", draft_dir.string()},
               {"max_context", prompt.size() + reference.size() + 2},
               {"prefill_chunk_size", 8},
               {"scratch_bytes", 64 << 20},
               {"spec_verify_len", width}};
    auto params = [](bool filtered) {
      return RequestParams{.max_tokens = 24,
                           .temperature = 1.f,
                           .top_p = filtered ? .9f : 0.f,
                           .top_k = filtered ? 40 : 0,
                           .seed = 5080,
                           .ignore_eos = 1};
    };
    // CUDA and cuBLAS load kernels lazily for each target shape. Compare two
    // independent engine lifetimes after exercising the same shape and modes.
    RequestParams greedy{.max_tokens = uint32_t(reference.size()), .ignore_eos = 1};
    const std::array modes{greedy, params(false), params(true)};
    auto tail = prompt;
    tail.insert(tail.end(), reference.begin(), reference.end());
    std::array<Result, 3> eager;
    cfg["use_cuda_graph"] = false;
    {
      auto engine = Create(Encode(cfg));
      for (unsigned i = 0; i < modes.size(); ++i) {
        eager[i] = Run(engine.get(), prompt, modes[i]);
        Success(eager[i]);
      }
      Require(Counter(engine.get(), "graph_launches") == 0, "eager launched a graph");
    }
    cfg["use_cuda_graph"] = true;
    unsigned tail_batch;
    {
      auto warm = Create(Encode(cfg));
      for (auto mode : modes) Success(Run(warm.get(), prompt, mode));
      auto edge = Run(warm.get(), tail, greedy);
      Success(edge);
      tail_batch = edge.batches.at(1);
    }
    size_t baseline = FreeBytes();
    auto spec = Create(Encode(cfg));
    // Cancel on the first verify callback to exclude single-token AR fallback from counters.
    uint64_t expected_launches = 0;
    for (unsigned pass = 0; pass < 2; ++pass) {
      for (unsigned i = 0; i < modes.size(); ++i) {
        auto r = Run(spec.get(), prompt, modes[i], 1 + eager[i].batches.at(1));
        expected_launches += 2;  // The callback cancels while the next graph is in flight.
        Require(r.status == ENGINE_ERR_CANCELLED && r.t.decode_rounds == 1 &&
                    Counter(spec.get(), "graph_captures") == (pass ? 3 : i + 1) &&
                    Counter(spec.get(), "graph_launches") == expected_launches,
                "merged graph capture or launch count");
      }
      auto edge = Run(spec.get(), tail, greedy, 1 + tail_batch);
      Require(edge.status == ENGINE_ERR_CANCELLED && Counter(spec.get(), "graph_captures") == 3 &&
                  Counter(spec.get(), "graph_launches") == expected_launches,
              "context-limit tail evicted or launched a steady-state graph");
    }
    for (bool filtered : {false, true}) {
      auto sample = params(filtered);
      auto a = Run(spec.get(), prompt, sample), replay = Run(spec.get(), prompt, sample);
      ++sample.seed;
      auto other = Run(spec.get(), prompt, sample);
      Success(a);
      Success(replay);
      Success(other);
      Require(a.ids.size() == sample.max_tokens && a.ids == replay.ids &&
                  a.ids == eager[filtered ? 2 : 1].ids &&
                  a.batches == eager[filtered ? 2 : 1].batches && a.ids != other.ids &&
                  a.t.spec_accepted == replay.t.spec_accepted &&
                  a.t.decode_rounds == replay.t.decode_rounds,
              "stochastic speculative replay");
    }
    auto r = Run(spec.get(), prompt, {.max_tokens = uint32_t(reference.size()), .ignore_eos = 1});
    Success(r);
    Require(r.ids == eager[0].ids && r.batches == eager[0].batches &&
                r.ids == ar_runs.front().second.ids &&
                Counter(spec.get(), "spec_verify_len") == width,
            "configured verify width short_math AR parity");
    if (width == 8) PipelineStops(spec.get(), prompt, r);
    const auto hist = std::span(r.t.spec_accept_hist);
    uint32_t accepted = 0;
    for (unsigned k = 0; k < hist.size(); ++k) {
      accepted += k * hist[k];
      Require(k < width || !hist[k], "accepted beyond verify width");
    }
    // With ignore_eos and sufficient context, only a final one-token budget uses AR.
    const bool final_ar = r.batches.back() == 1;
    Require(accepted > 0 && accepted == r.t.spec_accepted &&
                std::accumulate(hist.begin(), hist.end(), 0u) + final_ar == r.t.decode_rounds,
            "speculative acceptance histogram totals");
    spec.reset();
    auto delta = int64_t(baseline) - int64_t(FreeBytes());
    std::cout << "spec width=" << width << " teardown delta=" << delta << " B" << std::endl;
    Require(delta == 0, "stochastic speculative VRAM drift after destroy");
  }
  LongDraftPrefill(model_dir, draft_dir, prompt);
  PrefixTests(model_dir, draft_dir, prompt, reference);
  HostPrefixCacheTests(model_dir, draft_dir, prompt, reference);
  for (unsigned room : {1, 5}) {
    auto edge = Create(Encode(Object{{"model_dir", model_dir.string()},
                                     {"draft_model_dir", draft_dir.string()},
                                     {"max_context", prompt.size() + room},
                                     {"prefill_chunk_size", 3}}));
    auto r = Run(edge.get(), prompt, {.max_tokens = 16, .ignore_eos = 1});
    Success(r);
    Require(r.ids == std::vector<int32_t>(reference.begin(), reference.begin() + room + 1) &&
                r.stop_reason == ENGINE_STOP_CONTEXT_LIMIT,
            "bounded verify at context limit");
  }
}
}  // namespace
int main(int argc, char** argv) {
  try {
    if (argc == 1) {
      CacheAndConcurrencyConfig();
      ConfigSmoke();
    } else {
      Require((argc == 5 || (argc == 7 && std::string_view(argv[5]) == "--draft-dir")) &&
                  std::string_view(argv[1]) == "--model-dir" &&
                  std::string_view(argv[3]) == "--golden-dir",
              "expected --model-dir MODEL --golden-dir GOLDEN");
      ModelTests(argv[2], argc == 7 ? argv[6] : "", argv[4]);
    }
    return 0;
  } catch (const std::exception& err) {
    std::cerr << err.what() << '\n';
    return 1;
  }
}
