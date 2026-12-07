#include <dlfcn.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string_view>

#include "common/cuda_check.h"
#include "forge/forward_abi.h"
#include "loader/arenas.h"
#include "loader/safetensors.h"
#include "loader/scratch_workspace.h"
#include "model/inkling2_forward.h"
#include "model/visit_plan.h"

namespace {
using namespace flint;

void Require(bool ok, const std::string& reason) {
  if (!ok) throw std::runtime_error(reason);
}
struct Module {
  void* handle;
  explicit Module(const std::string& path) : handle(dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL)) {
    if (!handle) throw std::runtime_error(dlerror());
  }
  ~Module() { dlclose(handle); }
  template <class F>
  F symbol(const char* name) {
    auto p = dlsym(handle, name);
    if (!p) throw std::runtime_error(dlerror());
    return reinterpret_cast<F>(p);
  }
};
struct Runner {
  Module module;
  decltype(&flint_forward_run_layers) run;
  decltype(&flint_forward_run_layers_capture) inspect;
  std::unique_ptr<ForwardContext, decltype(&flint_forward_destroy)> ctx;
  Runner(const std::string& path, const ModelWeightsView* w, const KvStateArenaView* kv,
         const ScratchArenaView& scratch)
      : module(path),
        run(module.symbol<decltype(run)>("flint_forward_run_layers")),
        inspect(module.symbol<decltype(inspect)>("flint_forward_run_layers_capture")),
        ctx(nullptr, module.symbol<decltype(&flint_forward_destroy)>("flint_forward_destroy")) {
    Require(module.symbol<decltype(&flint_forward_abi_version)>("flint_forward_abi_version")() ==
                FLINT_FORWARD_ABI_VERSION,
            "current ABI required");
    ctx.reset(module.symbol<decltype(&flint_forward_create)>("flint_forward_create")(
        w, kv, &scratch, nullptr));
    Require(bool(ctx), "create context");
  }
  ForwardGraphStats graph_stats() {
    return module.symbol<decltype(&flint_forward_graph_stats)>("flint_forward_graph_stats")(
        ctx.get());
  }
  ForwardRunResult operator()(const ForwardRunSpec& s, const ForwardCapture* cap = nullptr,
                              bool graph = true) {
    ForwardOptions opts{.use_cuda_graph = graph, .return_logits = s.run_lm_head};
    ForwardRunResult r{};
    CheckCuda(cap ? inspect(ctx.get(), &s, &opts, &r, cap) : run(ctx.get(), &s, &opts, &r));
    CheckCuda(r.status);
    return r;
  }
};
// Matched reductions are a property of the runner and its captured graphs.
struct MatchedRunner {
  InklingRunner runner;
  MatchedRunner(const ModelWeightsView& weights, const KvStateArenaView& kv, ScratchArenaView ws)
      : runner(weights, kv, ws, nullptr, true) {}
  ForwardGraphStats graph_stats() const { return runner.graph_stats(); }
  ForwardRunResult operator()(const ForwardRunSpec& spec, const ForwardCapture* cap = nullptr,
                              bool graph = true) {
    return runner.Run(spec, {.use_cuda_graph = graph, .return_logits = spec.run_lm_head}, cap);
  }
};
enum class Track { Raw, Matched, Packed, Dense };
struct HiddenBounds {
  double min_cosine, max_relative_l2;
};
struct Bounds {
  HiddenBounds prefill, decode;
  double top64_rmse, top64_max_abs;
  size_t allowed_misses;
};
constexpr Bounds kStrict{{0.997, 0.08}, {0.979, 0.21}, 0.4, 5.5, 0};
struct GoldenCase {
  std::string_view name;
  Bounds packed, dense;
};
// RTX 5080, packed MMA: worst (cosine, relative L2) for prefill / decode,
// followed by teacher-forced top-64 RMSE / max error and top-1 misses.
constexpr GoldenCase kCases[] = {
    // (.98449, .17768) / (.99732, .07343), .18289 / .97980, 0 of 49.
    // Dense WHT/MMA + T=1 SWA MMA: decode (.98425, .17683), top-64 .26193 / 1.49416, 49/49 greedy.
    {"short_math",
     {{0.984, 0.18}, {0.997, 0.075}, 0.19, 1.05, 0},
     {{0.984, 0.18}, {0.984, 0.18}, 0.27, 2.1, 0}},
    // (.99764, .06865) / (.99556, .09413), .27093 / 2.50610, 1 of 102.
    // Dense prefill (.99695, .07849), decode (.99355, .11530), top-64 .28303 / 2.25888, 102/102
    // greedy.
    {"short_sky",
     {{0.997, 0.073}, {0.995, 0.10}, 0.28, 2.6, 1},
     {{0.9965, 0.08}, {0.993, 0.117}, 0.29, 2.85, 1}},
    // (.99721, .07463) / (.98286, .18670), .30710 / 4.47223, 0 of 137.
    // Dense prefill (.99653, .08349), decode (.97397, .23470).
    {"short_code",
     {{0.997, 0.078}, {0.982, 0.19}, 0.32, 4.6, 0},
     {{0.996, 0.086}, {0.973, 0.24}, 0.32, 4.6, 0}},
};

template <class T>
std::vector<T> Read(const void* p, size_t count) {
  std::vector<T> v(count);
  CheckCuda(cudaMemcpy(v.data(), p, count * sizeof(T), cudaMemcpyDeviceToHost));
  return v;
}
template <class T>
std::vector<T> Tensor(const SafetensorsFile& f, const std::string& name, TensorDType dtype) {
  auto e = f.Find(name);
  Require(e && e->dtype == dtype, "invalid golden " + name);
  std::vector<T> v(e->nbytes / sizeof(T));
  std::memcpy(v.data(), f.Bytes(*e).data(), e->nbytes);
  return v;
}
std::vector<int> Top5(const std::vector<float>& x) {
  std::vector<int> ids(x.size());
  std::iota(ids.begin(), ids.end(), 0);
  std::partial_sort(ids.begin(), ids.begin() + 5, ids.end(),
                    [&](int a, int b) { return x[a] != x[b] ? x[a] > x[b] : a < b; });
  ids.resize(5);
  return ids;
}
enum class CaptureKind { Embed, PrefillHidden, DecodeHidden, Logits };
bool Compare(const SafetensorsFile& f, const std::string& key, const void* ptr, size_t count,
             CaptureKind kind, const Bounds& bounds) {
  bool logits = kind == CaptureKind::Logits;
  std::vector<float> x, y;
  if (logits) {
    x = Read<float>(ptr, count);
    y = Tensor<float>(f, key, TensorDType::kF32);
  } else {
    auto to_float = [](const std::vector<uint16_t>& v) {
      std::vector<float> a(v.size());
      std::transform(v.begin(), v.end(), a.begin(),
                     [](uint16_t h) { return std::bit_cast<float>(uint32_t(h) << 16); });
      return a;
    };
    x = to_float(Read<uint16_t>(ptr, count));
    y = to_float(Tensor<uint16_t>(f, key, TensorDType::kBF16));
  }
  Require(x.size() == y.size(), "shape " + key);
  double mx = 0, ss = 0, xx = 0, yy = 0, xy = 0;
  for (size_t i = 0; i < count; ++i) {
    double a = x[i], b = y[i], d = a - b;
    Require(std::isfinite(d), "nonfinite " + key);
    mx = std::max(mx, std::abs(d));
    ss += d * d;
    xx += a * a;
    yy += b * b;
    xy += a * b;
  }
  double cos = xy / std::sqrt(xx * yy);
  std::cout << key << " max=" << mx << " rmse=" << std::sqrt(ss / count) << " cosine=" << cos;
  // Allow normal BF16 rounding while catching both direction and scale errors.
  double relative_l2 = std::sqrt(ss / yy);
  std::cout << " relative_l2=" << relative_l2;
  bool ok = cos >= 0.9999 && relative_l2 <= 0.025;
  if (kind == CaptureKind::Embed) ok = !std::memcmp(x.data(), y.data(), count * sizeof(float));
  if (kind == CaptureKind::PrefillHidden)
    ok = cos >= bounds.prefill.min_cosine && relative_l2 <= bounds.prefill.max_relative_l2;
  if (kind == CaptureKind::DecodeHidden)
    ok = cos >= bounds.decode.min_cosine && relative_l2 <= bounds.decode.max_relative_l2;
  if (logits) {
    auto a = Top5(x), b = Top5(y);
    int common = 0;
    for (int id : a) common += std::count(b.begin(), b.end(), id);
    std::cout << " top1=" << (a.front() == b.front()) << " top5=" << common << "/5";
    ok &= a.front() == b.front() && common >= 4;
  }
  std::cout << std::endl;
  return ok;
}
bool Case(auto& run, const ModelConfig& c, const KvStateArenaView& kv, const SafetensorsFile& file,
          const GoldenCase& test, Track track) {
  const auto name = test.name;
  const bool production = track == Track::Packed || track == Track::Dense;
  const auto& bounds = track == Track::Dense ? test.dense : production ? test.packed : kStrict;
  auto ids = Tensor<int>(file, "input_ids", TensorDType::kI32);
  auto gold = Tensor<int>(file, "generated_ids", TensorDType::kI32);
  auto t = unsigned(ids.size()), vocab = c.unpadded_vocab_size;
  size_t n = size_t(t) * c.hidden_size;
  auto io = ScratchArena::Allocate(2 * n * (1 + 8 + 53) + vocab * 4 + t * 4 + 32768);
  ScratchWorkspace ws(io.view());
  auto hidden = ws.Take<uint16_t>(n), carry = ws.Take<uint16_t>(8 * n);
  ForwardCapture cap{};
  cap.embed = ws.Take<uint16_t>(n);
  for (auto& step : cap.steps) step = ws.Take<uint16_t>(n);
  for (auto& tap : cap.taps) tap = ws.Take<uint16_t>(n);
  auto logits = ws.Take<float>(vocab);
  auto input = ws.Take<int>(t), next = ws.Take<int>(1);
  auto upload = [&](const int* p, size_t len) {
    CheckCuda(cudaMemcpy(input, p, len * sizeof(int), cudaMemcpyHostToDevice));
  };
  upload(ids.data(), t);
  ForwardRunSpec pre{.end_visit = 48,
                     .run_embed = 1,
                     .run_lm_head = 1,
                     .reset_kv = 1,
                     .seq_len = t,
                     .d_input_ids = input,
                     .d_hidden_in = hidden,
                     .d_block_in = carry,
                     .d_hidden_out = hidden,
                     .d_block_out = carry,
                     .d_logits_out = logits,
                     .d_next_token = next};
  std::cout << "case " << name << std::endl;
  auto first = run(pre, &cap);
  bool ok = Compare(file, "prefill.embed", cap.embed, n, CaptureKind::Embed, bounds);
  for (int v = 0; v < 48; ++v)
    ok &= Compare(file, "prefill.step_" + std::to_string(v), cap.steps[v], n,
                  CaptureKind::PrefillHidden, bounds);
  int i = 0;
  for (int v : {5, 23, 41, 48})
    ok &= Compare(file, "prefill.draft_tap_" + std::to_string(v), cap.taps[i++], n,
                  CaptureKind::PrefillHidden, bounds);
  ok &= Compare(file, "prefill.last_logits", logits, vocab, CaptureKind::Logits, bounds);
  // The capture checks every prefill logit for finiteness. Compare each production
  // replay with that same vector, including its bonus token.
  const auto prefill_logits = production ? Read<float>(logits, vocab) : std::vector<float>{};
  if (name == "short_math") {
    const auto full_logits = Read<uint32_t>(logits, vocab);
    const auto full_state = Read<std::byte>(kv.arena_base, kv.arena_bytes);
    const auto full_carry = Read<uint16_t>(carry, FLINT_CARRY_PLANES * n);
    auto replay = [&](std::span<const unsigned> ends) {
      auto staged = pre;
      staged.run_lm_head = 0;
      for (unsigned end : ends) {
        staged.end_visit = end;
        auto result = run(staged);
        Require(Read<uint16_t>(hidden, n) == Read<uint16_t>(cap.steps[end - 1], n),
                "staged hidden mismatch at " + std::to_string(end));
        if (ends.size() == 5)
          std::cout << "staged " << staged.begin_visit << ".." << end << " exact" << std::endl;
        staged.run_embed = staged.reset_kv = 0;
        staged.begin_visit = end;
        staged.num_block_in = result.num_block_out;
      }
      staged.run_lm_head = 1;
      run(staged);
      Require(Read<uint32_t>(logits, vocab) == full_logits &&
                  Read<uint16_t>(carry, FLINT_CARRY_PLANES * n) == full_carry &&
                  Read<std::byte>(kv.arena_base, kv.arena_bytes) == full_state,
              "staged final logits/carry/KV mismatch");
    };
    replay(std::array<unsigned, 5>{6, 18, 30, 42, 48});
    std::array<unsigned, 48> singles;
    std::iota(singles.begin(), singles.end(), 1);
    replay(singles);
    std::cout << "48 single-visit ranges exact; staged carry and KV exact" << std::endl;
  }
  auto decode = pre;
  decode.run_embed = 1;
  decode.reset_kv = 0;
  decode.seq_len = 1;
  decode.is_decode = 1;
  // Inspect intermediate tensors separately from the timed decode runs.
  upload(&first.next_token_id, 1);
  decode.pos_offset = t;
  run(decode, &cap, false);
  for (int v = 0; v < 48; ++v)
    ok &= Compare(file, "decode_0.step_" + std::to_string(v), cap.steps[v], c.hidden_size,
                  CaptureKind::DecodeHidden, bounds);
  ok &= Compare(file, "decode_0.logits", logits, vocab, CaptureKind::Logits, bounds);

  // Free-running replay exercises the deployed token feedback path. Teacher forcing
  // compares logits at identical prefixes even after a greedy token diverges.
  auto replay_decode = [&](bool teacher_forced) {
    const bool score_logits = !production || teacher_forced;
    std::vector<std::vector<float>> eager;
    double eager_ms = 0;
    for (bool graph : {false, true}) {
      upload(ids.data(), t);
      int token = run(pre, nullptr, production ? graph : true).next_token_id;
      if (production) {
        auto current = Read<float>(logits, vocab);
        Require(token == first.next_token_id &&
                    !std::memcmp(current.data(), prefill_logits.data(), vocab * sizeof(float)),
                "prefill replay mismatch");
      }
      size_t hits = token == gold.front();
      auto before = run.graph_stats();
      double elapsed = 0, max_abs = 0, top64_max_abs = 0, top64_ss = 0;
      size_t top64_count = 0;
      uint64_t traffic = 0;
      for (size_t j = 1; j < gold.size(); ++j) {
        decode.pos_offset = t + j - 1;
        upload(teacher_forced ? &gold[j - 1] : &token, 1);
        auto r = run(decode, nullptr, graph);
        token = r.next_token_id;
        hits += token == gold[j];
        elapsed += r.elapsed_ms;
        traffic = r.logical_bytes;
        auto values = Read<float>(logits, vocab);
        if (production)
          Require(std::ranges::all_of(values, [](float x) { return std::isfinite(x); }),
                  "nonfinite production logits");
        auto key = "decode_" + std::to_string(j - 1);
        if (score_logits) {
          auto top = Tensor<int>(file, key + ".top64_ids", TensorDType::kI32);
          auto ref = Tensor<float>(file, key + ".top64_logits", TensorDType::kF32);
          Require(top.size() == 64 && ref.size() == 64, "top64 fixture shape");
          top64_count += top.size();
          for (size_t k = 0; k < top.size(); ++k) {
            double diff = double(values.at(top[k])) - ref.at(k);
            Require(std::isfinite(diff), "nonfinite golden top64 logit");
            top64_max_abs = std::max(top64_max_abs, std::abs(diff));
            top64_ss += diff * diff;
          }
        }
        if (graph) {
          const auto& expected = eager[j - 1];
          for (size_t k = 0; k < values.size(); ++k)
            max_abs = std::max(max_abs, std::abs(double(values[k]) - expected[k]));
          Require(!std::memcmp(values.data(), expected.data(), vocab * sizeof(float)),
                  "graph/eager logits mismatch at " + key);
        } else {
          eager.push_back(std::move(values));
        }
      }
      auto after = run.graph_stats();
      auto count = after.captures - before.captures;
      auto launches = after.launches - before.launches;
      double ms = elapsed / (gold.size() - 1);
      double top64_rmse = score_logits ? std::sqrt(top64_ss / top64_count) : 0;
      if (!graph) eager_ms = ms;
      std::cout << name << (graph ? " graph" : " eager")
                << (teacher_forced ? " teacher_forced=" : " greedy=") << hits << "/" << gold.size()
                << " captures=" << count << " launches=" << launches << " decode_ms=" << ms
                << " tok_s=" << 1000 / ms << " logical_bytes=" << traffic
                << " sol_pct=" << traffic / (9.6e6 * ms) << " speedup=" << eager_ms / ms;
      if (score_logits)
        std::cout << " top64_rmse=" << top64_rmse << " top64_max_abs=" << top64_max_abs;
      std::cout << " graph_eager_max_abs=" << max_abs << std::endl;
      if (!production && hits != gold.size()) {
        upload(ids.data(), t);
        size_t forced = run(pre).next_token_id == gold[0];
        for (size_t j = 1; j < gold.size(); ++j) {
          decode.pos_offset = t + j - 1;
          upload(&gold[j - 1], 1);
          auto id = run(decode, nullptr, graph).next_token_id;
          if (id == gold[j])
            ++forced;
          else
            std::cout << "forced mismatch position=" << j << " expected=" << gold[j]
                      << " actual=" << id << std::endl;
        }
        std::cout << "teacher_forced " << forced << "/" << gold.size() << std::endl;
      }
      if (score_logits)
        ok &= gold.size() - hits <= bounds.allowed_misses && top64_rmse <= bounds.top64_rmse &&
              top64_max_abs <= bounds.top64_max_abs;
      ok &=
          count == unsigned(graph && !teacher_forced) && launches == (graph ? gold.size() - 1 : 0);
    }
  };
  replay_decode(false);
  if (production) replay_decode(true);
  return ok;
}
size_t Free() {
  size_t avail, total;
  CheckCuda(cudaMemGetInfo(&avail, &total));
  return avail;
}
void Smoke(const std::string& path) {
  auto c = model::MakeDefaultInklingConfig();
  auto plan = BuildVisitPlan(c);
  int full = 0, swa = 0;
  for (unsigned v = 0; v < 48; ++v) {
    auto p = plan[v];
    int layer = v < 18 ? v : v < 42 ? 6 + (v - 18) % 12 : v - 24;
    Require(p.visit_idx == v && p.physical_layer == layer &&
                p.pass_idx == (v < 6 || v >= 42 ? 0 : (v - 6) / 12) &&
                p.has_messages == (v >= 18 && v < 42) && p.is_block_boundary == (layer % 6 == 0) &&
                p.is_full_attention == (layer % 6 == 5) &&
                p.is_loop_pass_start == (v == 18 || v == 30) && p.is_prologue_end == (v == 5) &&
                p.draft_tap_idx == (v == 5    ? 0
                                    : v == 23 ? 1
                                    : v == 41 ? 2
                                              : -1) &&
                p.kv_slot_idx == (p.is_full_attention ? full++ : swa++),
            "visit plan");
  }

  // Fast ABI probe, including the result contract for an uninitialized host.
  // forge_tests exercises the full --no-model graph and eager execution in CTest.
  Module module(path);
  Require(module.symbol<decltype(&flint_forward_abi_version)>("flint_forward_abi_version")() ==
              FLINT_FORWARD_ABI_VERSION,
          "forward ABI");
  ForwardRunSpec spec{.end_visit = 48, .run_embed = 1, .seq_len = 1};
  ForwardOptions opts{};
  ForwardRunResult result{};
  auto run = module.symbol<decltype(&flint_forward_run_layers)>("flint_forward_run_layers");
  Require(run(nullptr, &spec, &opts, &result) == cudaErrorInvalidValue &&
              result.status == cudaErrorInvalidValue && result.next_token_id == -1 &&
              result.num_stages == 0,
          "uninitialized forward context");
  module.symbol<decltype(&flint_forward_destroy)>("flint_forward_destroy")(nullptr);
}
}  // namespace
int main(int argc, char** argv) {
  try {
    std::string path = "./forward.so", model, golden;
    for (int i = 1; i < argc; i += 2) {
      Require(i + 1 < argc, "missing argument");
      std::string key = argv[i];
      if (key == "--forward")
        path = argv[i + 1];
      else if (key == "--model-dir")
        model = argv[i + 1];
      else if (key == "--golden-dir")
        golden = argv[i + 1];
      else
        throw std::invalid_argument(key);
    }
    Smoke(path);
    if (model.empty()) return 0;
    Require(!golden.empty(), "missing golden directory");
    std::cout << std::setprecision(9);
    // Lazy CUDA/cuBLAS kernel loading retains driver memory until process
    // exit. Warm a full decode graph before measuring a fresh arena/DSO lifetime.
    const auto cold = Free();
    {
      auto w = WeightsArena::Load(model);
      auto kv = KvStateArena::Allocate(w.view().config, 1);
      auto scratch = ScratchArena::Allocate();
      auto io = ScratchArena::Allocate(8192 + sizeof(float) * w.view().config.unpadded_vocab_size);
      auto id = static_cast<int*>(io.view().device_ptr);
      CheckCuda(cudaMemset(id, 0, sizeof(int)));
      ForwardRunSpec spec{.end_visit = 48,
                          .run_embed = 1,
                          .run_lm_head = 1,
                          .is_decode = 1,
                          .reset_kv = 1,
                          .seq_len = 1,
                          .d_input_ids = id,
                          .d_hidden_out = id + 1,
                          .d_logits_out = reinterpret_cast<float*>(id + 2048)};
      if (w.view().layers[0].gate_up_proj[0].trellis_segmented) {
        MatchedRunner warm(w.view(), kv.view(), scratch.view());
        warm(spec);
      }
      Runner warm(path, &w.view(), &kv.view(), scratch.view());
      warm(spec);
    }
    const auto before = Free();
    std::cout << "cold_warmup_delta_bytes=" << int64_t(cold) - int64_t(before) << std::endl;
    bool ok = true;
    {
      auto w = WeightsArena::Load(model);
      auto kv = KvStateArena::Allocate(w.view().config, 1024);
      auto scratch = ScratchArena::Allocate();
      const bool packed = w.view().layers[0].gate_up_proj[0].trellis_segmented;
      auto check_track = [&](Track track) {
        const char* label = track == Track::Dense     ? "dense"
                            : track == Track::Matched ? "matched"
                            : track == Track::Packed  ? "packed"
                                                      : "raw";
        std::cout << "track " << label << std::endl;
        for (const auto& test : kCases) {
          auto file = SafetensorsFile::Open(std::filesystem::path(golden) /
                                            ("e2e_" + std::string(test.name) + ".safetensors"));
          auto available = Free();
          if (track == Track::Matched) {
            MatchedRunner run(w.view(), kv.view(), scratch.view());
            ok &= Case(run, w.view().config, kv.view(), file, test, track);
          } else {
            Runner run(path, &w.view(), &kv.view(), scratch.view());
            ok &= Case(run, w.view().config, kv.view(), file, test, track);
          }
          auto after_case = Free();
          auto loss = available > after_case ? available - after_case : 0;
          std::cout << test.name << " unload_loss_bytes=" << loss << std::endl;
          ok &= loss == 0;
        }
      };
      if (packed) check_track(Track::Matched);
      check_track(w.view().layers[0].q_proj.trellis_segmented ? Track::Dense
                  : packed                                    ? Track::Packed
                                                              : Track::Raw);
    }
    auto after = Free();
    size_t loss = before > after ? before - after : 0;
    std::cout << "teardown_loss_bytes=" << loss << std::endl;
    return ok && loss == 0 ? 0 : 1;
  } catch (const std::exception& e) {
    std::cerr << e.what() << std::endl;
    return 1;
  }
}
