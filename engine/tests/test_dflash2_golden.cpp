#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <span>
#include <type_traits>
#include <vector>

#include "common/cuda_check.h"
#include "common/splitmix64.h"
#include "loader/arenas.h"
#include "loader/kv_layout.h"
#include "loader/safetensors.h"
#include "loader/scratch_workspace.h"
#include "model/dflash2_forward.h"
#include "model/inkling2_forward.h"
#include "ops/dflash2_fp8_ops.h"
#include "ops/dflash2_mma_ops.h"
#include "ops/norm_ops.h"
#include "ops/spec_verify_ops.h"
#include "runtime/sampler.h"

namespace {
using namespace flint;
void Require(bool ok, const std::string& message) {
  if (!ok) throw std::runtime_error(message);
}
template <class T>
std::vector<T> Tensor(const SafetensorsFile& file, const std::string& name, TensorDType dtype) {
  auto* t = file.Find(name);
  Require(t && t->dtype == dtype, "invalid golden " + name);
  std::vector<T> v(t->nbytes / sizeof(T));
  std::memcpy(v.data(), file.Bytes(*t).data(), t->nbytes);
  return v;
}
template <class T>
std::vector<T> Read(const void* p, size_t count) {
  std::vector<T> v(count);
  CheckCuda(cudaMemcpy(v.data(), p, count * sizeof(T), cudaMemcpyDeviceToHost));
  return v;
}
float Value(uint16_t bits) { return std::bit_cast<float>(uint32_t(bits) << 16); }
float Value(float x) { return x; }
uint16_t Bf16(float x) {
  uint32_t bits = std::bit_cast<uint32_t>(x);
  return (bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16;
}
template <class T>
bool Compare(const std::vector<T>& actual, const std::vector<T>& expected, const std::string& key,
             double max_rel_l2 = 0.01) {
  Require(actual.size() == expected.size(), "shape mismatch " + key);
  double mx = 0, ss = 0, norm = 0;
  for (size_t i = 0; i < expected.size(); ++i) {
    double y = Value(expected[i]), d = Value(actual[i]) - y;
    Require(std::isfinite(d), "nonfinite " + key);
    mx = std::max(mx, std::abs(d));
    ss += d * d;
    norm += y * y;
  }
  std::cout << key << " max=" << mx << " relative_l2=" << std::sqrt(ss / std::max(norm, 1e-30))
            << std::endl;
  return ss <= max_rel_l2 * max_rel_l2 * norm;
}
template <class T>
T* Upload(ScratchWorkspace& ws, const std::vector<T>& v) {
  auto* dst = ws.Take<T>(v.size());
  CheckCuda(cudaMemcpy(dst, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
  return dst;
}

struct TestMatrix {
  Fp8MatrixView fp8;
  const uint16_t* bf16;
  struct Term {
    unsigned column;
    float weight;
  };
  std::vector<std::array<Term, 2>> rows;
};

// Two occupied blocks per row, with distinct row/block scales. All dequantized
// weights are exactly representable in BF16, including E4M3FN subnormals.
TestMatrix Matrix(ScratchWorkspace& ws, unsigned n, unsigned k, uint16_t block, int seed) {
  std::vector<uint8_t> codes(n * k);
  std::vector<float> scales(n * (k / block));
  std::vector<uint16_t> reference(codes.size());
  std::vector<std::array<TestMatrix::Term, 2>> terms(n);
  for (unsigned row = 0; row < n; ++row) {
    for (unsigned b = 0; b < k / block; ++b)
      scales[row * (k / block) + b] = std::ldexp(1.f, int((row + 3 * b) % 5) - 6);
    for (int j : {0, 1}) {
      unsigned col = (row * 37 + seed + j * (k / 2 + 11)) % k;
      unsigned mag = 1 + (row + j + seed) % 126;
      bool negative = (row + seed + j) % 2;
      codes[row * k + col] = mag | (negative ? 128 : 0);
      float value =
          std::ldexp(float((mag & 7) + (mag >= 8 ? 8 : 0)), std::max(int(mag / 8), 1) - 10);
      value *= scales[row * (k / block) + col / block];
      terms[row][j] = {col, negative ? -value : value};
      reference[row * k + col] = std::bit_cast<uint32_t>(negative ? -value : value) >> 16;
    }
  }
  return {{Upload(ws, codes), Upload(ws, scales), k, n, block},
          Upload(ws, reference),
          std::move(terms)};
}

// A full FC row exercises repeated block accumulation with FP32 scales that
// cannot be folded into BF16 weights without changing the rounded output.
void Fp8BlockScales() {
  constexpr int n = 2304, k = 9216, block = 128;
  std::vector<uint8_t> codes(n * k);
  std::vector<float> scales(n * k / block);
  std::vector<uint16_t> input(k);
  std::vector<std::array<float, 2>> bounds(n);
  for (int c = 0; c < k; ++c) input[c] = std::bit_cast<uint32_t>(float(c % 13 - 6)) >> 16;
  for (int row = 0; row < n; ++row) {
    double total = 0, magnitude = 0;
    for (int b = 0; b < k / block; ++b) {
      float scale = (1 + (row + 3 * b) % 29) / 37.f;
      scales[row * (k / block) + b] = scale;
      float dot = 0;
      for (int i = 0; i < block; ++i) {
        int col = b * block + i;
        bool neg = (col + row) % 3 == 0;
        int mant = (row + col) % 8;
        codes[row * k + col] = (neg ? 0xb8 : 0x38) + mant;
        dot += Value(input[col]) * (neg ? -1 : 1) * (1.f + mant / 8.f);
      }
      double term = double(scale) * dot;
      total += term;
      magnitude += std::abs(term);
    }
    // Block dots are exact eighths. Bound the FP32 FMA and stripe-sum
    // rounding before applying the final BF16 rounding to both endpoints.
    double error = (k / block) * std::numeric_limits<float>::epsilon() * magnitude;
    bounds[row] = {Value(Bf16(total - error)), Value(Bf16(total + error))};
  }
  auto arena = ScratchArena::Allocate(24ull << 20);
  ScratchWorkspace ws(arena.view());
  Fp8MatrixView w{Upload(ws, codes), Upload(ws, scales), k, n, block};
  auto* out = ws.Take<uint16_t>(n);
  CheckCuda(flint_dflash2_fc_fp8(Upload(ws, input), w, out, 1, nullptr));
  auto actual = Read<uint16_t>(out, n);
  for (int row = 0; row < n; ++row)
    Require(Value(actual[row]) >= bounds[row][0] && Value(actual[row]) <= bounds[row][1],
            "FP8 FC scale error at row " + std::to_string(row));
}

void Fp8Projections() {
  constexpr int H = 2304, Q = 4096, K = 1024, I = 6912, rows = 25, cap = 31;
  auto arena = ScratchArena::Allocate(440ull << 20);
  ScratchWorkspace ws(arena.view());
  auto fc = Matrix(ws, H, 4 * H, 128, 11), q = Matrix(ws, Q, H, 64, 3);
  auto k = Matrix(ws, K, H, 128, 7), v = Matrix(ws, K, H, 64, 19);
  auto gate = Matrix(ws, I, H, 128, 31), up = Matrix(ws, I, H, 64, 45);
  auto taps = std::vector<uint16_t>(rows * 4 * H);
  for (size_t i = 0; i < taps.size(); ++i) {
    float x = static_cast<int>((i * 11 + i / H) % 17) - 8;
    if (i % 29 == 0) x *= 65536;
    taps[i] = std::bit_cast<uint32_t>(x) >> 16;
  }
  auto* input = Upload(ws, taps);
  auto* norm = Upload(ws, std::vector<uint16_t>(H, 0x3f80));
  auto* pos = Upload(ws, std::vector<int>{23});
  constexpr int cache_size = 5 * 2 * cap * K;
  auto* cache = ws.Take<uint16_t>(cache_size);
  auto* hidden = ws.Take<uint16_t>(rows * H);
  auto* projected = ws.Take<uint16_t>(8 * I);
  auto* keys = ws.Take<uint16_t>(8 * K);
  auto* ss = ws.Take<float>(8 * H / 16);
  auto* delta = Upload(ws, std::vector<uint16_t>(8 * 576, 0x3e80));
  auto* base = Upload(ws, std::vector<uint16_t>(4 * H, 0x3f00));
  DFlash2StoreParams bf{};
  DFlash2Fp8StoreParams fp{};
  for (int i = 0; i < 5; ++i) {
    DraftKv ring{cache + (2 * i) * cap * K, cache + (2 * i + 1) * cap * K, cap};
    auto& key = i % 2 ? v : k;
    auto& value = i % 2 ? k : v;
    bf.layers[i] = {key.bf16, value.bf16, norm, ring};
    fp.layers[i] = {key.fp8, value.fp8, norm, ring};
  }
  auto check = [&](const char* name, auto run, auto* output, size_t n) {
    using T = std::remove_pointer_t<decltype(output)>;
    auto sample = [&](bool packed) {
      CheckCuda(cudaMemset(cache, 0x39, cache_size * 2));
      CheckCuda(cudaMemset(output, 0, n * sizeof(T)));
      run(packed);
      return Read<T>(output, n);
    };
    const auto oracle = sample(false), actual = sample(true);
    if (actual != oracle) {
      size_t diff = 0;
      for (size_t i = 0; i < n; ++i)
        if (actual[i] != oracle[i]) {
          if (diff < 8)
            std::cerr << name << "[" << i << "] expected " << oracle[i] << " actual " << actual[i]
                      << "\n";
          ++diff;
        }
      throw std::runtime_error(std::string("FP8 mismatch: ") + name +
                               " count=" + std::to_string(diff));
    }
  };
  check(
      "fc",
      [&](bool f) {
        CheckCuda(f ? flint_dflash2_fc_fp8(input, fc.fp8, hidden, 5, nullptr)
                    : flint_dflash2_fc(input, fc.bf16, hidden, 5, nullptr));
      },
      hidden, 8 * H);
  auto qkv = [&](bool f) {
    auto ring = fp.layers[0].cache;
    CheckCuda(f ? flint_dflash2_qkv_fp8(input, q.fp8, k.fp8, v.fp8, norm, norm, projected, keys,
                                        ring, pos, nullptr)
                : flint_dflash2_qkv(input, q.bf16, k.bf16, v.bf16, norm, norm, projected, keys,
                                    ring, pos, nullptr));
  };
  check("qkv query", qkv, projected, 8 * Q);
  check("qkv cache", qkv, cache, cache_size);
  check(
      "gate/up",
      [&](bool f) {
        CheckCuda(f ? flint_dflash2_gate_up_fp8(input, gate.fp8, up.fp8, projected, nullptr)
                    : flint_dflash2_gate_up(input, gate.bf16, up.bf16, projected, nullptr));
      },
      projected, 8 * I);
  for (bool down : {false, true}) {
    auto tmp = ws;
    auto w = Matrix(tmp, H, down ? I : Q, down ? 64 : 128, 17);
    auto conv = [&](bool f) {
      CheckCuda(cudaMemcpy(hidden, input, 8 * H * 2, cudaMemcpyDeviceToDevice));
      CheckCuda(
          f ? flint_dflash2_conv_post_fp8(input, w.fp8, down, base, delta, hidden, ss, nullptr)
            : flint_dflash2_conv_post(input, w.bf16, down, base, delta, hidden, ss, nullptr));
    };
    check("conv/residual", conv, hidden, 8 * H);
    check("conv ss", conv, ss, 8 * H / 16);
  }
  auto* counts = Upload(ws, std::vector<int>{3, 0, 1});
  fp.x = bf.x = input;
  fp.tokens = bf.tokens = 8;
  fp.d_pos = bf.d_pos = pos;
  auto fused_store = [&](bool packed) {
    CheckCuda(packed ? flint_dflash2_store_kv_fused_fp8(fp, nullptr)
                     : flint_dflash2_store_kv_fused(bf, nullptr));
  };
  check("fused KV", fused_store, cache, cache_size);
  fp.d_count = bf.d_count = counts;
  check("fused KV count", fused_store, cache, cache_size);
  fp.d_count = bf.d_count = nullptr;
  fp.d_accepted_draft = bf.d_accepted_draft = counts;
  fp.d_error_code = bf.d_error_code = counts + 1;
  check("fused KV accepted prefix", fused_store, cache, cache_size);
  fp.d_error_code = bf.d_error_code = counts + 2;
  check("fused KV verifier error", fused_store, cache, cache_size);
  fp.d_error_code = bf.d_error_code = nullptr;
  fp.d_accepted_draft = bf.d_accepted_draft = nullptr;
  // Compute the normalized FC input independently and evaluate the two nonzero
  // terms of each K/V dot in FP32. The BF16 MMA oracle can truncate low bits
  // internally for widely separated exponents, including on exact BF16 weights.
  for (int row = 0; row < rows; row += 8) {
    CheckCuda(flint_dflash2_fc(input + row * 4 * H, fc.bf16, hidden + row * H,
                               std::min(8, rows - row), nullptr));
  }
  CheckCuda(
      flint_rmsnorm({hidden, norm, hidden, nullptr, rows, H, FLINT_BF16, FLINT_BF16}, nullptr));
  auto normalized = Read<uint16_t>(hidden, rows * H);
  auto dense_reference = [&](const TestMatrix& w) {
    std::vector<uint16_t> result(rows * K);
    for (int t = 0; t < rows; ++t)
      for (int c = 0; c < K; ++c) {
        float dot = 0;
        for (auto term : w.rows[c]) dot += term.weight * Value(normalized[t * H + term.column]);
        result[t * K + c] = Bf16(dot);
      }
    return result;
  };
  auto ref_k = dense_reference(k), ref_v = dense_reference(v);
  auto* key = ws.Take<uint16_t>(rows * K);
  auto* val = ws.Take<uint16_t>(rows * K);
  check(
      "prefill KV",
      [&](bool f) {
        if (f) {
          fp.d_pos = nullptr;
          fp.pos = 23;
          fp.tokens = rows;
          CheckCuda(flint_dflash2_store_kv_prefill_fp8(fp, input, fc.fp8, norm, hidden, nullptr));
          Require(Read<uint16_t>(hidden, rows * H) == normalized, "FP8 prefill FC/norm");
        } else {
          for (int i = 0; i < 5; ++i) {
            auto& kr = i % 2 ? ref_v : ref_k;
            auto& vr = i % 2 ? ref_k : ref_v;
            CheckCuda(cudaMemcpy(key, kr.data(), kr.size() * 2, cudaMemcpyHostToDevice));
            CheckCuda(cudaMemcpy(val, vr.data(), vr.size() * 2, cudaMemcpyHostToDevice));
            CheckCuda(flint_dflash2_qk_norm_rope(key, norm, rows, 8, 23, nullptr));
            CheckCuda(flint_dflash2_kv_write(bf.layers[i].cache, key, val, rows, 23, nullptr));
          }
        }
      },
      cache, cache_size);
}

size_t Free() {
  size_t f, total;
  CheckCuda(cudaMemGetInfo(&f, &total));
  return f;
}
// Force equal signed-zero scores across tile and merge boundaries, including the last
// partial tile. Vary the sole positive winner and leave all other logits negative.
void SelectorTies() {
  constexpr int vocab = 200058, rank = 256;
  auto arena = ScratchArena::Allocate(108ul << 20);
  ScratchWorkspace ws(arena.view());
  std::vector<uint16_t> logits(kDraftTokens * vocab, Bf16(-1));
  std::array<std::vector<int>, kDraftTokens> expected;
  for (int t = 0; t < kDraftTokens; ++t) {
    const int winner = vocab - 1 - t;
    logits[t * vocab + winner] = Bf16(2);
    expected[t].push_back(winner);
    for (int i = 0; i < 32; ++i) {
      int id = (i / 2) * 8192 + (i % 2 ? 1024 : 1023) + t;
      logits[t * vocab + id] = i % 2 ? 0x8000 : 0;
      if (i < 15) expected[t].push_back(id);
    }
  }
  auto raw = Upload(ws, logits);
  auto w = ws.Take<uint16_t>(vocab * rank), projected = ws.Take<uint16_t>(kDraftTokens * rank);
  CheckCuda(cudaMemset(w, 0, size_t(vocab) * rank * 2));
  CheckCuda(cudaMemset(projected, 0, kDraftTokens * rank * 2));
  auto spec = Upload(ws, std::vector<ForwardDraftSpec>{{42, 27, 0, 0, 0}});
  auto result = ws.Take<ForwardDraftResult>(1);
  auto scratch = ws.Take<uint64_t>(flint_dflash2_topk_scratch_words());
  auto unary = ws.Take<float>(kDraftTokens * kSelectorTopK),
       scores = ws.Take<float>(kDraftTokens * kSelectorTopK * kSelectorTopK);
  CheckCuda(
      flint_dflash2_select(raw, projected, w, w, spec, result, scratch, unary, scores, nullptr));
  auto output = Read<ForwardDraftResult>(result, 1).front();
  for (int t = 0; t < kDraftTokens; ++t)
    Require(std::ranges::equal(expected[t], std::span(output.candidate_ids).subspan(t * 16, 16)) &&
                output.draft_ids[t] == expected[t][0],
            "global top-16 BF16 tie order");
}
void FusedConvPreNorm() {
  constexpr int h = 2304, groups = h / 16, rows = 8;
  auto arena = ScratchArena::Allocate(5ul << 20);
  ScratchWorkspace ws(arena.view());
  auto data = [&](int count, int seed) {
    std::vector<uint16_t> values(count);
    for (int i = 0; i < count; ++i) values[i] = Bf16(((i * seed) % 37 - 18) * .039f);
    return Upload(ws, values);
  };
  auto x = data(rows * h, 11), weight = data(4 * groups * h, 13), base = data(4 * h, 7),
       norm = data(h, 17);
  std::vector<float> sums(rows * groups);
  for (size_t i = 0; i < sums.size(); ++i) sums[i] = 1 + (i % 37) * .31f;
  auto ss = Upload(ws, sums);
  auto normalized = ws.Take<uint16_t>(rows * h), out = ws.Take<uint16_t>(rows * h);
  auto delta = ws.Take<uint16_t>(4 * rows * groups);
  CheckCuda(flint_dflash2_apply_norm(x, norm, ss, normalized, nullptr));
  CheckCuda(flint_dflash2_conv_pre(normalized, weight, base, delta, out, nullptr));
  auto expected = Read<uint16_t>(out, rows * h),
       expected_delta = Read<uint16_t>(delta, 4 * rows * groups);
  CheckCuda(cudaMemset(out, 0xff, rows * h * 2));
  CheckCuda(cudaMemset(delta, 0xff, 4 * rows * groups * 2));
  CheckCuda(flint_dflash2_conv_pre_norm(norm, ss, x, weight, base, delta, out, nullptr));
  Require(Read<uint16_t>(out, rows * h) == expected &&
              Read<uint16_t>(delta, 4 * rows * groups) == expected_delta,
          "drafter fused norm/conv rounded output and delta");
}
// Uniform attention has an analytical answer. Distinct values in the evicted
// prefix and the draft block exercise ring wrap, both visibility bounds and GQA.
void AttentionWindow() {
  constexpr int ctx = 2064, length = ctx + 8;
  auto arena = ScratchArena::Allocate(32ul << 20);
  ScratchWorkspace ws(arena.view());
  auto data = ws.Take<uint16_t>(length * 1024);
  auto k = ws.Take<uint16_t>(length * 1024), v = ws.Take<uint16_t>(length * 1024);
  auto q = ws.Take<uint16_t>(8 * 4096), out = ws.Take<uint16_t>(8 * 4096);
  CheckCuda(cudaMemset(q, 0, 8 * 4096 * 2));
  std::vector<uint16_t> values(length * 1024);
  auto bf16 = [](float x) {
    uint32_t bits = std::bit_cast<uint32_t>(x);
    return uint16_t((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
  };
  for (int t = 0; t < length; ++t)
    for (int d = 0; d < 1024; ++d)
      values[t * 1024 + d] = bf16(float(d / 128 + (t < 24 ? 128 : t >= ctx ? 64 : 0)));
  CheckCuda(cudaMemcpy(data, values.data(), values.size() * 2, cudaMemcpyHostToDevice));
  {
    DraftKv cache{k, v, 2056};
    CheckCuda(flint_dflash2_kv_write(cache, data, data, 1024, 0, nullptr));
    auto tail = data + 1024 * 1024;
    CheckCuda(flint_dflash2_kv_write(cache, tail, tail, length - 1024, 1024, nullptr));
    for (size_t bytes : {ws.rest.bytes, size_t(length) * sizeof(float)}) {
      CheckCuda(flint_dflash2_block_attention(
          cache, q, out, static_cast<float*>(ws.rest.device_ptr), bytes, ctx, nullptr));
      auto attention = Read<uint16_t>(out, 8 * 4096);
      for (int i = 0; i < 8 * 4096; ++i) {
        int kv_head = (i % 4096) / 128 / 4;
        int row = i / 4096;
        int visible = 2048 + 7 - row;
        float mean = kv_head + ((7 - row) * 128 + 8 * 64.f) / visible;
        Require(attention[i] == bf16(mean), "draft block visibility or GQA");
      }
    }
    constexpr int short_ctx = 27;
    CheckCuda(flint_dflash2_kv_write(cache, data, data, short_ctx + 8, 0, nullptr));
    CheckCuda(cudaMemset(ws.rest.device_ptr, 0xff, ws.rest.bytes));
    CheckCuda(flint_dflash2_block_attention(cache, q, out, static_cast<float*>(ws.rest.device_ptr),
                                            ws.rest.bytes, short_ctx, nullptr));
    auto actual = Read<uint16_t>(out, 8 * 4096);
    for (int i = 0; i < 8 * 4096; ++i)
      Require(actual[i] == bf16((i % 4096) / 512 + 24 * 128.f / (short_ctx + 8)),
              "short draft SWA with empty splits");
  }
}
// Compare the small-batch path with a nine-row cuBLAS prefill, then run a
// single captured store with changing device parameters across a small ring.
void StoreWindow(const ModelWeightsView& weights, KvStateArenaView kv, ScratchArenaView scratch,
                 const uint16_t* taps, cudaStream_t stream) {
  constexpr int capacity = 11, width = 1024, planes = 10, size = planes * capacity * width;
  auto storage = ScratchArena::Allocate(size * sizeof(uint16_t) + 1024);
  ScratchWorkspace ws(storage.view());
  auto cache = ws.Take<uint16_t>(size);
  auto params = ws.Take<int32_t>(2);
  kv.draft_swa_window = capacity;
  kv.draft_swa_kv = cache;
  DFlash2Runner runner(weights, kv, scratch, stream);
  auto clear = [&] { CheckCuda(cudaMemsetAsync(cache, 0, size * sizeof(uint16_t), stream)); };
  auto snapshot = [&] {
    CheckCuda(cudaStreamSynchronize(stream));
    return Read<uint16_t>(cache, size);
  };
  clear();
  runner.StoreContextKv(taps, 9, 7);
  auto prefill = snapshot();
  clear();
  runner.StoreContextKv(taps, 8, 7);
  auto full = snapshot();
  // Exclude the ninth row, present only in the prefill reference.
  for (int plane = 0; plane < planes; ++plane) {
    int start = (plane * capacity + (7 + 8) % capacity) * width;
    std::fill_n(prefill.begin() + start, width, 0);
  }
  Require(Compare(full, prefill, "store K/V vs cuBLAS prefill"), "short-store projection error");
  for (int n = 1; n <= 8; ++n) {
    clear();
    runner.StoreContextKv(taps, n, 7);
    auto actual = snapshot();
    for (int i = 0; i < size; ++i) {
      int row = (i / width % capacity + capacity - 7) % capacity;
      Require(actual[i] == (row < n ? full[i] : 0), "short-store host count or ring slot");
    }
  }
  cudaGraph_t graph{};
  cudaGraphExec_t exec{};
  CheckCuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  runner.StoreContextKv(taps, 8, 0, params, params + 1);
  CheckCuda(cudaStreamEndCapture(stream, &graph));
  CheckCuda(cudaGraphInstantiate(&exec, graph, 0));
  CheckCuda(cudaGraphDestroy(graph));
  for (auto [pos, count] : {std::pair{10, 3}, std::pair{7, 0}, std::pair{8, 8}}) {
    clear();
    runner.StoreContextKv(taps, 8, pos);
    auto expected = snapshot();
    std::array<int32_t, 2> settings{pos, count};
    CheckCuda(
        cudaMemcpyAsync(params, settings.data(), sizeof(settings), cudaMemcpyHostToDevice, stream));
    CheckCuda(cudaMemsetAsync(cache, 0x5a, size * sizeof(uint16_t), stream));
    CheckCuda(cudaGraphLaunch(exec, stream));
    auto actual = snapshot();
    for (int i = 0; i < size; ++i) {
      int row = (i / width % capacity + capacity - pos) % capacity;
      Require(actual[i] == (row < count ? expected[i] : 0x5a5a),
              "captured store mask or ring slot");
    }
  }
  CheckCuda(cudaGraphExecDestroy(exec));
}
bool Case(const std::filesystem::path& model, const std::filesystem::path& draft_dir,
          const std::filesystem::path& dir, bool warmup) {
  auto file = SafetensorsFile::Open(dir / "dflash2_golden.safetensors");
  auto ids = [&](const std::string& key) { return Tensor<int>(file, key, TensorDType::kI32); };
  auto prompt = ids("prompt_ids"), gold = ids("spec_generated_ids");
  Require(!gold.empty() && gold == ids("ar_generated_ids"), "AR fixture mismatch");
  unsigned n = prompt.size();
  auto weights = WeightsArena::Load(model, nullptr, draft_dir);
  auto kv = KvStateArena::Allocate(weights.view().config,
                                   std::max<size_t>(1040, n + gold.size() + 8), true);
  auto scratch = ScratchArena::Allocate();
  auto target_ws = scratch.view();
  auto draft_ws = DFlash2Runner::ReserveScratch(target_ws);
  auto io = ScratchArena::Allocate((16ul << 20) + size_t(n) * 2304 * 24);
  ScratchWorkspace ws(io.view());
  auto all_logits = ws.Take<float>(8 * 200058);
  auto input = ws.Take<int>(std::max(n, 8u)), next = ws.Take<int>(8);
  auto hidden = ws.Take<uint16_t>(std::max(n, 8u) * 2304),
       taps = ws.Take<uint16_t>(std::max(n, 8u) * 4 * 2304);
  ForwardRunSpec spec{.end_visit = 48,
                      .run_embed = 1,
                      .run_lm_head = 1,
                      .reset_kv = 1,
                      .seq_len = n,
                      .d_input_ids = input,
                      .d_hidden_out = hidden,
                      .d_next_token = next,
                      .d_taps_out = taps};
  const bool packed = weights.view().layers[0].gate_up_proj[0].trellis_segmented;
  const auto fixture = Tensor<uint16_t>(file, "prefill_taps", TensorDType::kBF16);
  int expected_anchor = ids("prefill_bonus_id").at(0);
  bool ok = true;
  auto prefill = [&](InklingRunner& runner, const char* track, double limit) {
    CheckCuda(cudaMemcpyAsync(input, prompt.data(), n * sizeof(int), cudaMemcpyHostToDevice,
                              runner.stream()));
    int token = runner.Run(spec, {}).next_token_id;
    std::cout << track << " prefill_bonus_id=" << token << std::endl;
    Require(token == expected_anchor, "prefill bonus");
    ok &= Compare(Read<uint16_t>(taps, fixture.size()), fixture, "prefill_taps", limit);
    return token;
  };
  if (packed) {
    InklingRunner canonical(weights.view(), kv.view(), target_ws, nullptr, true);
    prefill(canonical, "matched", 0.05);
  }
  InklingRunner target(weights.view(), kv.view(), target_ws, nullptr);
  DFlash2Runner draft(weights.view(), kv.view(), draft_ws, target.stream());
  // Compensated-MMA rounding can change expert routing over 48 visits (observed L2 0.060).
  int anchor = prefill(target, packed ? "packed" : "raw", packed ? 0.065 : 0.05);
  auto upload = [&](void* dst, const void* src, size_t bytes) {
    CheckCuda(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, target.stream()));
  };
  DFlash2Capture cap{};
  cap.embed_block = ws.Take<uint16_t>(8 * 2304);
  for (auto& layer : cap.layer_out) layer = ws.Take<uint16_t>(8 * 2304);
  cap.head_hidden = ws.Take<uint16_t>(8 * 2304);
  cap.unary = ws.Take<float>(7 * 16);
  cap.scores = ws.Take<float>(7 * 16 * 16);
  auto bf = [&](const std::string& key, const void* p, double max_rel_l2 = 0.01) {
    auto expected = Tensor<uint16_t>(file, key, TensorDType::kBF16);
    ok &= Compare(Read<uint16_t>(p, expected.size()), expected, key, max_rel_l2);
  };
  // Isolate draft module errors from target prefill parity (48-visit looped MoE taps).
  auto isolated = ws.Take<uint16_t>(fixture.size());
  upload(isolated, fixture.data(), fixture.size() * 2);
  if (!warmup) {
    Require(n >= 9, "short-store fixture needs nine tap rows");
    StoreWindow(weights.view(), kv.view(), draft_ws, isolated, target.stream());
  }
  draft.StoreContextKv(isolated, n, 0);
  CheckCuda(cudaDeviceSynchronize());
  for (int i = 0; i < 5; ++i) {
    auto layer = "layer_" + std::to_string(i);
    auto& v = kv.view();
    size_t plane = size_t(v.draft_swa_window) * 1024;
    auto k = static_cast<uint16_t*>(v.draft_swa_kv) + i * 2 * plane;
    bf("ctx_kv." + layer + ".k", k);
    bf("ctx_kv." + layer + ".v", k + plane);
  }
  std::array<int, 8> block{anchor};
  ForwardDraftResult proposal;
  draft.Draft({anchor, int(n), 0, 0, 0}, proposal, &cap);
  const std::string prefix = "round_0.";
  Require(std::ranges::equal(ids(prefix + "draft_ids"), proposal.draft_ids),
          "composed greedy path");
  bf(prefix + "embed_block", cap.embed_block);
  // FP64 attention alone moves the final layer by 4.13% and the head by
  // 1.70% versus eager FP32 on this fixture (2026-11-27 findings).
  for (int i = 0; i < 5; ++i)
    bf(prefix + "layer_" + std::to_string(i) + "_out", cap.layer_out[i], i == 4 ? 0.05 : 0.01);
  bf(prefix + "head_hidden", cap.head_hidden, 0.02);
  auto ranked_logits = Tensor<float>(file, prefix + "unary_logits", TensorDType::kF32);
  ok &= Compare(Read<float>(cap.unary, ranked_logits.size()), ranked_logits,
                "composed sorted unary logits");
  // Split-KV reduction rounds a few attention elements differently from the
  // dense FP32 oracle. Measure each layer on identical inputs before comparing
  // edge matrices, whose axes are the *ranked token IDs* of adjacent rows.
  std::array<std::vector<uint16_t>, 5> reference;
  for (int i = 0; i < 5; ++i) {
    reference[i] =
        Tensor<uint16_t>(file, prefix + "layer_" + std::to_string(i) + "_out", TensorDType::kBF16);
    auto device = ws.Take<uint16_t>(reference[i].size());
    upload(device, reference[i].data(), reference[i].size() * sizeof(uint16_t));
    cap.reference_layer_out[i] = device;
  }
  std::cout << "teacher-forced decoder and selector" << std::endl;
  draft.Draft({anchor, int(n), 0, 0, 0}, proposal, &cap);
  for (int i = 0; i < 5; ++i) bf(prefix + "layer_" + std::to_string(i) + "_out", cap.layer_out[i]);
  bf(prefix + "head_hidden", cap.head_hidden);
  Require(std::ranges::equal(ids(prefix + "cand_ids"), proposal.candidate_ids),
          "selector top-16 IDs");
  Require(std::ranges::equal(ids(prefix + "draft_ids"), proposal.draft_ids),
          "selector greedy path");
  for (auto [key, ptr] :
       {std::pair{"unary_logits", cap.unary}, std::pair{"selector_scores", cap.scores}}) {
    auto expected = Tensor<float>(file, prefix + key, TensorDType::kF32);
    ok &= Compare(Read<float>(ptr, expected.size()), expected, key);
  }
  // The walk below consumes the scores from the unforced eager block.
  std::ranges::fill(cap.reference_layer_out, nullptr);
  draft.Draft({anchor, int(n), 0, 0, 0}, proposal, &cap);
  for (float temperature : {0.f, 1.f}) {
    ForwardDraftResult eager, graph;
    ForwardDraftSpec settings{anchor, int(n), temperature, 12345, 0};
    draft.Draft(settings, eager);
    settings.use_cuda_graph = 1;
    draft.Draft(settings, graph);
    Require(!std::memcmp(&eager, &graph, sizeof(graph)), "graph/eager mismatch");
    if (temperature > 0) {
      auto scores = Read<float>(cap.scores, kDraftTokens * kSelectorTopK * kSelectorTopK);
      int predecessor = 0;
      uint64_t walk = settings.seed;
      for (int e = 0; e < kDraftTokens; ++e) {
        auto row = std::span(scores).subspan((e * kSelectorTopK + predecessor) * kSelectorTopK,
                                             kSelectorTopK);
        float peak = *std::ranges::max_element(row);
        double sum = 0;
        for (float value : row) sum += std::exp((value - peak) / temperature);
        double draw = flint::SplitMixUniform(walk);
        int chosen = -1;
        for (int c = 0; c < kSelectorTopK; ++c) {
          float q = std::exp((row[c] - peak) / temperature) / sum;
          Require(std::abs(graph.q_probs[e * kSelectorTopK + c] - q) < 1e-6,
                  "conditional draft probability");
          if (chosen < 0 && (draw -= q) < 0) chosen = c;
        }
        Require(
            chosen >= 0 && graph.draft_ids[e] == graph.candidate_ids[e * kSelectorTopK + chosen],
            "seeded draft path");
        predecessor = chosen;
      }
      std::vector<float> target_logits(8 * 200058, -INFINITY);
      // A disjoint target must reject immediately and return its only token.
      int outside = 0;
      auto candidates = std::span(graph.candidate_ids).first(16);
      while (std::ranges::find(candidates, outside) != candidates.end()) ++outside;
      target_logits[outside] = 0;
      uint64_t seed = 21;
      auto verified = VerifySpeculative(graph.draft_ids, {}, graph.candidate_ids, graph.q_probs,
                                        target_logits, 200058, temperature, 0, 1, seed);
      Require(!verified.accepted_draft_count && verified.bonus_token == outside,
              "sparse rejection");
    }
  }
  draft.StoreContextKv(taps, n, 0);
  std::vector<int> generated{anchor};
  spec.seq_len = 8;
  spec.reset_kv = 0;
  spec.pos_offset = n;
  uint64_t rng = 0;
  // The target and reference prefill taps have different BF16 rounding. Replay
  // the same proposal before comparing acceptance and the rejection bonus.
  const auto fixture_ids = ids("round_0.draft_ids");
  std::ranges::copy(fixture_ids, block.begin() + 1);
  upload(input, block.data(), sizeof(block));
  target.RunVerify(spec);
  auto oracle =
      VerifySpeculative(fixture_ids, Read<int>(next, 8), {}, {}, {}, 200058, 0, 0, 0, rng);
  Require(oracle.accepted_draft_count == ids("round_0.accepted_count")[0] &&
              oracle.bonus_token == ids("round_0.next_bonus_id")[0],
          "first verification on fixture proposal");
  target.CommitVerify(n, 8, 0);
  int accepted = 0;
  for (int round = 0; generated.size() < gold.size(); ++round) {
    block[0] = anchor;
    draft.Draft({anchor, int(spec.pos_offset), 0, 0, 1}, proposal);
    std::ranges::copy(proposal.draft_ids, block.begin() + 1);
    upload(input, block.data(), sizeof(block));
    spec.d_logits_out = all_logits;
    target.RunVerify(spec, {.return_logits = round == 0});
    auto verified = Read<int>(next, 8);
    if (round == 0) {
      auto logits = Read<float>(all_logits, 8 * 200058);
      for (int j = 0; j < 8; ++j) {
        auto row = std::span(logits).subspan(j * 200058, 200058);
        Require(std::max_element(row.begin(), row.end()) - row.begin() == verified[j],
                "verify logits row");
      }
    }
    auto result =
        VerifySpeculative(std::span(block).subspan(1), verified, {}, {}, {}, 200058, 0, 0, 0, rng);
    int a = result.accepted_draft_count;
    std::cout << "round " << round << " accepted=" << a << " bonus=" << result.bonus_token
              << std::endl;
    auto expected =
        std::mismatch(block.begin() + 1, block.end(), verified.begin()).first - (block.begin() + 1);
    Require(a == expected, "accepted draft count");
    Require(result.bonus_token == verified[a], "verification bonus");
    int count = std::min<size_t>(1 + a, gold.size() - generated.size());
    accepted += std::min(a, count);
    target.CommitVerify(spec.pos_offset, 8, count);

    draft.StoreContextKv(taps, count, spec.pos_offset);
    spec.pos_offset += count;
    for (int i = 0; i < count; ++i) generated.push_back(i < a ? block[i + 1] : result.bonus_token);
    anchor = generated.back();
    if (warmup) break;
  }
  if (!warmup) {
    std::cout << "accepted=" << accepted << std::endl;
    Require(generated == gold, "speculative sequence mismatch");
    std::cout << "short_math matched " << gold.size() << " tokens" << std::endl;

    // Cross the SWA ring boundary with live, nonzero history. Compare the
    // committed fixed state against directly evaluating just the accepted prefix.
    spec.pos_offset = 1021;
    auto& v = kv.view();
    auto sizes = ComputeKvArenaSizes(weights.view().config);
    auto snapshot = [&]() {
      CheckCuda(cudaStreamSynchronize(target.stream()));
      std::vector<std::byte> fixed;
      for (auto [ptr, bytes] : FixedKvRegions(v, sizes))
        if (bytes) {
          auto data = Read<std::byte>(ptr, bytes);
          fixed.insert(fixed.end(), data.begin(), data.end());
        }
      return fixed;
    };
    auto seed = [&]() {
      CheckCuda(cudaMemsetAsync(v.arena_base, 0x39, v.arena_bytes, target.stream()));
    };
    // Replay one captured commit/store tail with controlled verifier outputs.
    // Poison accepted_draft on error so a kernel ignoring error_code is visible.
    auto params = ws.Take<int32_t>(3);
    auto stream = target.stream();
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    CheckCuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    target.EnqueueCommitDevice(8, params, params + 1, params + 2);
    draft.EnqueueStoreContextDevice(taps, 8, params, params + 1, params + 2);
    CheckCuda(cudaStreamEndCapture(stream, &graph));
    CheckCuda(cudaGraphInstantiate(&exec, graph, 0));
    CheckCuda(cudaGraphDestroy(graph));
    const size_t draft_bytes = ComputeKvArenaSizes(weights.view().config, true).draft_swa;
    for (unsigned keep : {0u, 2u, 3u, 4u, 7u, 8u}) {
      seed();
      if (keep) {
        spec.seq_len = keep;
        target.Run(spec, {});
      }
      auto expected = snapshot();
      seed();
      spec.seq_len = 8;
      target.RunVerify(spec);
      target.CommitVerify(spec.pos_offset, 8, keep);
      Require(snapshot() == expected, "wrapped SWA or SConv commit " + std::to_string(keep));
      for (bool error : {false, true}) {
        if (error && keep != 0) continue;
        unsigned graph_keep = error ? 0 : std::max(5u, keep);
        std::array<int32_t, 3> packet{int(spec.pos_offset), error ? 7 : int(graph_keep) - 1,
                                      error ? SPEC_VERIFY_INVALID_CANDIDATE : SPEC_VERIFY_OK};
        seed();
        target.RunVerify(spec);
        // The standalone small-M store is the oracle for every ring byte,
        // including the unmodified slots outside the accepted prefix.
        if (graph_keep) draft.StoreContextKv(taps, graph_keep, spec.pos_offset);
        CheckCuda(cudaStreamSynchronize(stream));
        auto expected_draft = Read<std::byte>(v.draft_swa_kv, draft_bytes);
        CheckCuda(cudaMemsetAsync(v.draft_swa_kv, 0x39, draft_bytes, stream));
        upload(params, packet.data(), sizeof(packet));
        CheckCuda(cudaGraphLaunch(exec, stream));
        target.MarkInGraphCommitted(spec.pos_offset, 8, graph_keep);
        draft.MarkInGraphStored(taps, spec.pos_offset, graph_keep);
        Require(target.CommitVerify(spec.pos_offset, 8, keep) == (keep < graph_keep),
                "unexpected host truncation work");
        Require(!draft.StoreContextKv(taps, keep, spec.pos_offset), "duplicate context store");
        Require(snapshot() == expected, "device commit or host truncation changed target prefix");
        Require(Read<std::byte>(v.draft_swa_kv, draft_bytes) == expected_draft,
                "device store changed masked draft slots");
      }
      if (keep == 3) {
        auto different = block;
        std::fill(different.begin() + keep, different.end(), 777);
        upload(input, different.data(), sizeof(different));
        seed();
        target.RunVerify(spec);
        target.CommitVerify(spec.pos_offset, 8, keep);
        Require(snapshot() == expected, "rejected draft changed committed prefix");
        upload(input, block.data(), sizeof(block));
      }
    }
    CheckCuda(cudaGraphExecDestroy(exec));
    std::cout << "device commit/store exact for 5->0, 5->3, 8->8 and verifier error" << std::endl;
    std::cout << "wraparound SWA and SConv rollback exact for 0, 2, 3, 4, 7, 8" << std::endl;
  }
  return ok;
}
}  // namespace
int main(int argc, char** argv) {
  try {
    if (argc == 1) {
      Fp8BlockScales();
      Fp8Projections();
      auto regressions = [] {
        SelectorTies();
        FusedConvPreNorm();
        AttentionWindow();
      };
      regressions();
      auto before = Free();
      regressions();
      Require(Free() == before, "warmed draft operator teardown");
      return 0;
    }
    if (argc != 4)
      throw std::invalid_argument("usage: dflash2_tests MODEL_DIR DRAFT_DIR GOLDEN_DIR");
    Case(argv[1], argv[2], argv[3], true);
    auto before = Free();
    bool ok = Case(argv[1], argv[2], argv[3], false);
    CheckCuda(cudaDeviceSynchronize());
    auto loss = int64_t(before) - int64_t(Free());
    std::cout << "teardown_delta_bytes=" << loss << std::endl;
    Require(loss == 0, "teardown leak");
    Require(ok, "draft module parity");
  } catch (const std::exception& e) {
    std::cerr << e.what() << std::endl;
    return 1;
  }
}
