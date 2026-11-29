#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

#include "loader/arenas.h"
#include "loader/kv_layout.h"
#include "ops/attention_ops.h"

namespace {
using flint::CheckCuda;
using BF = uint16_t;
constexpr int kDim = 128, kKv = 8 * kDim, kHeads = 24, kQ = kHeads * kDim, kRel = 1024;

void Require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}
float F32(BF b) { return std::bit_cast<float>(uint32_t(b) << 16); }
BF Bf16(float f) {
  uint32_t bits = std::bit_cast<uint32_t>(f);
  return (bits + 0x7fffu + ((bits >> 16) & 1)) >> 16;
}

template <class T>
std::vector<T> Read(const T* p, size_t count) {
  std::vector<T> v(count);
  CheckCuda(cudaMemcpy(v.data(), p, count * sizeof(T), cudaMemcpyDeviceToHost), "read test buffer");
  return v;
}
template <class T>
struct Buffer {
  flint::DeviceBuffer storage;
  explicit Buffer(size_t count) : storage(flint::AllocateDeviceBuffer(count * sizeof(T))) {}
  explicit Buffer(const std::vector<T>& v) : Buffer(v.size()) {
    CheckCuda(cudaMemcpy(get(), v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
  }
  T* get() const { return static_cast<T*>(storage.get()); }
};

std::vector<BF> Random(size_t n, unsigned seed, float amplitude, float center = 0) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> sample(-amplitude, amplitude);
  std::vector<BF> v(n);
  std::generate(v.begin(), v.end(), [&] { return Bf16(center + sample(rng)); });
  return v;
}

// Search the finite positive codebook. On an exact midpoint the even code wins.
template <size_t N>
uint8_t Nearest(float x, const std::array<float, N>& values) {
  auto hi = std::lower_bound(values.begin(), values.end(), x);
  if (hi == values.begin()) return 0;
  if (hi == values.end()) return N - 1;
  int i = hi - values.begin();
  float midpoint = (values[i - 1] + values[i]) * 0.5f;
  return x > midpoint || (x == midpoint && i % 2 == 0) ? i : i - 1;
}
constexpr std::array<float, 8> kE2m1{0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
const auto kE4m3 = [] {
  std::array<float, 127> values{};
  for (int i = 0; i < 127; ++i) {
    int e = i >> 3, m = i & 7;
    values[i] = e ? std::ldexp(1.f + m / 8.f, e - 7) : std::ldexp(float(m), -9);
  }
  return values;
}();

struct Encoded {
  std::vector<uint8_t> data, scales;
  std::vector<BF> decoded;
};
Encoded Encode(const std::vector<BF>& src) {
  Encoded out;
  out.decoded.resize(src.size());
  out.data.resize(src.size() / 2);
  out.scales.resize(src.size() / 16);
  for (size_t i = 0; i < src.size(); i += 16) {
    float peak = 0;
    for (int j = 0; j < 16; ++j) peak = std::max(peak, std::abs(F32(src[i + j])));
    uint8_t s = Nearest(peak / 6.f * 16.f, kE4m3);
    out.scales[i / 16] = s;
    float inv = s ? 16.f / kE4m3[s] : 0;
    for (int j = 0; j < 16; ++j) {
      float x = F32(src[i + j]);
      uint8_t code = Nearest(std::abs(x) * inv, kE2m1);
      if (s && std::signbit(x)) code |= 8;
      out.data[(i + j) / 2] |= code << (4 * (j % 2));
      float f = kE2m1[code & 7] * (kE4m3[s] / 16.f);
      out.decoded[i + j] = Bf16(code & 8 ? -f : f);
    }
  }
  return out;
}

template <class T>
size_t Differences(const std::vector<T>& a, const std::vector<T>& b) {
  Require(a.size() == b.size(), "comparison size mismatch");
  return std::inner_product(a.begin(), a.end(), b.begin(), size_t(0), std::plus<>(),
                            std::not_equal_to<>());
}

void PackTest() {
  constexpr int tokens = 5, pos = 62, cap = 69;
  constexpr size_t data_plane = 2 * 32768, scale_plane = 2 * 4096,
                   visit = 2 * (data_plane + scale_plane);
  static_assert(flint::Nvfp4FullVisitBytes(cap) == visit);
  Buffer<uint8_t> arena(2 * visit);
  CheckCuda(cudaMemset(arena.get(), 0xa5, 2 * visit));
  auto p = flint::VisitFullKvNvfp4(arena.get(), cap, 1);
  auto* base = arena.get() + visit;
  Require(p.k == base && p.v == base + data_plane && p.scale_k == base + 2 * data_plane &&
              p.scale_v == p.scale_k + scale_plane && p.capacity == cap,
          "visit layout");

  auto input = [](unsigned seed) {
    auto data = Random(tokens * kKv, seed, 4.f);
    // Distinct maxima per block exercise scales that underflow, are subnormal, or saturate.
    constexpr float maxima[]{0,     0.0001f, 0.001f, 0.01f,  22.6274f,
                             100.f, 200.f,   6.f,    6.375f, 7.125f};
    for (size_t b = 0; b < std::size(maxima); ++b) {
      for (int j = 0; j < 16; ++j)
        data[16 * b + j] = Bf16((j & 1 ? -1.f : 1.f) * maxima[b] * (j / 2) / 7.f);
    }
    // Exact FP4 midpoints on both signs with decoded scale 1.
    constexpr float midpoints[]{0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.f};
    for (int i = 0; i < 7; ++i) {
      data[7 * 16 + 2 * i] = Bf16(midpoints[i]);
      data[7 * 16 + 2 * i + 1] = Bf16(-midpoints[i]);
    }
    return data;
  };
  auto k = input(31), v = input(32);
  Buffer<BF> dk(k), dv(v), out(cap * kKv);
  Buffer<int32_t> position(std::vector<int32_t>{pos - 2});
  CheckCuda(flint_kv_cache_write_nvfp4(
      {dk.get(), dv.get(), p.k, p.v, p.scale_k, p.scale_v, tokens, 0, cap, position.get(), 2},
      nullptr));
  std::vector<uint8_t> expected_arena(2 * visit, 0xa5);
  size_t data_errors = 0, scale_errors = 0, decode_errors = 0, nonfinite = 0;
  for (bool value : {false, true}) {
    auto expected = Encode(value ? v : k);
    auto* cache = value ? p.v : p.k;
    auto* scale = value ? p.scale_v : p.scale_k;
    auto raw = Read(cache, data_plane), scales = Read(scale, scale_plane);
    for (int t = 0; t < tokens; ++t) {
      for (int h = 0; h < 8; ++h) {
        int slot = pos + t;
        size_t dest = (slot / 64) * 8 * 64 + h * 64 + slot % 64, src = t * 8 + h;
        for (int j = 0; j < 64; ++j) {
          auto byte = expected.data[src * 64 + j];
          data_errors += raw[dest * 64 + j] != byte;
          expected_arena[cache - arena.get() + dest * 64 + j] = byte;
        }
        for (int j = 0; j < 8; ++j) {
          auto byte = expected.scales[src * 8 + j];
          scale_errors += scales[dest * 8 + j] != byte;
          expected_arena[scale - arena.get() + dest * 8 + j] = byte;
        }
      }
    }
    CheckCuda(flint_kv_cache_dequant_nvfp4(cache, scale, out.get(), cap, nullptr));
    auto actual = Read(out.get() + pos * kKv, tokens * kKv);
    decode_errors += Differences(actual, expected.decoded);
    for (BF x : actual) nonfinite += !std::isfinite(F32(x));
  }
  std::cout << "pack data_mismatches=" << data_errors << "/" << 2 * tokens * 512
            << " scale_mismatches=" << scale_errors << "/" << 2 * tokens * 64
            << " bf16_mismatches=" << decode_errors << "/" << 2 * tokens * kKv
            << " nonfinite=" << nonfinite << '\n';
  Require(!data_errors && !scale_errors && !decode_errors && !nonfinite, "pack/unpack mismatch");
  Require(Read(arena.get(), 2 * visit) == expected_arena, "overwrote guard or padding");
}

struct Cache {
  Buffer<uint8_t> memory;
  flint::Nvfp4VisitPointers p;
  explicit Cache(int cap)
      : memory(flint::Nvfp4FullVisitBytes(cap)), p(flint::VisitFullKvNvfp4(memory.get(), cap, 0)) {}
  void Write(const BF* k, const BF* v, int tokens, int pos, const int32_t* d_pos = nullptr,
             int offset = 0) const {
    CheckCuda(flint_kv_cache_write_nvfp4(
        {k, v, p.k, p.v, p.scale_k, p.scale_v, tokens, pos, p.capacity, d_pos, offset}, nullptr));
  }
};

struct Queries {
  Buffer<BF> q, rel, sink;
  Queries(int tokens, int pos)
      : q(Random(tokens * kQ, 113, 1.f)),
        rel(Random(tokens * kHeads * kRel, 91, 3.f)),
        // Keep the sink competitive with the prefix even for long contexts.
        sink(Random(tokens * kHeads, 19, 2.f, std::log(float(1 + pos)))) {}
  void Attend(const Cache& cache, BF* y, float* scratch, int first, int tokens, int pos,
              const int32_t* d_pos = nullptr, int offset = 0, cudaStream_t stream = nullptr,
              bool match_batched_reductions = false) const {
    auto p = cache.p;
    CheckCuda(flint_attention_forward_nvfp4(
        {q.get() + first * kQ, p.k, p.v, p.scale_k, p.scale_v, rel.get() + first * kHeads * kRel,
         sink.get() + first * kHeads, y, scratch, tokens, pos, p.capacity, d_pos, offset,
         match_batched_reductions},
        stream));
  }
};

float HalfUlp(float x) { return std::ldexp(1.f, std::max(-126, std::ilogb(std::abs(x))) - 8); }
struct Error {
  double max_abs = 0, sum_sq = 0;
  bool within_tolerance = true;
};
// Stable, unsplit FP32 softmax, including the sink's zero contribution to the numerator.
Error ReferenceAttention(const std::vector<BF>& q, const std::vector<BF>& k,
                         const std::vector<BF>& v, const std::vector<BF>& rel,
                         const std::vector<BF>& sink, const std::vector<BF>& actual, int tokens,
                         int pos, bool fp16_pv) {
  std::vector<float> key(k.size()), value(v.size());
  std::transform(k.begin(), k.end(), key.begin(), F32);
  std::transform(v.begin(), v.end(), value.begin(), F32);
  std::vector<float> scores(pos + tokens);
  Error error;
  for (int row = 0; row < tokens * kHeads; ++row) {
    int last = pos + row / kHeads, head = (row % kHeads) / 3;
    std::array<float, kDim> query, sum{}, absolute_sum{};
    std::transform(q.begin() + row * kDim, q.begin() + (row + 1) * kDim, query.begin(), F32);
    float peak = F32(sink[row]);
    for (int t = 0; t <= last; ++t) {
      auto* x = key.data() + t * kKv + head * kDim;
      float dot = std::inner_product(query.begin(), query.end(), x, 0.f);
      int dist = last - t;
      float bias = dist < kRel ? F32(rel[row * kRel + dist]) : 0;
      scores[t] = dot / std::sqrt(float(kDim)) + bias;
      peak = std::max(peak, scores[t]);
    }
    float denom = std::exp(F32(sink[row]) - peak);
    for (int t = 0; t <= last; ++t) {
      float w = std::exp(scores[t] - peak);
      denom += w;
      auto* x = value.data() + t * kKv + head * kDim;
      for (int c = 0; c < kDim; ++c) {
        sum[c] += w * x[c];
        if (fp16_pv) absolute_sum[c] += w * std::abs(x[c]);
      }
    }
    for (int c = 0; c < kDim; ++c) {
      float ref = sum[c] / denom;
      float output = F32(actual[row * kDim + c]);
      Require(std::isfinite(output), "nonfinite attention output");
      double diff = std::abs(double(output) - ref);
      error.max_abs = std::max(error.max_abs, diff);
      error.sum_sq += diff * diff;
      // Half a BF16 ULP (relative bound), plus FP32 accumulation error near zero.
      // One FP16 probability conversion and four K=16 FP16 MMA destinations
      // per tile. An absolute weighted sum accounts for PV cancellation.
      constexpr float u = 1.f / 2048;
      float pv_bound = (5 * u / (1 - 5 * u)) * (absolute_sum[c] / denom);
      error.within_tolerance &= diff <= HalfUlp(ref) + pv_bound + 0.00001f;
    }
  }
  return error;
}

void Alignment(int cap, int pos) {
  constexpr int n = 256;
  const int live = pos + n, splits = flint_attention_splits(cap);
  Require(splits == (cap <= 8192 ? 16 : 32), "unexpected split count");
  Cache cache(cap);
  Buffer<BF> k(Random(live * kKv, 37, 3.f)), v(Random(live * kKv, 53, 2.f));
  cache.Write(k.get(), v.get(), live, 0);
  Buffer<BF> kd(live * kKv), vd(live * kKv);
  CheckCuda(flint_kv_cache_dequant_nvfp4(cache.p.k, cache.p.scale_k, kd.get(), live, nullptr));
  CheckCuda(flint_kv_cache_dequant_nvfp4(cache.p.v, cache.p.scale_v, vd.get(), live, nullptr));
  auto keys = Read(kd.get(), live * kKv), values = Read(vd.get(), live * kKv);
  Queries batch(n, pos);
  auto q = Read(batch.q.get(), n * kQ);
  CheckCuda(
      flint_q_norm_clip({batch.q.get(), nullptr, batch.q.get(), n, pos, 1, nullptr, 0}, nullptr));
  // The synthetic Q norm is below the clipping radius. Compute log_scale independently.
  for (int t = 0; t < n; ++t) {
    float factor = 1.f + 0.1f * std::log(std::max(1.f, (pos + t + 1) / 8192.f));
    for (int i = t * kQ; i < (t + 1) * kQ; ++i) q[i] = Bf16(F32(q[i]) * factor);
  }
  Require(q == Read(batch.q.get(), n * kQ), "q log_scale mismatch");
  auto rel = Read(batch.rel.get(), n * kHeads * kRel), sink = Read(batch.sink.get(), n * kHeads);
  Buffer<BF> out(n * kQ);
  int offset = std::min(5, pos);
  Buffer<int32_t> device_pos(std::vector<int32_t>{pos - offset});
  for (int tokens : {1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 32, 64, 127, 128, 256}) {
    int count = flint_attention_nvfp4_splits(tokens, cap);
    Require(flint_attention_nvfp4_splits(256, 256) == 1, "short prefill must write directly");
    Buffer<float> scratch(count > 1 ? count * tokens * kHeads * FLINT_ATTENTION_PARTIAL : 1);
    auto partials = count > 1 ? scratch.get() : nullptr;
    batch.Attend(cache, out.get(), partials, 0, tokens, pos);
    auto actual = Read(out.get(), tokens * kQ);
    batch.Attend(cache, out.get(), partials, 0, tokens, 0, device_pos.get(), offset);
    Require(actual == Read(out.get(), actual.size()), "device position mismatch");
    auto error = ReferenceAttention(q, keys, values, rel, sink, actual, tokens, pos, tokens > 1);
    std::cout << "attention position=" << pos << " tokens=" << tokens
              << " cpu_max_abs=" << error.max_abs
              << " cpu_rmse=" << std::sqrt(error.sum_sq / actual.size()) << '\n';
    Require(error.within_tolerance, "attention exceeds reference tolerance");
  }
}

// The largest unshifted V is 6 * 448. Sixty-four unit probabilities would
// overflow an unscaled FP16 tile accumulator, even though the mean is finite.
void MaxScalePrefill() {
  constexpr int n = 128;
  Cache cache(n);
  Buffer<BF> keys(std::vector<BF>(n * kKv, 0)), values(std::vector<BF>(n * kKv, Bf16(168.f)));
  cache.Write(keys.get(), values.get(), n, 0);
  Queries q(n, 0);
  CheckCuda(cudaMemset(q.rel.get(), 0, size_t(n) * kHeads * kRel * sizeof(BF)));
  CheckCuda(cudaMemset(q.sink.get(), 0, size_t(n) * kHeads * sizeof(BF)));
  Buffer<BF> out(n * kQ);
  q.Attend(cache, out.get(), nullptr, 0, n, 0);
  auto actual = Read(out.get(), n * kQ);
  for (int row = 0; row < n; ++row) {
    auto expected = Bf16(168.f * (row + 1) / (row + 2));
    Require(std::all_of(actual.begin() + row * kQ, actual.begin() + (row + 1) * kQ,
                        [=](BF v) { return v == expected; }),
            "maximum-scale prefill mismatch");
  }
}

// Replay one captured launch across both sides of the direct-write boundary.
// At position 63 a multirow verify also has an entirely masked final split for row zero.
void GraphPositions() {
  constexpr int cap = 8704;
  Cache cache(cap);
  Buffer<BF> k(Random(cap * kKv, 41, 2.f)), v(Random(cap * kKv, 43, 2.f));
  cache.Write(k.get(), v.get(), cap, 0);
  Queries q(128, 0);
  Buffer<BF> out(128 * kQ);

  Buffer<int32_t> device_pos(std::vector<int32_t>{0});
  cudaStream_t stream;
  CheckCuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  for (int tokens : {1, 8, 17, 43, 128}) {
    int splits = flint_attention_nvfp4_splits(tokens, cap);
    Buffer<float> scratch(size_t(splits) * tokens * kHeads * FLINT_ATTENTION_PARTIAL);
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    CheckCuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    q.Attend(cache, out.get(), scratch.get(), 0, tokens, 0, device_pos.get(), 0, stream);
    CheckCuda(cudaStreamEndCapture(stream, &graph));
    CheckCuda(cudaGraphInstantiate(&exec, graph, 0));
    for (int pos : {63, 1087, 4096, 8192, 0}) {
      q.Attend(cache, out.get(), scratch.get(), 0, tokens, pos);
      auto expected = Read(out.get(), tokens * kQ);
      CheckCuda(cudaMemcpy(device_pos.get(), &pos, sizeof(pos), cudaMemcpyHostToDevice));
      CheckCuda(cudaMemsetAsync(out.get(), 0xff, tokens * kQ * sizeof(BF), stream));
      CheckCuda(cudaMemsetAsync(scratch.get(), 0xff,
                                splits * tokens * kHeads * FLINT_ATTENTION_PARTIAL * sizeof(float),
                                stream));
      CheckCuda(cudaGraphLaunch(exec, stream));
      CheckCuda(cudaStreamSynchronize(stream));
      auto actual = Read(out.get(), expected.size());
      Require(actual == expected && std::all_of(actual.begin(), actual.end(),
                                                [](BF x) { return std::isfinite(F32(x)); }),
              "captured decode position mismatch");
    }
    CheckCuda(cudaGraphExecDestroy(exec));
    CheckCuda(cudaGraphDestroy(graph));
  }
  CheckCuda(cudaStreamDestroy(stream));
}

// A verify tile can cross a split boundary while the corresponding AR row is
// still on the other side. The diagnostic must return the same BF16 bits.
void MatchedReductions() {
  constexpr int width = 8, capacity = 9024;
  Cache cache(capacity);
  Buffer<BF> k(Random(capacity * kKv, 201, 2.f)), v(Random(capacity * kKv, 202, 1.f));
  cache.Write(k.get(), v.get(), capacity, 0);
  Buffer<BF> single(width * kQ), batch(width * kQ);
  Buffer<float> scratch(size_t(flint_attention_nvfp4_splits(width, capacity)) * width * kHeads *
                        FLINT_ATTENTION_PARTIAL);
  for (int pos : {0, 61, 1021, 2685, 9000}) {
    Queries queries(width, pos);
    Buffer<int32_t> device_pos(std::vector<int32_t>{pos});
    for (int i = 0; i < width; ++i)
      queries.Attend(cache, single.get() + i * kQ, scratch.get(), i, 1, pos + i, nullptr, 0,
                     nullptr, true);
    for (int n = 2; n <= width; ++n) {
      queries.Attend(cache, batch.get(), scratch.get(), 0, n, 0, device_pos.get(), 0, nullptr,
                     true);
      Require(Read(batch.get(), n * kQ) == Read(single.get(), n * kQ),
              "matched BF16 output differs between verify and AR");
    }
  }
}

void ChunkTest() {
  constexpr int n = 256, cap = 512;
  Buffer<BF> k(Random(n * kKv, 97, 2.f)), v(Random(n * kKv, 78, 1.f)), out(n * kQ);
  Queries queries(n, 0);
  Buffer<float> scratch(flint_attention_splits(cap) * n * kHeads * FLINT_ATTENTION_PARTIAL);
  Buffer<int32_t> zero(std::vector<int32_t>{0});
  auto keys = Encode(Read(k.get(), n * kKv)).decoded;
  auto values = Encode(Read(v.get(), n * kKv)).decoded;
  auto q = Read(queries.q.get(), n * kQ), rel = Read(queries.rel.get(), n * kHeads * kRel),
       sink = Read(queries.sink.get(), n * kHeads);
  std::vector<BF> single;

  for (int chunk : {1, 8, 64, 256}) {
    Cache cache(cap);
    CheckCuda(cudaMemset(out.get(), 0xff, n * kQ * sizeof(BF)));
    for (int t = 0; t < n; t += chunk) {
      auto* d_pos = chunk == 8 ? zero.get() : nullptr;
      int pos = d_pos ? 0 : t, offset = d_pos ? t : 0;
      cache.Write(k.get() + t * kKv, v.get() + t * kKv, chunk, pos, d_pos, offset);
      queries.Attend(cache, out.get() + t * kQ, scratch.get(), t, chunk, pos, d_pos, offset);
    }
    auto actual = Read(out.get(), n * kQ);
    auto error = ReferenceAttention(q, keys, values, rel, sink, actual, n, 0, chunk > 1);
    Require(error.within_tolerance, "chunk reference mismatch");
    if (chunk == 1) {
      single = actual;
    } else {
      for (size_t i = 0; i < actual.size(); ++i) {
        // Both paths share the same FP32 oracle. Add one BF16 spacing for
        // final rounding and the uncompensated prefill error for this fixture.
        float x = F32(single[i]), y = F32(actual[i]);
        Require(std::abs(y - x) <= HalfUlp(x) + HalfUlp(y) + 0.0025f, "chunk output mismatch");
      }
    }
  }
}
}  // namespace

int main() {
  try {
    std::cout << std::setprecision(std::numeric_limits<double>::max_digits10);
    for (int splits : {0, 33})
      Require(flint_bidirectional_attention({.tokens = 1, .capacity = 1}, 0, splits, nullptr) ==
                  cudaErrorInvalidValue,
              "invalid bidirectional attention split count");
    PackTest();
    Alignment(1024, 0);
    Alignment(1024, 448);
    Alignment(16384, 9000);
    MatchedReductions();
    ChunkTest();
    GraphPositions();
    MaxScalePrefill();
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
