#include <cuda_fp16.h>
#include <linux/if_alg.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <span>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <vector>

#include "loader/arenas.h"
#include "loader/safetensors.h"
#include "model/submodules.h"
#include "model/visit_plan.h"
#include "ops/attention_ops.h"
#include "ops/exl3_dense_ops.h"
#include "ops/exl3_moe_ops.h"
#include "ops/moe_ops.h"
#include "ops/norm_ops.h"
#include "ops/sconv_ops.h"
#include "ops/small_bf16_ops.h"
#include "ops/spec_rollback.h"

namespace {
using namespace flint;
void Require(bool ok, const std::string& why) {
  if (!ok) throw std::runtime_error(why);
}
void Check(int status) {
  Require(status == 0, cudaGetErrorString(static_cast<cudaError_t>(status)));
}
template <class T>
class Buffer {
 public:
  explicit Buffer(size_t count) : n(count) {
    void* p;
    Check(cudaMalloc(&p, n * sizeof(T)));
    ptr.reset(static_cast<T*>(p));
  }
  explicit Buffer(const std::vector<T>& src) : Buffer(src.size()) {
    Check(cudaMemcpy(get(), src.data(), n * sizeof(T), cudaMemcpyHostToDevice));
  }
  T* get() const { return ptr.get(); }
  std::vector<T> read() const {
    std::vector<T> dst(n);
    Check(cudaMemcpy(dst.data(), get(), n * sizeof(T), cudaMemcpyDeviceToHost));
    return dst;
  }
  void zero() { Check(cudaMemset(get(), 0, n * sizeof(T))); }

 private:
  size_t n;
  std::unique_ptr<T, detail::DeviceFree> ptr;
};
float BFloat(uint16_t bits) { return std::bit_cast<float>(uint32_t(bits) << 16); }
uint16_t B(float x) {
  unsigned u = std::bit_cast<unsigned>(x);
  return (u + 0x7fff + ((u >> 16) & 1)) >> 16;
}
struct Fixture {
  SafetensorsFile file;
  std::map<std::string, Buffer<std::byte>> device;
  const TensorEntry& entry(const std::string& name) const {
    auto e = file.Find(name);
    Require(e != nullptr, "missing " + name);
    return *e;
  }
  template <class T = void>
  const T* data(const std::string& name) {
    auto bytes = file.Bytes(entry(name));
    auto [it, inserted] = device.try_emplace(name, bytes.size());
    if (inserted)
      Check(cudaMemcpy(it->second.get(), bytes.data(), bytes.size(), cudaMemcpyHostToDevice));
    return reinterpret_cast<const T*>(it->second.get());
  }
  template <class T>
  std::vector<T> host(const std::string& name) const {
    auto bytes = file.Bytes(entry(name));
    Require(bytes.size() % sizeof(T) == 0, "invalid size " + name);
    std::vector<T> result(bytes.size() / sizeof(T));
    memcpy(result.data(), bytes.data(), bytes.size());
    return result;
  }
};
bool alignment_ok = true;
void Compare(const std::string& name, const std::vector<float>& actual,
             const std::vector<float>& ref, double max_limit, double rms_limit,
             double min_cosine = 0.99999) {
  Require(!ref.empty() && ref.size() == actual.size(), "shape " + name);
  double mx = 0, ma = 0, ss = 0, xx = 0, yy = 0, xy = 0;
  size_t exact = 0;
  for (size_t i = 0; i < ref.size(); ++i) {
    double x = actual[i], y = ref[i], d = std::abs(x - y);
    Require(std::isfinite(d), "nonfinite " + name);
    mx = std::max(mx, d);
    ma += d;
    ss += d * d;
    xx += x * x;
    yy += y * y;
    xy += x * y;
    exact += std::bit_cast<uint32_t>(actual[i]) == std::bit_cast<uint32_t>(ref[i]);
  }
  double rmse = sqrt(ss / ref.size()), cos = xx && yy ? xy / sqrt(xx * yy) : double(xx == yy);
  std::cout << name << " " << std::setprecision(9) << mx << " " << ma / ref.size() << " " << rmse
            << " " << cos << " " << exact << "/" << ref.size() << std::endl;
  if (max_limit == 0) Require(exact == ref.size(), "bitwise mismatch " + name);
  if (!(mx <= max_limit && rmse <= rms_limit && cos >= min_cosine)) {
    std::cerr << "tolerance " << name << std::endl;
    alignment_ok = false;
  }
}
void CompareBF(const std::string& name, const std::vector<uint16_t>& x,
               const std::vector<uint16_t>& y, double mx, double rms, double min_cosine = 0.99999) {
  std::vector<float> a(x.size()), b(y.size());
  std::transform(x.begin(), x.end(), a.begin(), BFloat);
  std::transform(y.begin(), y.end(), b.begin(), BFloat);
  Compare(name, a, b, mx, rms, min_cosine);
}
void CompareBF(Fixture& f, const std::string& name, const Buffer<uint16_t>& buf, double mx,
               double rms, double min_cosine = 0.99999) {
  CompareBF(name, buf.read(), f.host<uint16_t>(name), mx, rms, min_cosine);
}
std::string Hex(const uint8_t* p, size_t n) {
  std::ostringstream out;
  for (size_t i = 0; i < n; ++i) out << std::hex << std::setfill('0') << std::setw(2) << int(p[i]);
  return out.str();
}
std::string Digest(const std::vector<uint16_t>& data) {
  struct Socket {
    int fd;
    ~Socket() {
      if (fd >= 0) close(fd);
    }
  };
  Socket hash{socket(AF_ALG, SOCK_SEQPACKET, 0)};
  sockaddr_alg address{};
  address.salg_family = AF_ALG;
  strcpy(reinterpret_cast<char*>(address.salg_type), "hash");
  strcpy(reinterpret_cast<char*>(address.salg_name), "sha256");
  Require(bind(hash.fd, reinterpret_cast<sockaddr*>(&address), sizeof(address)) == 0,
          "bind sha256");
  Socket op{accept(hash.fd, nullptr, nullptr)};
  const auto* bytes = reinterpret_cast<const char*>(data.data());
  size_t size = data.size() * 2;
  for (size_t i = 0; i < size;) {
    size_t chunk = std::min<size_t>(65536, size - i);
    auto sent = send(op.fd, bytes + i, chunk, MSG_MORE);
    Require(sent > 0, "sha256 update");
    i += sent;
  }
  Require(send(op.fd, nullptr, 0, 0) == 0, "sha256 finish");
  uint8_t digest[32];
  Require(read(op.fd, digest, 32) == 32, "sha256 digest");
  return Hex(digest, 32);
}
void Exl(Fixture& f, const Gemm& g, ScratchArenaView ws) {
  for (auto group : {"exl3.3_0", "exl3.3_5", "exl3.6_0"}) {
    std::string p = std::string(group) + ".";
    int k = f.entry(p + "suh").shape.at(0), n = f.entry(p + "svh").shape.at(0),
        k2 = f.entry(p + "trellis").shape.at(2) / 8;
    Require(f.host<unsigned>(p + "mul1").at(0) == FLINT_EXL3_MUL1_MAGIC, "mul1");
    Exl3MatrixView mat{f.data<int16_t>(p + "trellis"),
                       f.data<uint16_t>(p + "suh"),
                       f.data<uint16_t>(p + "svh"),
                       (unsigned)k,
                       (unsigned)n,
                       (uint8_t)k2};
    Buffer<uint16_t> inner(k * n);
    Check(flint_exl3_decode_inner_f16({mat.trellis, inner.get(), k, n, k2}, nullptr));
    auto decoded = inner.read();
    auto digest = Digest(decoded);
    auto expected = f.host<uint8_t>(p + "inner_sha256");
    Require(digest == Hex(expected.data(), expected.size()), p + "SHA mismatch " + digest);
    std::cout << p << "inner_sha256 " << digest << " exact\n";
    auto slice = f.host<uint16_t>(p + "inner_f16_slice");
    for (int i = 0; i < 32; ++i)
      Require(
          std::equal(slice.begin() + i * 32, slice.begin() + (i + 1) * 32, decoded.begin() + i * n),
          p + "slice");
    std::cout << p << "inner_f16_slice 0 0 0 1 1024/1024\n";
    int t = f.entry(p + "x").shape.at(0);
    Buffer<float> out(t * n);
    RunExl3Linear(g, ws, mat, f.data(p + "x"), out.get(), t, FLINT_F32, FLINT_F32);
    Compare(p + "y", out.read(), f.host<float>(p + "y"), 4e-6, 8e-7);
  }
}
// Dyadic samples keep data movement and the small projection oracles exact.
// Independent seeds distinguish heads, gates, history, and adjacent token rows.
std::vector<float> Samples(size_t n, unsigned seed, float scale = 1.f / 16) {
  std::vector<float> v(n);
  for (auto& x : v) {
    seed = 1664525u * seed + 1013904223u;
    x = (int(seed >> 27) - 16) * scale;
  }
  return v;
}
std::vector<uint16_t> BfSamples(size_t n, unsigned seed, float scale = 1.f / 16) {
  auto src = Samples(n, seed, scale);
  std::vector<uint16_t> v(n);
  std::transform(src.begin(), src.end(), v.begin(), B);
  return v;
}
struct MmaResult {
  std::vector<uint16_t> output;
  std::vector<float> slot_projections;
};
MmaResult RunMmaTile(const ExpertProjection* table, const uint16_t* input, const int* ids,
                     const float* weights, int tokens, int tile_rows,
                     const MoeConvParams* conv = nullptr) {
  constexpr int width = 2304;
  const int rows = 8 * tokens, max_tiles = std::min(rows, rows / tile_rows + 128);
  Buffer<int> experts(rows), sources(rows), inverse(rows), tiles(max_tiles), begin(max_tiles),
      end(max_tiles), count(1);
  Buffer<uint16_t> output(tokens * width),
      rotated(size_t(flint_moe_fragment_rows(rows, 128, tile_rows)) * width);
  Buffer<float> projected(size_t(rows) * width);
  MoeGroupParams group{ids,         experts.get(), sources.get(), inverse.get(), tiles.get(),
                       begin.get(), end.get(),     count.get(),   tokens,        tile_rows};
  Check(flint_moe_mma_layout({table, tiles.get(), begin.get(), end.get(), count.get(),
                              sources.get(), input, output.get(), width, width, projected.get()},
                             table + 128, weights, rotated.get(), group, nullptr, conv));
  if (tokens == 8 && tile_rows == 4) {
    std::array<int, 128> hits{};
    for (int id : experts.read()) ++hits.at(id);
    auto jobs = tiles.read();
    jobs.resize(count.read().front());
    Require(
        std::ranges::is_sorted(jobs, {}, [&](int e) { return 2 * (hits.at(e) <= 4) + !(e & 1); }),
        "heavy MoE tiles scheduled first");
  }
  if (conv) return {};
  if (tile_rows != 4) return {output.read(), {}};  // Wide projections are already BF16.
  // Atomic grouping may scatter in a different order on each launch. Compare the
  // unrounded down projection by token-major slot before the final WHT and BF16 cast.
  auto projection = projected.read();
  auto grouped = inverse.read();
  MmaResult result{output.read(), std::vector<float>(projection.size())};
  for (int slot = 0; slot < rows; ++slot)
    std::copy_n(projection.data() + size_t(grouped[slot]) * width, width,
                result.slot_projections.data() + size_t(slot) * width);
  return result;
}

// Repeat the independent four-row golden fixture with a nonperiodic row order.
void CheckPackedMoeTiles(const ExpertProjection* table, Fixture& f) {
  constexpr int width = 2304, top_k = 8;
  const auto x = f.host<uint16_t>("moe.x"), y = f.host<uint16_t>("moe.y");
  const auto ids = f.host<int>("moe.top8_ids");
  const auto weights = f.host<float>("moe.weights");
  const int fixture_rows = f.entry("moe.x").shape.at(0);
  // The Python fixture defines an RMS over four equally weighted rows. Check
  // those four once, then require exact per-slot parity for each T=8 routing pattern.
  Require(fixture_rows == 4, "four-row MoE reference");
  auto oracle = RunMmaTile(table, f.data<uint16_t>("moe.x"), f.data<int>("moe.top8_ids"),
                           f.data<float>("moe.weights"), fixture_rows, 4);
  CompareBF("four-row compensated MoE vs golden", oracle.output, y, 0.016, 0.0003);
  constexpr int tokens = 8;
  for (auto sources : {std::array{0, 2, 2, 0, 0, 2, 0, 3}, std::array{0, 1, 2, 3, 3, 2, 1, 0}}) {
    std::vector<uint16_t> input, expected;
    std::vector<int> selected;
    std::vector<float> scales, projections;
    auto append = [](auto& dst, const auto& src, int row, int stride) {
      dst.insert(dst.end(), src.begin() + row * stride, src.begin() + (row + 1) * stride);
    };
    for (int row : sources) {
      append(input, x, row, width);
      append(selected, ids, row, top_k);
      append(scales, weights, row, top_k);
      append(expected, oracle.output, row, width);
      append(projections, oracle.slot_projections, row, width * top_k);
    }
    Buffer<uint16_t> src(input);
    Buffer<int> routes(selected);
    Buffer<float> probabilities(scales);
    auto small = RunMmaTile(table, src.get(), routes.get(), probabilities.get(), tokens, 4);
    Require(small.output == expected && small.slot_projections == projections,
            "T=8 compensated MoE output and unrounded down projections");
    Buffer<uint16_t> raw(small.output), w(BfSamples(4 * width, 40)), hidden(tokens * width),
        reference(tokens * width);
    auto history = Samples(3 * width, 41);
    Buffer<float> state(history), partial(Samples(tokens * width, 42)), trace(11 * width),
        ref_trace(11 * width);
    FusedSublayerSconvParams ref{{raw.get(), w.get(), nullptr, state.get(), nullptr, tokens, width,
                                  FLINT_BF16, FLINT_BF16, ref_trace.get()},
                                 reference.get(),
                                 partial.get(),
                                 nullptr,
                                 1};
    Check(flint_fused_sublayer_sconv(ref, nullptr));
    MoeConvParams conv{w.get(), state.get(), partial.get(), trace.get(), hidden.get()};
    RunMmaTile(table, src.get(), routes.get(), probabilities.get(), tokens, 4, &conv);
    Require(hidden.read() == reference.read() && trace.read() == ref_trace.read() &&
                state.read() == history,
            "FinishConv hidden, pre-commit history and rollback trace");
  }
  uint32_t state = 5080;
  for (int tokens : {16, 33, 256}) {
    std::vector<uint16_t> input(tokens * width), expected(tokens * width);
    std::vector<int> selected(tokens * top_k);
    std::vector<float> scales(tokens * top_k);
    for (int row = 0; row < tokens; ++row) {
      state = 1664525u * state + 1013904223u;
      const int source = (state >> 16) % fixture_rows;
      std::copy_n(x.data() + source * width, width, input.data() + row * width);
      std::copy_n(y.data() + source * width, width, expected.data() + row * width);
      std::copy_n(ids.data() + source * top_k, top_k, selected.data() + row * top_k);
      std::copy_n(weights.data() + source * top_k, top_k, scales.data() + row * top_k);
    }
    Buffer<uint16_t> src(input);
    Buffer<int> routes(selected);
    Buffer<float> probabilities(scales);
    auto run = [&](int tile_rows) {
      return RunMmaTile(table, src.get(), routes.get(), probabilities.get(), tokens, tile_rows);
    };
    auto small = run(4);
    CompareBF("packed decode MMA vs golden t=" + std::to_string(tokens), small.output, expected,
              0.016, 0.0003);
    const int tile_rows = flint_moe_mma_tile_rows(tokens);
    if (tokens <= 32) {
      Require(tile_rows == 4, "narrow MoE uses compensated projection");
      continue;
    }
    // Segment-long FP16 accumulation reaches 0.0099 RMS on the routed fixture.
    auto large = run(tile_rows);
    CompareBF("packed prefill MMA vs golden t=" + std::to_string(tokens), large.output, expected,
              0.13, 0.0105);
    CompareBF("packed prefill vs decode MMA t=" + std::to_string(tokens), large.output,
              small.output, 0.13, 0.0105);
  }
}

// Check the unrounded SIMT partials using the same weights in physical K-major order.
void DenseLayoutParity(const Exl3MatrixView& mat) {
  int k = mat.k, n = mat.n, groups = k / 768, nt = n / 16;
  std::vector<uint32_t> packed(size_t(k / 16) * nt * 48), raw(packed.size());
  Check(cudaMemcpy(packed.data(), mat.trellis, packed.size() * sizeof(uint32_t),
                   cudaMemcpyDeviceToHost));
  for (int kt = 0; kt < k / 16; ++kt) {
    int segment = kt / (4 * groups), group = kt / 4 % groups;
    for (int col = 0; col < nt; ++col)
      for (int word = 0; word < 48; ++word)
        raw[(kt * nt + col) * 48 + word] =
            packed[(((segment * nt + col) * groups + group) * 48 + word) * 4 + kt % 4];
  }
  Buffer<uint32_t> unpacked(raw);
  std::vector<float> x(20 * k);
  for (size_t i = 0; i < x.size(); ++i) x[i] = float(int(i % 127) - 63) / 64;
  Buffer<float> input(x);
  for (int t : {1, 8, 20}) {
    int splits = flint_exl3_dense_splits(t, k);
    Buffer<float> out(t * splits * n);
    for (bool match : {false, true}) {
      DenseExl3Params p{mat.trellis, input.get(), out.get(), t, k, n, 12, splits, match, 1};
      Check(flint_exl3_dense_matmul(p, nullptr));
      auto a = out.read();
      p.trellis = reinterpret_cast<const short*>(unpacked.get());
      p.trellis_segmented = 0;
      Check(flint_exl3_dense_matmul(p, nullptr));
      auto b = out.read();
      Require(!std::memcmp(a.data(), b.data(), a.size() * sizeof(float)),
              "segmented SIMT partials");
    }
  }
}

// Run the separate finishes and the recorded T=8 fusions on identical partials and history.
void CheckDenseQkvFinish(DenseMmaParams p, const LayerWeightsView& layer) {
  constexpr int t = 8, c = 1024;
  Buffer<uint16_t> isolated(t * 8192), kv(2 * t * c), delta(BfSamples(2 * t * 32, 51)),
      taps(BfSamples(2 * 4 * c, 53));
  Buffer<float> state(Samples(2 * 3 * c, 52)), trace(2 * (3 + t) * c);
  const auto history = state.read();
  Buffer<int> pos(std::vector<int>{18432});
  for (bool full : {false, true}) {
    auto run = [&](bool fused) {
      auto dst = isolated.get();
      for (int j = 0; j < 4; ++j) {
        p.matrix[j].output = dst;
        dst += t * ((j == 0 || j == 3) ? 3072 : c);
      }
      FusedQkvPrepParams prep{.q = p.matrix[0].output,
                              .q_scale = layer.q_l2_clip_scale,
                              .pos_offset = 3,
                              .full = full,
                              .d_pos = pos.get()};
      for (int j = 0; j < 2; ++j)
        prep.kv[j] = {p.matrix[j + 1].output,
                      taps.get() + j * 4 * c,
                      delta.get() + j * t * 32,
                      state.get() + j * 3 * c,
                      kv.get() + j * t * c,
                      t,
                      c,
                      FLINT_BF16,
                      FLINT_BF16,
                      trace.get() + j * (3 + t) * c};
      Check(cudaMemset(isolated.get(), 0xff, t * 8192 * 2));
      Check(cudaMemset(kv.get(), 0xff, 2 * t * c * 2));
      Check(cudaMemset(trace.get(), 0xff, 2 * (3 + t) * c * sizeof(float)));
      Check(flint_dense_qkvg(p, nullptr, fused ? &prep : nullptr));
      if (!fused) Check(flint_fused_qkv_prep(prep, nullptr));
      auto qg = isolated.read();
      qg.erase(qg.begin() + t * 3072, qg.begin() + t * (3072 + 2 * c));
      return std::tuple{qg, kv.read(), trace.read()};
    };
    auto reference = run(false);
    Require(run(true) == reference && state.read() == history,
            "DenseFinishQkv Q/K/V/gate and trace");
  }
}

void CheckDenseOutputFinish(DenseMmaParams p, const LayerWeightsView& layer) {
  constexpr int t = 8, h = 2304, splits = 16, queries = t * 24;
  auto parts = Samples(splits * queries * FLINT_ATTENTION_PARTIAL, 44);
  for (int j = 0; j < splits * queries; ++j) {
    auto* part = parts.data() + j * FLINT_ATTENTION_PARTIAL;
    part[1] = j < 2 * queries ? 2.f : 0.f;
    if (!part[1]) {
      part[0] = -INFINITY;
      std::fill_n(part + 2, 128, std::numeric_limits<float>::quiet_NaN());
    }
  }
  Buffer<float> scores(parts), state(Samples(3 * h, 45)), trace(11 * h), partial(t * h);
  Buffer<uint16_t> combined(t * 3072), hidden(BfSamples(t * h, 46)), saved(t * h);
  AttentionParams attn{.y = combined.get(), .scores = scores.get(), .tokens = t};
  p.matrix[0].input = combined.get();
  for (bool boundary : {false, true}) {
    auto run = [&](bool fused) {
      DenseAttentionInput dst{};
      if (fused) dst = {p.gate, p.matrix[0].suh, p.fragments};
      Check(flint_swa_verify_combine(attn, splits, dst, nullptr));
      FusedSublayerSconvParams conv{{p.matrix[0].output, layer.attn_sconv, nullptr, state.get(),
                                     nullptr, t, h, FLINT_BF16, FLINT_BF16, trace.get()},
                                    hidden.get(),
                                    partial.get(),
                                    boundary ? saved.get() : nullptr,
                                    0};
      Check(flint_dense_output(p, nullptr, fused ? &conv : nullptr, fused));
      if (!fused) Check(flint_fused_sublayer_sconv(conv, nullptr));
      return std::tuple{partial.read(), trace.read(),
                        boundary ? saved.read() : std::vector<uint16_t>{}};
    };
    auto reference = run(false);
    Check(cudaMemset(partial.get(), 0xff, t * h * 4));
    Check(cudaMemset(trace.get(), 0xff, 11 * h * 4));
    saved.zero();
    // Reference fragments occupy the same scratch. Force every fused lane to write its pair.
    Check(cudaMemset(p.fragments, 0xff, t * 2 * 3072 * sizeof(uint16_t)));
    Require(run(true) == reference, "Combine/DensePrepare, DenseFinishConv and block carry");
  }
}

void DenseMmaGolden(const LayerWeightsView& layer, const Gemm& g, ScratchArenaView ws) {
  DenseLayoutParity(layer.q_proj);
  DenseLayoutParity(layer.o_proj);
  const Exl3MatrixView* matrices[]{&layer.q_proj, &layer.k_proj, &layer.v_proj, &layer.o_gate_proj};
  DenseMmaParams empty{};
  Require(flint_dense_qkvg(empty, nullptr) == cudaErrorInvalidValue &&
              flint_dense_output(empty, nullptr) == cudaErrorInvalidValue,
          "empty dense MMA");
  for (int t : {1, 8, 20, 40}) {
    std::vector<uint16_t> values(t * (3 * 2304 + 3072));
    uint32_t state = 5080;
    for (auto& x : values) {
      state = 1664525u * state + 1013904223u;
      x = B(float(int(state >> 24) - 128) / 128);
    }
    Buffer<uint16_t> inputs(values), outputs(t * 8192), gated(t * 3072), projected(t * 2304);
    Buffer<uint16_t> fragments(t * 2 * 4 * 2304);
    Buffer<float> partials(t * std::max(8192 * flint_dense_mma_splits(t, 2304),
                                        2304 * flint_dense_mma_splits(t, 3072)));
    DenseMmaParams p{.fragments = fragments.get(), .partials = partials.get(), .rows = t};
    auto check = [&](const Exl3MatrixView& m, const DenseProjection& projection,
                     const void* input) {
      Buffer<uint16_t> ref(t * m.n);
      RunExl3Linear(g, ws, m, input, ref.get(), t);
      auto expected = ref.read();
      std::vector<uint16_t> actual(expected.size());
      Check(
          cudaMemcpy(actual.data(), projection.output, actual.size() * 2, cudaMemcpyDeviceToHost));
      double peak = 0, energy = 0;
      for (auto bits : expected) {
        double x = BFloat(bits);
        peak = std::max(peak, std::abs(x));
        energy += x * x;
      }
      const double max_scale = t > 32 ? 0.016 : 0.008;
      const double rms_scale = t > 32 ? 0.002 : 0.0003;
      CompareBF("dense MMA t=" + std::to_string(t) + " n=" + std::to_string(m.n), actual, expected,
                max_scale * peak, rms_scale * std::sqrt(energy / expected.size()));
    };
    size_t offset = 0;
    for (int i = 0; i < 4; ++i) {
      auto& m = *matrices[i];
      p.matrix[i] = {m.trellis, m.suh, m.svh, inputs.get() + (i % 3) * t * 2304,
                     outputs.get() + offset};
      offset += t * m.n;
    }
    Check(flint_dense_qkvg(p, nullptr));
    for (int i = 0; i < 4; ++i) check(*matrices[i], p.matrix[i], p.matrix[i].input);
    if (t == 8) CheckDenseQkvFinish(p, layer);
    const auto& o = layer.o_proj;
    auto input = inputs.get() + 3 * t * 2304;
    p.matrix[0] = {o.trellis, o.suh, o.svh, input, projected.get()};
    Check(flint_dense_output(p, nullptr));
    check(o, p.matrix[0], input);
    p.gate = p.matrix[3].output;
    Check(flint_gated_mul_sigmoid({input, p.gate, gated.get(), t * 3072}, nullptr));
    Check(flint_dense_output(p, nullptr));
    check(o, p.matrix[0], gated.get());
    if (t == 8) CheckDenseOutputFinish(p, layer);
  }
}

void Golden(const char* dir, const char* file, const Gemm& g) {
  Fixture f{SafetensorsFile::Open(file), {}};
  auto model = WeightsArena::Load(dir);
  const auto& m = model.view();
  auto kv = KvStateArena::Allocate(m.config, 16);
  kv.Reset();
  auto ws = ScratchArena::Allocate();
  auto plan = BuildVisitPlan(m.config);
  // The first historical block is the reference's post-embedding RMS output.
  auto prompt = f.host<int>("input_ids");
  Buffer<uint16_t> embed(prompt.size() * 2304);
  Check(flint_embed_rmsnorm(
      {m.embed_weight, m.embed_norm_weight, embed.get(), f.data<int>("input_ids"),
       static_cast<int>(prompt.size()), 2304, FLINT_BF16, FLINT_BF16},
      g.stream()));
  CompareBF(f, "block_residual.layer_1.block", embed, 0, 0);
  Exl(f, g, ws.view());
  if (m.layers[0].q_proj.trellis_segmented) DenseMmaGolden(m.layers[0], g, ws.view());
  for (int layer : {0, 5}) {
    const auto& l = m.layers[layer];
    bool full = layer == 5;
    Buffer<float> state(3 * 1024);
    state.zero();
    std::vector<float> history(3 * 1024);
    int pos = 0;
    for (std::string phase : {"prefill", "decode_0", "decode_1"}) {
      std::string p = (full ? "dynamic_sconv." : "static_sconv.") + phase + ".";
      int t = f.entry(p + "x").shape.at(0);
      auto ids = phase == "prefill" ? prompt : f.host<int>(phase + ".input_ids");
      Require(ids.size() == size_t(t), "conv phase length");
      for (int id : ids)
        Require(id >= 0 && unsigned(id) < m.config.unpadded_vocab_size, "invalid trace token");
      Buffer<uint16_t> out(t * 1024), delta(t * 32);
      ConvParams conv{f.data(p + "x"),
                      full ? l.k_static_w : l.k_sconv,
                      delta.get(),
                      state.get(),
                      out.get(),
                      t,
                      1024,
                      FLINT_BF16,
                      FLINT_BF16};
      if (full) {
        RunParityRowMatmul(g, ws.view(), f.data(p + "condition"), l.k_weight_proj, delta.get(), t,
                           32, 2304, FLINT_BF16, FLINT_BF16, true);
        Check(flint_dynamic_sconv(conv, nullptr));
      } else
        Check(flint_static_sconv(conv, nullptr));
      CompareBF(f, p + "y", out, full ? 0.25 : 0, full ? 0.015 : 0);
      auto x = f.host<uint16_t>(p + "x");
      for (int row = 0; row < t; ++row)
        for (int c = 0; c < 1024; ++c) {
          history[c] = history[1024 + c];
          history[1024 + c] = history[2048 + c];
          history[2048 + c] = BFloat(x[row * 1024 + c]);
        }
      Require(state.read() == history, p + "state update");

      if (phase != "decode_1") {
        p = (full ? "full_attention." : "sliding_attention.") + phase + ".";
        Buffer<uint16_t> y(t * 2304);
        AttentionBatch batch{f.data(p + "q"), f.data(p + "k"), f.data(p + "v"), y.get(), t, pos,
                             plan[layer]};
        (full ? RunFullAttention : RunSlidingAttention)(g, ws.view(), l, kv.view(), batch);
        CompareBF(f, p + "y", y, full ? 0.008 : 0.004, full ? 0.0014 : 0.0007,
                  full ? 0.99995 : 0.99999);
      }
      pos += t;
    }
  }
  int t = f.entry("moe.x").shape.at(0);
  Buffer<uint16_t> y(t * 2304);
  Buffer<float> logits(t * 128), weights(t * 8);
  Buffer<int> ids(t * 8);
  RunSparseMoeBlock(g, ws.view(), m.layers[0], f.data("moe.x"), y.get(), t,
                    reinterpret_cast<const ExpertProjection*>(m.expert_table), logits.get(),
                    ids.get(), weights.get());
  Compare("moe.router_logits", logits.read(), f.host<float>("moe.router_logits"), 1.7e-5, 9e-6);
  auto ref_ids = f.host<int>("moe.top8_ids"), actual_ids = ids.read();
  Require(actual_ids == ref_ids, "moe.top8_ids slot mismatch");
  std::cout << "moe.top8_ids exact " << ref_ids.size() << "\n";
  Compare("moe.weights", weights.read(), f.host<float>("moe.weights"), 8e-6, 2.5e-6);
  CompareBF(f, "moe.y", y, 0.016, 0.0003);
  if (m.layers[0].gate_up_proj[0].trellis_segmented) {
    CheckPackedMoeTiles(reinterpret_cast<const ExpertProjection*>(m.expert_table), f);
    Buffer<float> expected(128), parts(9 * 128), actual(128);
    for (int row = 0; row < t; ++row) {
      const auto* x = f.data<uint16_t>("moe.x") + row * 2304;
      const auto& layer = m.layers[0];
      g.Multiply(x, layer.router_weight, expected.get(), 1, 128, 2304, FLINT_BF16, FLINT_F32, true);
      Check(flint_moe_small_router(x, layer.router_weight, parts.get(),
                                   {nullptr, layer.router_bias, ids.get(), weights.get(), 1},
                                   actual.get(), nullptr));
      Require(actual.read() == expected.read(), "singleton router disagrees with FP32 GEMV");
    }
  }
  for (int layer : {1, 5, 6}) {
    std::string p = layer == 6 ? "message_residual.layer_6_pass_1."
                               : "block_residual.layer_" + std::to_string(layer) + ".";
    int queries = layer == 1 ? 1 : layer == 5 ? 3 : 4;
    Buffer<float> out(t * queries * 2304), merged(4 * 2304);
    const float* q = m.layers[layer].attn_query;
    if (layer == 6) {
      Check(flint_merge_cross_pass_queries(
          {m.cross_pass_queries, m.cross_pass_kv_queries, merged.get(), 0, 2304}, nullptr));
      q = merged.get();
    }
    std::vector<float> qhost(queries * 2304);
    Check(cudaMemcpy(qhost.data(), q, qhost.size() * 4, cudaMemcpyDeviceToHost));
    Require(qhost == f.host<float>(p + "query"), p + "query order");
    RunBlockResidual(g, ws.view(),
                     {f.data(p + "block"), f.data(p + "partial"), q, out.get(), 1, t, 2304, queries,
                      FLINT_BF16, FLINT_BF16});
    Compare(p + "y", out.read(), f.host<float>(p + "y"), 1e-5, 1.2e-7);
  }
  int j = 0;
  for (std::string name : {"attn", "k", "v", "mlp"}) {
    std::string p = "message_gate." + name + ".";
    Buffer<float> out(t * 2304);
    RunMessageGate(g, ws.view(), m.layers[6].controllers[j++], f.data<float>(p + "x"),
                   f.data<float>(p + "message"), out.get(), t);
    Compare(p + "y", out.read(), f.host<float>(p + "y"), 0.2, 0.0025);
  }
}

size_t FreeBytes() {
  Check(cudaDeviceSynchronize());
  size_t free, total;
  Check(cudaMemGetInfo(&free, &total));
  return free;
}

void SyntheticExl() {
  for (int k2 : {6, 7, 12}) {
    std::vector<uint32_t> words(4 * k2);
    uint32_t seed = 5080;
    for (auto& w : words) {
      seed = 1664525u * seed + 1013904223u;
      w = seed;
    }
    Buffer<uint32_t> packed(words);
    Buffer<uint16_t> inner(256);
    Check(flint_exl3_decode_inner_f16(
        {reinterpret_cast<const short*>(packed.get()), inner.get(), 16, 16, k2}, nullptr));
    auto values = inner.read();
    for (int p = 0; p < 256; ++p) {
      uint32_t state = 0;
      for (int bit = (p + 1) * k2 / 2 - 16; bit < (p + 1) * k2 / 2; ++bit) {
        int index = (bit + 128 * k2) % (128 * k2);
        state = (state << 1) | ((words[index / 32] >> (31 - index % 32)) & 1);
      }
      uint32_t product = state * 0x83dcd12du;
      int sum = 1024;
      for (int j = 0; j < 4; ++j) sum += (product >> (8 * j)) & 255;
      float value =
          sum * __half2float(__ushort_as_half(0x1eee)) + __half2float(__ushort_as_half(0xc931));
      int lane = p / 8, j = p % 8, r = 2 * (lane % 4) + (j & 1) + 8 * ((j >> 1) & 1),
          c = lane / 4 + 8 * (j / 4);
      Require(values[r * 16 + c] == __half_as_ushort(__float2half(value)), "circular decoder");
    }
  }
  std::vector<float> x(256);
  x[17] = 2;
  x[128 + 65] = -3;
  std::vector<uint16_t> scales(256);
  for (int i = 0; i < 256; ++i) scales[i] = __half_as_ushort(__float2half(float(1 + i % 3)));
  Buffer<float> input(x), rot(256), result(256);
  Buffer<uint16_t> scale(scales);
  Check(flint_wht128_scale_in({input.get(), scale.get(), rot.get(), 1, 256, FLINT_F32, FLINT_F32},
                              nullptr));
  auto y = rot.read();
  for (int i = 0; i < 256; ++i) {
    int j = i < 128 ? 17 : 65;
    float v = i < 128 ? 6 : -6;
    float ref = v * (std::popcount(unsigned(i & j)) % 2 ? -1 : 1) / sqrtf(128);
    Require(fabsf(y[i] - ref) < 1e-6, "WHT signs and scale");
  }
  Check(flint_wht128_scale_out({rot.get(), scale.get(), result.get(), 1, 256, FLINT_F32, FLINT_F32},
                               nullptr));
  y = result.read();
  for (int i = 0; i < 256; ++i)
    Require(fabsf(y[i] - x[i] * (1 + i % 3) * (1 + i % 3)) < 5e-5, "WHT output scale");
}
void SyntheticNorm() {
  std::vector<uint16_t> host{B(3), B(4), B(5), B(-12)}, scale{B(2), B(0.5)};
  Buffer<uint16_t> x(host), w(scale), out(4);
  Buffer<int> ids(std::vector<int>{1, 0});
  Check(flint_embed_rmsnorm({x.get(), w.get(), out.get(), ids.get(), 2, 2, FLINT_BF16, FLINT_BF16},
                            nullptr));
  auto y = out.read();
  for (int i = 0; i < 4; ++i) {
    int j = (i + 2) % 4;
    float v = BFloat(host[j]);
    float ss = i < 2 ? 84.5f : 12.5f;
    Require(y[i] == B(v / sqrtf(ss + 1e-6f) * BFloat(scale[i % 2])), "embedding RMS");
  }
  Buffer<float> f(std::vector<float>{3, 4}), z(2);
  Check(flint_rmsnorm({f.get(), w.get(), z.get(), nullptr, 1, 2, FLINT_F32, FLINT_F32}, nullptr));
  auto v = z.read();
  Require(fabsf(v[0] - 6 / sqrtf(12.5f + 1e-6f)) < 1e-6 &&
              fabsf(v[1] - 2 / sqrtf(12.5f + 1e-6f)) < 1e-6,
          "weighted RMS");
  Check(flint_unweighted_rmsnorm({f.get(), nullptr, z.get(), nullptr, 1, 2, FLINT_F32, FLINT_F32},
                                 nullptr));
  Require(fabsf(z.read()[1] - 4 / sqrtf(12.5f + 1e-6f)) < 1e-6, "unweighted RMS");
}
void ConvTraceCommitTest() {
  constexpr int planes = 3, tokens = 8;
  for (int channels : {257, 1024}) {
    std::vector<float> samples(planes * (3 + tokens) * channels);
    std::iota(samples.begin(), samples.end(), 0.f);
    Buffer<float> trace(samples), state(planes * 3 * channels);
    for (int accepted = 0; accepted <= tokens; ++accepted) {
      Check(flint_sconv_commit_trace(trace.get(), state.get(), planes, channels, tokens, accepted,
                                     nullptr));
      auto actual = state.read();
      for (int p = 0; p < planes; ++p) {
        auto first = samples.begin() + (p * (3 + tokens) + accepted) * channels;
        Require(std::equal(first, first + 3 * channels, actual.begin() + p * 3 * channels),
                "conv trace commit");
      }
    }
  }
}
void SyntheticConv() {
  for (bool dynamic : {false, true}) {
    int c = dynamic ? 1024 : 2304;
    std::vector<float> x(6 * c);
    for (int i = 0; i < 6 * c; ++i) x[i] = float(i / c + 1) * (1 + i % 7);
    std::vector<uint16_t> weights(c * 4), delta(6 * 32);
    for (int i = 0; i < c; ++i)
      for (int lag = 0; lag < 4; ++lag)
        weights[dynamic ? lag * c + i : 4 * i + 3 - lag] = B((lag - 1) * (1 + i % 3));
    for (int i = 0; i < 6 * 32; ++i) delta[i] = B(float(i % 13 - 6) * 0.25f);
    Buffer<float> input(x), out(6 * c), state(c * 3);
    state.zero();
    Buffer<uint16_t> w(weights), d(delta);
    int pos = 0;
    for (int t : {4, 1, 1}) {
      ConvParams p{input.get() + pos * c,
                   w.get(),
                   d.get() + pos * 32,
                   state.get(),
                   out.get() + pos * c,
                   t,
                   c,
                   FLINT_F32,
                   FLINT_F32};
      Check((dynamic ? flint_dynamic_sconv : flint_static_sconv)(p, nullptr));
      pos += t;
      auto history = state.read();
      for (int i = 0; i < c; ++i)
        for (int j = 0; j < 3; ++j)
          Require(history[j * c + i] == x[(pos - 3 + j) * c + i], "conv history");
    }
    auto y = out.read();
    for (int t = 0; t < 6; ++t)
      for (int i = 0; i < c; ++i) {
        float sum = x[t * c + i];
        for (int lag = 0; lag <= std::min(t, 3); ++lag) {
          float coeff = (lag - 1) * (1 + i % 3);
          if (dynamic) coeff += BFloat(delta[(t * 8 + i / 128) * 4 + lag]);
          sum += coeff * x[(t - lag) * c + i];
        }
        Require(fabsf(y[t * c + i] - sum / (dynamic ? 3.f : sqrtf(5.f))) < 2e-5, "conv output");
      }
  }
}

// Uniform scores give an exact reference for causal rows across a ring wrap.
// The sink has unit mass; old slots and each uncommitted new row have distinct values.
void VerifySlidingWindow(int rows) {
  constexpr int window = 1024, base = 2 * window - 3;
  std::vector<uint16_t> history(window * 1024), fresh(rows * 1024);
  for (int t = 0; t < window; ++t)
    for (int c = 0; c < 1024; ++c)
      history[((base + t) % window) * 1024 + c] = B(t < rows ? 128 : c / 128);
  for (int t = 0; t < rows; ++t)
    for (int c = 0; c < 1024; ++c) fresh[t * 1024 + c] = B(16 * (t + 1));
  Buffer<uint16_t> ck(window * 1024), cv(history), k(rows * 1024), v(fresh);
  Buffer<uint16_t> q(rows * 3072), bias(rows * 24 * 1024), sink(rows * 24), out(rows * 3072);
  int splits = flint_target_attention_splits(window, rows, 1, 0);
  Require(splits == (rows <= 8 ? flint_attention_splits(window) : 1), "SWA split count");
  Buffer<float> partials(splits * rows * 24 * FLINT_ATTENTION_PARTIAL);
  ck.zero();
  k.zero();
  q.zero();
  bias.zero();
  sink.zero();
  Check(flint_attention_forward(
      {q.get(), ck.get(), cv.get(), bias.get(), sink.get(), out.get(),
       splits == 1 ? nullptr : partials.get(), rows, base, window, 1, nullptr, k.get(), v.get()},
      nullptr));
  auto result = out.read();
  for (int row = 0; row < rows; ++row)
    for (int h = 0; h < 24; ++h) {
      int sum = (window - rows) * (h / 3) + (rows - row - 1) * 128 + 8 * (row + 1) * (row + 2);
      auto ref = B(float(sum) / (window + 1));
      for (int c = 0; c < 128; ++c)
        Require(result[(row * 24 + h) * 128 + c] == ref, "verify SWA ring, mask or sink");
    }
  if (rows == 8) {
    // Only the first split has fresh keys. Poison unused numerators so a
    // stale read in Combine cannot silently produce the right output.
    Check(cudaMemset(partials.get(), 0xff,
                     size_t(splits) * rows * 24 * FLINT_ATTENTION_PARTIAL * sizeof(float)));
    AttentionParams p{q.get(),   ck.get(),       cv.get(), bias.get(), sink.get(),
                      out.get(), partials.get(), rows,     0,          window,
                      1,         nullptr,        k.get(),  v.get()};
    Check(flint_swa_verify_partials(p, splits, nullptr));
    Check(flint_swa_verify_combine(p, splits, {}, nullptr));
    auto parts = partials.read();
    for (int split = 1; split < splits; ++split)
      for (int query = 0; query < rows * 24; ++query) {
        auto i = (split * rows * 24 + query) * FLINT_ATTENTION_PARTIAL;
        Require(parts[i] == -INFINITY && parts[i + 1] == 0.f && std::isnan(parts[i + 2]),
                "empty target SWA split");
      }
    auto values = out.read();
    for (int r = 0; r < rows; ++r)
      for (int c = 0; c < 3072; ++c)
        Require(values[r * 3072 + c] == B(8.f * (r + 1)), "fresh-only target SWA with unit sink");
  }
}

void SyntheticAttention() {
  for (int dim : {16, 128}) {
    int n = dim * 24;
    Buffer<uint16_t> input(std::vector<uint16_t>(n, B(5))), scale(std::vector<uint16_t>(n, B(2))),
        out(n);
    for (int full : {0, 1}) {
      Check((dim == 16 ? flint_rel_norm_clip : flint_q_norm_clip)(
          {input.get(), scale.get(), out.get(), 1, 16383, full}, nullptr));
      float clipped =
          BFloat(B(10.f * (dim == 16 ? 8.f : 22.627417f) / (10.f * sqrtf(float(dim)) + 1e-6f)));
      auto got = out.read();
      for (auto y : got)
        Require(y == B(clipped * (full ? 1.f + 0.1f * logf(2.f) : 1.f)), "clip and logscale");
    }
    if (dim == 128) {
      Check(flint_k_l2_clip({input.get(), nullptr, out.get(), 1, 0, 0}, nullptr));
      Require(out.read()[0] == B(2.f), "key clip");
    }
  }
  // The oldest Full key is outside the relative-bias extent. SWA overwrites
  // its slot at 1024. A large distinctive value makes either mask error visible.
  for (int sliding : {0, 1}) {
    int cap = sliding ? 1024 : 1025;
    std::vector<uint16_t> values(1025 * 1024), keys(values.size(), 0);
    for (int t = 0; t < 1025; ++t)
      for (int h = 0; h < 8; ++h) {
        keys[t * 1024 + h * 128] = B(t == 0 ? 8.f : 0.f);
        for (int c = 0; c < 128; ++c)
          values[t * 1024 + h * 128 + c] = B(t == 0 ? 4096.f : t >= 1023 ? 64.f : float(h));
      }
    Buffer<uint16_t> k(keys), v(values), ck(cap * 1024), cv(cap * 1024);
    std::vector<uint16_t> q(3072, 0), rel(24 * 1024, 0);
    for (int h = 0; h < 24; ++h) {
      q[h * 128] = B(2);
      rel[h * 1024] = B(2);
      rel[h * 1024 + 1023] = B(-1);
    }
    Buffer<uint16_t> query(q), bias(rel), sink(std::vector<uint16_t>(24, B(6))), out(3072);
    Buffer<float> scores(cap * 24);
    Check(flint_kv_cache_write({k.get(), v.get(), ck.get(), cv.get(), 1023, 0, cap, sliding},
                               nullptr));
    // Batched prefill must ignore already-written future rows.
    Buffer<uint16_t> two_q(2 * 3072), two_rel(2 * 24 * 1024), two_sink(2 * 24), two_out(2 * 3072);
    two_q.zero();
    two_rel.zero();
    two_sink.zero();
    Buffer<float> two_scores(2 * 24 * cap);
    Check(flint_attention_forward({two_q.get(), ck.get(), cv.get(), two_rel.get(), two_sink.get(),
                                   two_out.get(), two_scores.get(), 2, 0, cap, sliding},
                                  nullptr));
    auto prefill = two_out.read();
    for (int i = 0; i < 3072; ++i) {
      int kv_head = i / (3 * 128);
      Require(prefill[i] == B(2048.f) &&
                  prefill[3072 + i] == B(BFloat(B(1.f / 3)) * (4096.f + kv_head)),
              "batched causal attention");
    }
    for (int pos : {1023, 1024}) {
      Check(flint_kv_cache_write(
          {k.get() + pos * 1024, v.get() + pos * 1024, ck.get(), cv.get(), 1, pos, cap, sliding},
          nullptr));
      Check(flint_attention_forward({query.get(), ck.get(), cv.get(), bias.get(), sink.get(),
                                     out.get(), scores.get(), 1, pos, cap, sliding},
                                    nullptr));
      auto actual = out.read();
      int begin = sliding ? std::max(0, pos - 1023) : 0;
      for (int h = 0; h < 24; ++h) {
        std::vector<float> prob;
        float den = expf(6.f);
        for (int j = begin; j <= pos; ++j) {
          int d = pos - j;
          float dot = j == 0 ? BFloat(B(16.f / sqrtf(128.f))) : 0.f;
          float z = BFloat(B(dot + (d == 0 ? 2.f : d == 1023 ? -1.f : 0.f)));
          prob.push_back(expf(z));
          den += prob.back();
        }
        float ref = 0;
        for (int j = begin; j <= pos; ++j)
          ref += BFloat(B(prob[j - begin] / den)) * BFloat(values[j * 1024 + (h / 3) * 128]);
        for (int c = 0; c < 128; ++c)
          Require(actual[h * 128 + c] == B(ref), "cache wrap, GQA, distance or sink");
      }
    }
  }
  Buffer<uint16_t> in(std::vector<uint16_t>{B(2), B(3)}), gate(std::vector<uint16_t>{B(-1), B(2)}),
      out(2);
  Check(flint_gated_mul_sigmoid({in.get(), gate.get(), out.get(), 2}, nullptr));
  Require(out.read() == std::vector<uint16_t>{B(2 / (1 + expf(1))), B(3 / (1 + expf(-2)))},
          "attention gate");
}
void SyntheticGrouping() {
  constexpr int tokens = 35, rows = tokens * 8;
  int tile_rows = flint_exl3_grouped_gemm_tile_rows();
  std::vector<int> ids(rows), counts(128);
  for (int s = 0; s < rows; ++s) {
    ids[s] = (17 * (s % 8) + (s / 8 < tile_rows ? 0 : 1)) % 128;
    ++counts[ids[s]];
  }
  int max_tiles = std::min(rows, rows / tile_rows + 128);
  Buffer<int> input(ids), experts(rows), token(rows), inverse(rows), tile(max_tiles),
      begin(max_tiles), end(max_tiles), num(1);
  Check(flint_moe_group_tokens({input.get(), experts.get(), token.get(), inverse.get(), tile.get(),
                                begin.get(), end.get(), num.get(), tokens, tile_rows},
                               nullptr));
  auto group = experts.read(), source = token.read(), map = inverse.read();
  std::vector<bool> seen(rows);
  for (int s = 0; s < rows; ++s) {
    int r = map[s];
    Require(r >= 0 && r < rows && !seen[r], "group permutation");
    seen[r] = true;
    Require(group[r] == ids[s] && source[r] == s / 8, "group slot mapping");
  }
  auto e = tile.read(), b = begin.read(), z = end.read();
  int row = 0, i = 0, active = num.read()[0];
  Require(active >= 0 && active <= max_tiles, "active tile count");
  for (int id = 0; id < 128; ++id) {
    int limit = row + counts[id];
    while (row < limit) {
      int next = std::min(row + tile_rows, limit);
      Require(i < active && e[i] == id && b[i] == row && z[i] == next, "expert tile range");
      Require(std::all_of(group.begin() + row, group.begin() + next,
                          [id](int expert) { return expert == id; }),
              "expert tile contents");
      row = next;
      ++i;
    }
  }
  Require(row == rows && i == active, "tile coverage");
}
// Compare every row-tail size to the independent shared-memory FP32 projection.
void SyntheticPrefillProjection() {
  constexpr int width = 2304, tile_rows = 16, groups = 2 * tile_rows,
                rows = tile_rows * (tile_rows + 1);
  std::vector<int> expert_ids, starts, ends;
  for (int tile = 0, start = 0; tile < groups; ++tile) {
    const int count = tile / 2 + 1;
    expert_ids.push_back(tile % 2);
    starts.push_back(start);
    start += count;
    ends.push_back(start);
  }
  Buffer<int> ids(expert_ids), begin(starts), end(ends), num_tiles(std::vector<int>{groups});
  std::vector<int16_t> bits((width / 16) * (width / 16) * 56);
  uint32_t state = 8050;
  for (auto& word : bits) {
    state = state * 1664525u + 1013904223u;
    word = static_cast<int16_t>(state >> 16);
  }
  Buffer<int16_t> weights(bits);
  Buffer<float> expected(rows * width), actual(rows * width);
  for (int k : {1152, 2304}) {
    std::vector<float> values(rows * k);
    for (auto& value : values) {
      state = state * 1664525u + 1013904223u;
      value = static_cast<int>(state >> 8) * 0x1p-24f - 0.5f;
    }
    Buffer<float> input(values);
    for (bool segmented : {false, true}) {
      Buffer<ExpertProjection> table(
          std::vector<ExpertProjection>{{weights.get(), nullptr, nullptr, 6, segmented},
                                        {weights.get(), nullptr, nullptr, 7, segmented}});
      GroupedExl3GemmParams p{
          table.get(),    ids.get(),  begin.get(), end.get(), num_tiles.get(), input.get(),
          expected.get(), groups + 1, k,           width,     tile_rows,       1};
      Check(flint_exl3_grouped_gemm(p, nullptr));
      p.projected = actual.get();
      Check(flint_exl3_moe_prefill(p, segmented, nullptr));
      const auto ref = expected.read(), got = actual.read();
      Require(!std::memcmp(ref.data(), got.data(), ref.size() * sizeof(float)),
              "prefill projection disagrees with ordered FP32 reference");
    }
  }
}
void SyntheticRouterProjection() {
  constexpr int width = 2304, experts = 128;
  // Dyadic operands give an exact FP32 dot product, including the nine partial sums.
  std::vector<uint16_t> w(experts * width);
  uint32_t state = 5080;
  auto sample = [&] {
    state = 1664525 * state + 1013904223;
    return B((static_cast<int>(state >> 27) - 16) * 0x1p-6f);
  };
  std::generate(w.begin(), w.end(), sample);
  Buffer<uint16_t> matrix(w);
  Buffer<float> bias(experts);
  bias.zero();
  for (int tokens : {1, 8, 9, 16, 17}) {
    std::vector<uint16_t> x(tokens * width);
    std::generate(x.begin(), x.end(), sample);
    std::vector<float> expected(tokens * experts);
    for (int row = 0; row < tokens; ++row)
      for (int e = 0; e < experts; ++e)
        for (int col = 0; col < width; ++col)
          expected[row * experts + e] += BFloat(x[row * width + col]) * BFloat(w[e * width + col]);
    Buffer<uint16_t> input(x);
    Buffer<float> reference(expected), logits(expected.size()), parts(9 * expected.size()),
        weights(tokens * 8), expected_weights(tokens * 8);
    Buffer<int> ids(tokens * 8), expected_ids(tokens * 8);
    Check(flint_moe_router_top8(
        {reference.get(), bias.get(), expected_ids.get(), expected_weights.get(), tokens},
        nullptr));
    Check(flint_moe_small_router(input.get(), matrix.get(), parts.get(),
                                 {nullptr, bias.get(), ids.get(), weights.get(), tokens},
                                 logits.get(), nullptr));
    Require(logits.read() == expected && ids.read() == expected_ids.read() &&
                weights.read() == expected_weights.read(),
            "tiled router disagrees with FP32 reference");
  }
}

void SyntheticMoe() {
  for (int tokens : {-1, 0}) {
    RouterParams router{};
    router.tokens = tokens;
    Require(flint_moe_small_router(nullptr, nullptr, nullptr, router, nullptr, nullptr) ==
                cudaErrorInvalidValue,
            "small router token count");
  }
  std::vector<float> logits(128, -1), bias(128, 0);
  bias[120] = 1;
  logits[2] = 1;
  Buffer<float> l(logits), b(bias), w(8);
  Buffer<int> ids(8);
  Check(flint_moe_router_top8({l.get(), b.get(), ids.get(), w.get(), 1}, nullptr));
  auto order = ids.read();
  Require(order == std::vector<int>{2, 120, 0, 1, 3, 4, 5, 6}, "router tie break");
  float total = 0;
  for (auto id : order) total += 1 / (1 + expf(-logits[id]));
  auto weights = w.read();
  for (int i = 0; i < 8; ++i)
    Require(fabsf(weights[i] - 8 / (1 + expf(-logits[order[i]])) / total) < 5e-7,
            "unbiased router weight");
  std::vector<uint16_t> gu{B(-7), B(8), B(40), B(-30)};
  Buffer<uint16_t> input(gu), act(2);
  Check(flint_softcapped_swiglu({input.get(), act.get(), 1, 2}, nullptr));
  auto result = act.read();
  for (int i = 0; i < 2; ++i) {
    float g = BFloat(gu[i]), u = BFloat(gu[i + 2]);
    Require(result[i] == B(4 * tanhf(g / 4) / (1 + expf(-g)) * 25 * tanhf(u / 25)),
            "raw-gate sigmoid");
  }
  std::vector<uint16_t> ys(16);
  for (int i = 0; i < 16; ++i) ys[i] = B(float(i - 7));
  Buffer<uint16_t> experts(ys);
  Check(flint_moe_weighted_accum({experts.get(), w.get(), act.get(), 1, 2, ids.get(), nullptr},
                                 nullptr));
  result = act.read();
  for (int c = 0; c < 2; ++c) {
    float sum = 0;
    for (int i = 0; i < 8; ++i) sum += weights[i] * BFloat(ys[2 * i + c]);
    Require(result[c] == B(sum), "MoE accumulation");
  }
}
void SyntheticLoop(const Gemm& g) {
  auto ws = ScratchArena::Allocate(4096);
  const std::vector<float> block{1, 2, 5, -3}, partial{3, 4};
  Buffer<float> blocks(block), last(partial);
  for (int qs : {1, 3, 4}) {
    std::vector<float> query(2 * qs);
    std::iota(query.begin(), query.end(), -2.f);
    Buffer<float> q(query), out(qs * 2);
    RunBlockResidual(
        g, ws.view(),
        {blocks.get(), last.get(), q.get(), out.get(), 2, 1, 2, qs, FLINT_F32, FLINT_F32});
    auto got = out.read();
    for (int j = 0; j < qs; ++j) {
      float den = 0, sum[2]{};
      for (int i = 0; i < 3; ++i) {
        auto x = i == 2 ? partial.data() : block.data() + 2 * i;
        float inv = 1 / sqrtf((x[0] * x[0] + x[1] * x[1]) / 2 + 1e-6f);
        float weight = expf((query[2 * j] * x[0] + query[2 * j + 1] * x[1]) * inv / sqrtf(2));
        den += weight;
        for (int c = 0; c < 2; ++c) sum[c] += weight * x[c] * inv;
      }
      for (int c = 0; c < 2; ++c)
        Require(fabsf(sum[c] / den - got[2 * j + c]) < 1e-6, "normalized residual states");
    }
  }
  std::vector<float> qm(24 * 2), kv(24 * 2);
  std::iota(qm.begin(), qm.end(), 0.f);
  std::iota(kv.begin(), kv.end(), 100.f);
  Buffer<float> q(qm), k(kv), merged(8);
  Check(flint_merge_cross_pass_queries({q.get(), k.get(), merged.get(), 11, 2}, nullptr));
  Require(merged.read() == std::vector<float>{44, 45, 144, 145, 146, 147, 46, 47},
          "merge query order");
  Buffer<uint16_t> prep(4);
  Check(flint_message_gate_prep({blocks.get(), last.get(), prep.get(), 1, 2}, nullptr));
  Require(prep.read() ==
              std::vector<uint16_t>{B(1 / sqrtf(2.5f + 1e-6f)), B(2 / sqrtf(2.5f + 1e-6f)),
                                    B(3 / sqrtf(12.5f + 1e-6f)), B(4 / sqrtf(12.5f + 1e-6f))},
          "message gate normalization");
  Buffer<float> out(2);
  Check(flint_message_gate_mix(
      {blocks.get(), last.get(), blocks.get() + 2, last.get(), out.get(), 2}, nullptr));
  auto got = out.read();
  for (int i = 0; i < 2; ++i)
    Require(fabsf(got[i] -
                  ((1 - tanhf(block[2 + i])) * block[i] + tanhf(partial[i]) * partial[i])) < 1e-6,
            "message mix");
}
Buffer<ExpertProjection> UploadSyntheticExperts(const LayerWeightsView& layer) {
  std::vector<ExpertProjection> table;
  for (auto projection : {std::span(layer.gate_up_proj), std::span(layer.down_proj)})
    for (const auto& matrix : projection)
      table.push_back(
          {matrix.trellis, matrix.suh, matrix.svh, matrix.k2, matrix.trellis_segmented});
  return Buffer<ExpertProjection>(table);
}
void SyntheticComposition(const Gemm& g) {
  auto scratch = ScratchArena::Allocate(48u << 20);
  // A zero trellis decodes to a constant inner matrix. The two Hadamard
  // transforms leave only column zero of each 128-wide output block.
  Buffer<int16_t> trellis(144 * 144 * 48);
  trellis.zero();
  const uint16_t one_sixteenth = __half_as_ushort(__float2half(0.0625f));
  Buffer<uint16_t> scale(std::vector<uint16_t>(2304, one_sixteenth));
  Exl3MatrixView gate_up{trellis.get(), scale.get(), scale.get(), 2304, 2304, 6};
  Exl3MatrixView down{trellis.get(), scale.get(), scale.get(), 1152, 2304, 6};
  LayerWeightsView layer{};
  for (int e = 0; e < 128; ++e) {
    layer.gate_up_proj[e] = gate_up;
    layer.down_proj[e] = down;
  }
  Buffer<uint16_t> router(128 * 2304);
  router.zero();
  Buffer<float> bias(128);
  bias.zero();
  layer.router_weight = router.get();
  layer.router_bias = bias.get();
  std::vector<uint16_t> x(2304);
  x[0] = B(1);
  Buffer<uint16_t> input(x), output(2304);
  auto experts = UploadSyntheticExperts(layer);
  RunSparseMoeBlock(g, scratch.view(), layer, input.get(), output.get(), 1, experts.get());
  float code = __half2float(__float2half(1024.f * __half2float(__ushort_as_half(0x1eee)) +
                                         __half2float(__ushort_as_half(0xc931))));
  float factor = code * 128 / 256;
  float gate = BFloat(B(factor));
  float act = BFloat(B(4 * tanhf(gate / 4) / (1 + expf(-gate)) * 25 * tanhf(gate / 25)));
  float expected = 8 * BFloat(B(9 * act * factor));
  auto result = output.read();
  for (int i = 0; i < 2304; ++i)
    Require(fabsf(BFloat(result[i]) - (i % 128 == 0 ? expected : 0.f)) < 1e-5f,
            "synthetic MoE projection");

  // Compare the grouped path with the original one-row cuBLAS projections.
  // Every selected expert sees every token, with distinct weights and both bitrates.
  std::vector<int16_t> codes(144 * 144 * 56 + 128 * 2);
  unsigned state = 5080;
  for (auto& word : codes) {
    state = state * 1664525u + 1013904223u;
    word = static_cast<int16_t>(state >> 16);
  }
  Buffer<int16_t> packed(codes);
  for (int e = 0; e < 128; ++e) {
    for (auto* projection : {layer.gate_up_proj, layer.down_proj}) {
      projection[e].trellis = packed.get() + 2 * e;
      projection[e].k2 = 6 + e % 2;
    }
  }
  experts = UploadSyntheticExperts(layer);
  for (int t : {5, 35}) {
    int rows = t * 8;
    std::vector<uint16_t> values(t * 2304);
    for (auto& v : values) {
      state = state * 1664525u + 1013904223u;
      v = B(float(int(state >> 24) - 128) / 128);
    }
    Buffer<uint16_t> src(values), grouped(t * 2304), ref(t * 2304), outputs(rows * 2304), gu(2304),
        activated(1152);
    Buffer<int> ids(rows);
    Buffer<float> weights(rows);
    RunSparseMoeBlock(g, scratch.view(), layer, src.get(), grouped.get(), t, experts.get(), nullptr,
                      ids.get(), weights.get());
    auto selected = ids.read();
    for (int s = 0; s < rows; ++s) {
      RunExl3Linear(g, scratch.view(), layer.gate_up_proj[selected[s]], src.get() + (s / 8) * 2304,
                    gu.get(), 1);
      Check(flint_softcapped_swiglu({gu.get(), activated.get(), 1, 1152}, g.stream()));
      RunExl3Linear(g, scratch.view(), layer.down_proj[selected[s]], activated.get(),
                    outputs.get() + s * 2304, 1);
    }
    Check(flint_moe_weighted_accum(
        {outputs.get(), weights.get(), ref.get(), t, 2304, ids.get(), nullptr}, g.stream()));
    CompareBF("grouped MoE vs scalar t=" + std::to_string(t), grouped.read(), ref.read(), 4e-5,
              2e-6, 0.999999);
  }

  // The sole active rank reads the first feature of each normalized input.
  std::vector<uint16_t> d(64 * 4608), f(2304 * 64), a(2304 * 64);
  d[0] = B(2);
  d[2304] = B(0.5f);
  for (int i = 0; i < 2304; ++i) {
    f[i * 64] = B(i % 2 ? 0.25f : -0.5f);
    a[i * 64] = B(0.5f);
  }
  Buffer<uint16_t> dw(d), fw(f), aw(a);
  Buffer<float> hidden(std::vector<float>(2304, 2)), message(std::vector<float>(2304, -1)),
      mixed(2304);
  RunMessageGate(g, scratch.view(), {dw.get(), fw.get(), aw.get()}, hidden.get(), message.get(),
                 mixed.get(), 1);
  auto y = mixed.read();
  for (int i = 0; i < 2304; ++i)
    Require(fabsf(y[i] - (2 * (1 - tanhf(1.5f * BFloat(f[i * 64]))) - tanhf(0.75f))) < 2e-6,
            "synthetic controller");
}

// Exercise a partial final query CTA, fresh-only keys, and both sides of a ring wrap.
void SlidingPrefillReference() {
  constexpr int rows = 47, cap = 1024;
  Buffer<uint16_t> ck(BfSamples(cap * 1024, 61)), cv(BfSamples(cap * 1024, 62)),
      k(BfSamples(rows * 1024, 63)), v(BfSamples(rows * 1024, 64)), q(BfSamples(rows * 3072, 65)),
      bias(BfSamples(rows * 24 * 1024, 66)), sink(BfSamples(rows * 24, 67)), out(rows * 3072);
  Buffer<float> partials(flint_attention_splits(cap) * rows * 24 * FLINT_ATTENTION_PARTIAL);
  Buffer<int> pos(std::vector<int>{2 * cap - 10});
  for (int base : {0, 2 * cap - 3}) {
    AttentionParams p{q.get(),    ck.get(),  cv.get(), bias.get(),
                      sink.get(), out.get(), nullptr,  rows,
                      0,          cap,       1,        base ? pos.get() : nullptr,
                      k.get(),    v.get(),   7,        0};
    Check(flint_attention_forward(p, nullptr));
    auto actual = out.read();
    p.position = base;
    p.d_pos = nullptr;
    p.match_batched_reductions = 1;
    p.scores = partials.get();
    Check(flint_attention_forward(p, nullptr));
    // The one-pass FP16 PV numerator is rounded once more at BF16 writeback.
    CompareBF("SWA prefill vs Flash pos=" + std::to_string(base), actual, out.read(), 0.004, 0.0004,
              0.999997);
  }
}
std::vector<float> RowInverses(const std::vector<float>& x, int width) {
  std::vector<float> inv(x.size() / width);
  for (size_t t = 0; t < inv.size(); ++t) {
    double ss = 0;
    for (int c = 0; c < width; ++c) {
      double value = x[t * width + c];
      ss += value * value;
    }
    inv[t] = 1 / std::sqrt(ss / width + 1e-6);
  }
  return inv;
}
void FastResidualTest(int t) {
  constexpr int h = 2304, nb = 7, layer = 9;
  int n = t * h;
  Buffer<uint16_t> blocks(BfSamples(nb * n, 11)), norms(BfSamples(3 * h, 12)),
      last(BfSamples(n, 13));
  Buffer<float> partial(Samples(n, 13)), qm(Samples(24 * h, 14)), kv(Samples(24 * h, 15)),
      merged(4 * h);
  Check(flint_merge_cross_pass_queries({qm.get(), kv.get(), merged.get(), layer, h}, nullptr));
  Buffer<char> scratch(std::max<size_t>(1, flint_block_residual_scratch_bytes(t)));
  for (int q : {1, 2, 3, 4}) {
    Buffer<float> ref(q * n), out(q * n), inv(q * t);
    ResidualParams r{blocks.get(),
                     partial.get(),
                     (q == 2 || q == 4) ? merged.get() : qm.get(),
                     ref.get(),
                     nb,
                     t,
                     h,
                     q,
                     FLINT_BF16,
                     FLINT_F32};
    if (q == 4) {
      r.partial = last.get();
      r.partial_type = FLINT_BF16;
      r.num_blocks = 1;
    }
    Check(flint_block_residual_fused(r, 1, nullptr));
    FastResidualParams p{.base = r,
                         .qm = qm.get(),
                         .kv = kv.get(),
                         .cross_pass_layer = layer,
                         .inv_rms_out = inv.get()};
    p.base.y = out.get();
    if (q == 2 || q == 4) p.base.query = nullptr;
    Check(flint_block_residual_fast(p, scratch.get(), nullptr));
    auto expected = ref.read();
    Compare("fast residual", out.read(), expected, 0, 0);
    Compare("residual inverse RMS", inv.read(), RowInverses(expected, h), 2e-6, 6e-7);
    if (t == 8) {
      // Four-row dispatch uses separate Stats/Apply kernels with the same reduction tree.
      constexpr int half = 4;
      Buffer<uint16_t> subset(nb * half * h);
      Buffer<float> half_y(q * half * h), half_inv(q * half);
      Buffer<char> half_work(flint_block_residual_scratch_bytes(half));
      auto actual_inv = inv.read();
      for (int first : {0, half}) {
        auto split = p;
        Check(cudaMemcpy2D(subset.get(), half * h * 2, blocks.get() + first * h, t * h * 2,
                           half * h * 2, r.num_blocks, cudaMemcpyDeviceToDevice));
        split.base.blocks = subset.get();
        split.base.partial = q == 4 ? static_cast<const void*>(last.get() + first * h)
                                    : static_cast<const void*>(partial.get() + first * h);
        split.base.tokens = half;
        split.base.y = half_y.get();
        split.inv_rms_out = half_inv.get();
        Check(flint_block_residual_fast(split, half_work.get(), nullptr));
        auto inverses = half_inv.read();
        for (int j = 0; j < q; ++j)
          Require(std::equal(inverses.begin() + j * half, inverses.begin() + (j + 1) * half,
                             actual_inv.begin() + j * t + first),
                  "cluster inverse RMS tree");
      }
    }
    if (q == 4) continue;
    Buffer<uint16_t> normalized(q * n), reference(q * n);
    for (int j = 0; j < q; ++j) {
      p.norm_weights[j] = norms.get() + j * h;
      Check(flint_rmsnorm({ref.get() + j * n, p.norm_weights[j], reference.get() + j * n, nullptr,
                           t, h, FLINT_F32, FLINT_BF16},
                          nullptr));
    }
    p.base.y = nullptr;
    p.inv_rms_out = nullptr;
    p.normalized = normalized.get();
    Check(flint_block_residual_fast(p, scratch.get(), nullptr));
    if (t == 8) {
      auto iv = inv.read();
      auto weights = norms.read();
      auto actual = normalized.read();
      for (int j = 0; j < q * n; ++j)
        Require(actual[j] == B(expected[j] * iv[j / h] * BFloat(weights[(j / n) * h + j % h])),
                "cluster normalized output vs split-tree inverse RMS");
    }
    CompareBF("residual weighted norm", normalized.read(), reference.read(), t > 16 ? 0 : 0.015625,
              t > 16 ? 0 : 0.00015);
  }
}
void SublayerConvTest(int t) {
  constexpr int h = 2304;
  int n = t * h;
  auto hidden = BfSamples(n, 21);
  auto partial = Samples(n, 22), history = Samples(h * 3, 23);
  Buffer<uint16_t> x(BfSamples(n, 24)), weight(BfSamples(4 * h, 25)), rounded(n), original(hidden);
  for (bool trace : {false, true})
    for (int mode = 0; mode < 3; ++mode) {
      Buffer<float> state(history), ref_state(history), log(h * (3 + t)), ref_log(h * (3 + t)),
          p(partial), r(partial);
      Buffer<uint16_t> y(hidden), expected(hidden), saved(n);
      ConvParams conv{x.get(),
                      weight.get(),
                      nullptr,
                      ref_state.get(),
                      rounded.get(),
                      t,
                      h,
                      FLINT_BF16,
                      FLINT_BF16,
                      trace ? ref_log.get() : nullptr};
      Check(flint_static_sconv(conv, nullptr));
      if (mode == 2)
        Check(flint_add_residual(r.get(), rounded.get(), expected.get(), n, FLINT_BF16, nullptr));
      else {
        Check(flint_cast({rounded.get(), r.get(), n, FLINT_BF16, FLINT_F32}, nullptr));
        if (mode == 0)
          Check(flint_add_residual(r.get(), original.get(), r.get(), n, FLINT_F32, nullptr));
      }
      conv.state = state.get();
      conv.trace = trace ? log.get() : nullptr;
      Check(flint_fused_sublayer_sconv(
          {conv, y.get(), p.get(), mode == 1 ? saved.get() : nullptr, mode == 2}, nullptr));
      Require(y.read() == expected.read() && p.read() == r.read(), "sublayer residual");
      if (mode == 1) Require(saved.read() == hidden, "sublayer boundary carry");
      Require(state.read() == ref_state.read(), "sublayer state");
      if (trace) Require(log.read() == ref_log.read(), "sublayer trace");
    }
}
// Several exact products from different K splits, with distinct K and V matrices.
std::vector<uint16_t> SparseProjection(int rows, int cols, unsigned seed) {
  std::vector<uint16_t> w(rows * cols);
  for (int r = 0; r < rows; ++r)
    for (int j = 0; j < 4; ++j) {
      seed = 1664525u * seed + 1013904223u;
      w[r * cols + j * (cols / 4) + (seed >> 12) % (cols / 4)] = B((int(seed >> 29) - 3) * 0.125f);
    }
  return w;
}
void QkvPrepTest(const Gemm& g, int t) {
  constexpr int h = 2304, c = 1024, qdim = 3072;
  auto q = BfSamples(t * qdim, 31, 0.25f);
  auto history = Samples(2 * 3 * c, 32);
  Buffer<uint16_t> x(BfSamples(2 * t * c, 33, 0.25f)), w(BfSamples(2 * 4 * c, 34)),
      scale(BfSamples(qdim, 35, 0.25f)), inputs(BfSamples(2 * t * h, 36)),
      kw(SparseProjection(32, h, 37)), vw(SparseProjection(32, h, 38)), delta(2 * t * 32);
  for (int j = 0; j < 2; ++j)
    g.Multiply(inputs.get() + j * t * h, j ? vw.get() : kw.get(), delta.get() + j * t * 32, t, 32,
               h, FLINT_BF16, FLINT_BF16, true);
  int splits = flint_kv_weight_splits(t);
  Buffer<float> parts(2 * splits * t * 32);
  if (t <= 16) {
    Check(flint_kv_weight_proj_fused(
        {{inputs.get(), inputs.get() + t * h}, {kw.get(), vw.get()}, parts.get(), t}, nullptr));
    auto split = parts.read();
    auto expected = delta.read();
    for (int j = 0; j < 2; ++j)
      for (int i = 0; i < t * 32; ++i) {
        float sum = 0;
        for (int s = 0; s < splits; ++s) sum += split[(j * splits + s) * t * 32 + i];
        Require(B(sum) == expected[j * t * 32 + i], "KV split projection");
      }
  }
  for (bool full : {false, true})
    for (bool trace : {false, true}) {
      Buffer<uint16_t> qout(q), qref(q), out(2 * t * c), ref(2 * t * c);
      Buffer<float> state(history), ref_state(history), log(2 * c * (3 + t)),
          ref_log(2 * c * (3 + t));
      FusedQkvPrepParams p{
          .q = qout.get(), .q_scale = scale.get(), .position = 22000, .full = full};
      Check(flint_q_norm_clip({qref.get(), scale.get(), qref.get(), t, p.position, full}, nullptr));
      for (int j = 0; j < 2; ++j) {
        ConvParams conv{x.get() + j * t * c,
                        w.get() + j * 4 * c,
                        delta.get() + j * t * 32,
                        ref_state.get() + 3 * j * c,
                        ref.get() + j * t * c,
                        t,
                        c,
                        FLINT_BF16,
                        FLINT_BF16,
                        trace ? ref_log.get() + j * c * (3 + t) : nullptr};
        Check(full ? flint_dynamic_sconv(conv, nullptr) : flint_static_sconv(conv, nullptr));
        conv.y = out.get() + j * t * c;
        conv.state = state.get() + 3 * j * c;
        conv.trace = trace ? log.get() + j * c * (3 + t) : nullptr;
        p.kv[j] = conv;
      }
      if (full && t <= 16) {
        p.delta_parts = parts.get();
        p.delta_splits = splits;
      }
      Check(flint_k_l2_clip({ref.get(), nullptr, ref.get(), t}, nullptr));
      Check(flint_unweighted_rmsnorm({ref.get() + t * c, nullptr, ref.get() + t * c, nullptr, t * 8,
                                      128, FLINT_BF16, FLINT_BF16},
                                     nullptr));
      Check(flint_fused_qkv_prep(p, nullptr));
      Require(qout.read() == qref.read() && out.read() == ref.read(), "QKV prep");
      Require(state.read() == ref_state.read(), "KV history");
      if (trace) Require(log.read() == ref_log.read(), "KV trace");
    }
}
void RelSinkTest(const Gemm& g, int t) {
  Buffer<uint16_t> q(BfSamples(t * 2304, 41)), wr(SparseProjection(384, 2304, 42)),
      ws(SparseProjection(24, 2304, 43)), scale(BfSamples(384, 44, 2.f)),
      weights(BfSamples(16 * 1024, 45)), rel(t * 384), sink(t * 24), sink_ref(t * 24),
      bias(t * 24 * 1024), bias_ref(t * 24 * 1024);
  Buffer<char> scratch(flint_attn_rel_sink_scratch_bytes(t));
  Buffer<int> pos(std::vector<int>{32000});
  for (bool full : {false, true}) {
    g.Multiply(q.get(), wr.get(), rel.get(), t, 384, 2304, FLINT_BF16, FLINT_BF16, true);
    g.Multiply(q.get(), ws.get(), sink_ref.get(), t, 24, 2304, FLINT_BF16, FLINT_BF16, true);
    Check(flint_rel_norm_clip({rel.get(), scale.get(), rel.get(), t, 100, full, pos.get(), 17},
                              nullptr));
    g.Multiply(rel.get(), weights.get(), bias_ref.get(), 24 * t, 1024, 16, FLINT_BF16, FLINT_BF16,
               false);
    Check(flint_attn_rel_sink_fused({q.get(), wr.get(), ws.get(), scale.get(), weights.get(),
                                     bias.get(), sink.get(), t, full, 100, 17, pos.get()},
                                    scratch.get(), nullptr));
    Require(sink.read() == sink_ref.read(), "attention sink");
    CompareBF("relative logits", bias.read(), bias_ref.read(), 0.03125, 0.0003);
  }
}
void MessageGateTest(const Gemm& g, int t) {
  constexpr int h = 2304;
  int n = t * h;
  auto xs = Samples(3 * n, 51), ms = Samples(3 * n, 52);
  Buffer<float> x(xs), msg(ms), xi(RowInverses(xs, h)), mi(RowInverses(ms, h)), mixed(n);
  Buffer<uint16_t> down(SparseProjection(3 * 64, 2 * h, 53)),
      forget(BfSamples(3 * h * 64, 54, 1.f / 128)), gain(BfSamples(3 * h * 64, 55, 1.f / 128)),
      norm(BfSamples(3 * h, 56)), y(3 * n), ref(3 * n);
  auto scratch = ScratchArena::Allocate(2 << 20);
  Buffer<char> work(flint_message_gate_scratch_bytes(3, t));
  for (int gates : {1, 3})
    for (bool shared : {false, true}) {
      if (shared && gates == 1) continue;
      MessageGateFusedParams p{.num_gates = gates, .tokens = t};
      for (int j = 0; j < gates; ++j) {
        int r = shared ? 0 : j;
        ControllerWeightsView ctl{down.get() + j * 64 * 2 * h, forget.get() + j * h * 64,
                                  gain.get() + j * h * 64};
        p.gates[j] = {x.get() + r * n,  msg.get() + j * n,  xi.get() + r * t,
                      mi.get() + j * t, ctl.down_weight,    ctl.forget_weight,
                      ctl.gain_weight,  norm.get() + r * h, y.get() + j * n};
        RunMessageGate(g, scratch.view(), ctl, p.gates[j].x, p.gates[j].msg, mixed.get(), t);
        Check(flint_rmsnorm({mixed.get(), p.gates[j].norm_weight, ref.get() + j * n, nullptr, t, h,
                             FLINT_F32, FLINT_BF16},
                            nullptr));
      }
      Check(flint_message_gate_fused(p, work.get(), nullptr));
      auto actual = y.read(), expected = ref.read();
      actual.resize(gates * n);
      expected.resize(gates * n);
      if (t == 8) {
        // The four-row kernel keeps FP32 split partials and rounds them in UpMix.
        // Compare both halves against the async producer's packed BF16 partials.
        Buffer<uint16_t> split_output(gates * 4 * h);
        for (int first : {0, 4}) {
          auto split = p;
          split.tokens = 4;
          for (int j = 0; j < gates; ++j) {
            auto& gate = split.gates[j];
            gate.x += first * h;
            gate.msg += first * h;
            gate.inv_rms_x += first;
            gate.inv_rms_msg += first;
            gate.y_bf16 = split_output.get() + j * 4 * h;
          }
          Check(flint_message_gate_fused(split, work.get(), nullptr));
          auto rows = split_output.read();
          for (int j = 0; j < gates; ++j)
            Require(std::equal(rows.begin() + j * 4 * h, rows.begin() + (j + 1) * 4 * h,
                               actual.begin() + (j * 8 + first) * h),
                    "async MsgGate packed partials");
        }
      }
      CompareBF("batched gate norm", actual, expected, 0.03125, 0.001);
    }
}

void FusedOperatorTests(const Gemm& g) {
  for (int t : {1, 8, 16, 32}) {
    FastResidualTest(t);
    SublayerConvTest(t);
    QkvPrepTest(g, t);
    if (t <= 16) {
      RelSinkTest(g, t);
      MessageGateTest(g, t);
    }
  }
}
void Synthetic(const Gemm& g) {
  FusedOperatorTests(g);
  SyntheticComposition(g);
  SyntheticExl();
  SyntheticNorm();
  SyntheticConv();
  ConvTraceCommitTest();
  SyntheticAttention();
  for (int t : {8, 9, 23}) VerifySlidingWindow(t);
  SlidingPrefillReference();
  SyntheticGrouping();
  SyntheticPrefillProjection();
  SyntheticRouterProjection();
  SyntheticMoe();
  SyntheticLoop(g);
  Buffer<float> x(std::vector<float>{1, 2, 3, 3, 100}), logits(4);
  Buffer<int> id(1);
  Check(flint_logit_softcap_argmax({x.get(), logits.get(), id.get(), 1, 4, 5, FLINT_F32}, nullptr));
  Require(id.read()[0] == 2, "softcap argmax tie");
  auto capped = logits.read();
  for (int j = 0; j < 4; ++j)
    Require(fabsf(capped[j] - 30 * tanhf(std::min(j + 1, 3) / 30.f)) < 1e-6f, "logit softcap");
}
}  // namespace

int main(int argc, char** argv) {
  try {
    Require(argc == 1 || (argc == 5 && std::string(argv[1]) == "--model-dir" &&
                          std::string(argv[3]) == "--golden-file"),
            "usage: ops_tests [--model-dir DIR --golden-file FILE]");
    // Initialize the driver and cuBLAS modules before measuring owned allocations.
    {
      Buffer<std::byte> workspace(4 << 20);
      flint::Gemm warm(nullptr, workspace.get(), 4 << 20);
      Buffer<float> tile(32 * 32), out(32 * 32);
      tile.zero();
      warm.Multiply(tile.get(), tile.get(), out.get(), 32, 32, 32, FLINT_F32, FLINT_F32, false);
      // Prime every synthetic kernel before measuring a second independent lifetime.
      if (argc == 1) Synthetic(warm);
      if (argc == 5) {
        auto file = SafetensorsFile::Open(std::filesystem::path(argv[2]) / "model.safetensors");
        const auto tag = file.metadata().find("layout_tag");
        if (tag != file.metadata().end() && tag->second == "moe_attn_segmented") {
          // Prime the same dense, MoE and cuBLAS kernels as the measured fixture.
          // CUDA retains lazily loaded code across independent arena lifetimes.
          auto cold = FreeBytes();
          Golden(argv[2], argv[4], warm);
          std::cout << "cold golden warmup delta bytes " << int64_t(cold) - int64_t(FreeBytes())
                    << std::endl;
        }
      }
      Check(cudaDeviceSynchronize());
    }
    size_t before = FreeBytes();
    {
      Buffer<std::byte> workspace(4 << 20);
      flint::Gemm gemm(nullptr, workspace.get(), 4 << 20);
      std::cout << "operator max_abs_err mean_abs_err rmse cos_sim exact\n";
      if (argc == 5)
        Golden(argv[2], argv[4], gemm);
      else
        Synthetic(gemm);
    }
    auto after = FreeBytes();
    std::cout << "VRAM leak bytes " << (int64_t(before) - int64_t(after)) << std::endl;
    Require(before == after, "VRAM teardown delta");
    Require(alignment_ok, "golden alignment failed");
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "ops_tests: " << e.what() << std::endl;
    return 1;
  }
}
