#include <cuda_runtime_api.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <type_traits>

#include "loader/arenas.h"
#include "loader/kv_layout.h"
#include "loader/safetensors.h"
#include "model/visit_plan.h"

namespace {
using namespace flint;
namespace fs = std::filesystem;
using namespace std::string_literals;
static_assert(std::is_trivial_v<ModelWeightsView> && std::is_standard_layout_v<ModelWeightsView>);
static_assert(std::is_move_constructible_v<WeightsArena> &&
              !std::is_copy_constructible_v<WeightsArena>);
void Require(bool ok, const std::string& reason) {
  if (!ok) throw std::runtime_error(reason);
}
void Cuda(cudaError_t err) { Require(err == cudaSuccess, cudaGetErrorString(err)); }
struct TempDir {
  fs::path dir;
  TempDir() {
    auto pattern = (fs::temp_directory_path() / "flint-loader-XXXXXX").string();
    Require(mkdtemp(pattern.data()) != nullptr, "mkdtemp failed");
    dir = pattern;
  }
  ~TempDir() {
    std::error_code ec;
    fs::remove_all(dir, ec);
  }
};
template <class F>
void Reject(std::string_view diagnostic, F run) {
  try {
    run();
  } catch (const std::exception& ex) {
    Require(std::string_view(ex.what()).find(diagnostic) != std::string_view::npos,
            "unexpected rejection: "s + ex.what());
    return;
  }
  throw std::runtime_error("expected rejection: " + std::string(diagnostic));
}
void WriteFile(const fs::path& path, std::string_view header, std::string_view payload) {
  std::ofstream out(path, std::ios::binary);
  uint64_t len = header.size();
  for (int i = 0; i < 8; ++i) out.put(static_cast<char>(len >> (8 * i)));
  out << header << payload;
  Require(bool(out), "write fixture");
}
void TestFile(const fs::path& path) {
  const auto header =
      R"({"__metadata__":{"test":"\uD83D\uDE42"},"b":{"dtype":"F8_E4M3","shape":[2],"data_offsets":[4,6]},"a":{"dtype":"F32","shape":[],"data_offsets":[0,4]},"empty":{"dtype":"BOOL","shape":[0],"data_offsets":[6,6]}})";
  WriteFile(path, header, "abcdef");
  {
    auto file = SafetensorsFile::Open(path);
    Require(file.file_size() == 8 + strlen(header) + 6 && file.payload_bytes() == 6 &&
                file.tensors().size() == 3 && file.metadata().at("test") == "🙂",
            "valid header");
    auto a = file.Find("a"), b = file.Find("b");
    Require(a && b && !file.Find("absent") && a->dtype == TensorDType::kF32 &&
                b->dtype == TensorDType::kF8E4M3 && TensorDTypeBytes(b->dtype) == 1 &&
                b->shape == std::vector<int64_t>{2},
            "tensor lookup");
    auto src = file.Bytes(*a);
    Require(src.size() == 4 && memcmp(src.data(), "abcd", 4) == 0 && file.Bytes(*b).size() == 2 &&
                memcmp(file.Bytes(*b).data(), "ef", 2) == 0 &&
                file.Bytes(*file.Find("empty")).empty(),
            "mapped bytes");
  }
  WriteFile(path, header, "");
  fs::resize_file(path, 15);
  Reject("header length", [&] { SafetensorsFile::Open(path); });
  auto invalid = [&](auto json, auto payload, auto error) {
    WriteFile(path, json, payload);
    Reject(error, [&] { SafetensorsFile::Open(path); });
  };
  invalid("{", "", "invalid JSON");
  invalid("{\"__metadata__\":{\"x\":\"\xc0\xaf\"}}", "", "invalid JSON");
  invalid(R"({"x":1,"x":2})", "", "invalid JSON");
  invalid(R"({"__metadata__":{"x":1}})", "", "JSON value type");
  invalid(
      R"({"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"b":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}})",
      "x", "overlap");
  invalid(R"({"a":{"dtype":"U8","shape":[1],"data_offsets":[1,2]}})", "xy", "gap");
  invalid(R"({"a":{"dtype":"F32","shape":[1],"data_offsets":[0,2]}})", "xy", "shape/byte");
  invalid(R"({"a":{"dtype":"F32","shape":[4611686018427387904],"data_offsets":[0,0]}})", "",
          "overflow");
  invalid(R"({"a":{"dtype":"F32","shape":[-1],"data_offsets":[0,0]}})", "", "negative");
  invalid(R"({"a":{"dtype":"F32","shape":[1.2],"data_offsets":[0,0]}})", "", "numeric");
}
constexpr char kConfig[] = R"(
{
  "eos_token_id": 200006,
  "quantization_config": {
    "quant_method": "exl3",
    "codebook": "mul1"
  },
  "text_config": {
    "model_type": "inkling2_loop_text",
    "model_max_length": 1048576,
    "torch_dtype": "bfloat16",
    "hidden_size": 2304,
    "num_hidden_layers": 24,
    "vocab_size": 201024,
    "num_attention_heads": 24,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "d_rel": 16,
    "rel_extent": 1024,
    "q_bias": false,
    "o_bias": false,
    "log_scaling_n_floor": 8192,
    "log_scaling_alpha": 0.1,
    "rms_norm_eps": 1e-06,
    "use_value_norm_no_gamma": true,
    "qk_l2_clip_threshold": 22.627416997969522,
    "rel_l2_clip_threshold": 8.0,
    "local_layer_ids": [
      0,
      1,
      2,
      3,
      4,
      6,
      7,
      8,
      9,
      10,
      12,
      13,
      14,
      15,
      16,
      18,
      19,
      20,
      21,
      22
    ],
    "sconv_kernel_size": 4,
    "unpadded_vocab_size": 200058,
    "final_logit_softcapping": 30.0,
    "swa_head_dim": 128,
    "swa_num_attention_heads": 24,
    "swa_num_key_value_heads": 8,
    "sliding_window_size": 1024,
    "n_layers_per_attn_res_block": 6,
    "attn_res_normalize_values": true,
    "n_routed_experts": 128,
    "num_experts_per_tok": 8,
    "n_shared_experts": 0,
    "intermediate_size": 1152,
    "mlp_gate_softcap": 4.0,
    "mlp_up_softcap": 25.0,
    "route_scale": 8.0,
    "use_gate_bias": true,
    "loop_config": {
      "core_start": 6,
      "core_end": 18,
      "num_passes": 3,
      "gate_rank": 64,
      "is_varloop": false
    }
  }
}
)";
ModelConfig TestConfig(const fs::path& path) {
  auto bad = std::string(kConfig);
  auto pos = bad.find("\"is_varloop\": false");
  bad.replace(pos, strlen("\"is_varloop\": false"), "\"is_varloop\": true");
  std::ofstream(path) << bad;
  Reject("is_varloop", [&] { LoadModelConfig(path); });
  std::ofstream(path) << kConfig;
  auto config = LoadModelConfig(path);
  Require(config.unpadded_vocab_size == 200058 && config.pad_token_id == 199999 &&
              config.loop_gate_rank == 64 && config.rms_norm_eps == 1e-6f,
          "config fields");
  Require(!config.has_draft, "AR-only config");
  auto draft_path = path.parent_path() / "draft-config.json";
  std::ofstream(draft_path) << R"({
    "architectures":["DFlash2DraftModel"], "model_type":"qwen3",
    "hidden_size":2304, "num_hidden_layers":5, "num_attention_heads":32, "num_key_value_heads":8,
    "head_dim":128, "intermediate_size":6912, "vocab_size":201024, "rms_norm_eps":1e-6,
    "sliding_window":2048, "rope_parameters":{"rope_theta":10000.0},
    "layer_types":["sliding_attention","sliding_attention","sliding_attention",
                   "sliding_attention","sliding_attention"],
    "dflash_config":{"block_size":8, "conv_group_size":16, "conv_kernel_size":2,
      "final_logit_softcapping":30, "mask_token_id":200056, "selector_rank":256,
      "selector_top_k":16, "selector_softcap_mode":"after_correction","target_layer_ids":[5,23,41,48]}
  })";
  auto draft = config;
  draft.draft = LoadDraftConfig(draft_path);
  draft.has_draft = 1;
  Require(draft.draft.selector_rank == 256 && draft.draft.target_layer_ids[3] == 48,
          "draft config");
  auto base = ComputeKvArenaSizes(draft), sizes = ComputeKvArenaSizes(draft, true);
  Require(sizes.Fixed() == base.Fixed() + 5 * 2056 * 4096 && sizes.per_token == 8 * 4096 &&
              KvStateArena::MaxFullSeqLenForBudget(draft, sizes.Fixed() + 32 * sizes.per_token,
                                                   true) == 32,
          "Draft KV budget");
  auto packed = ComputeKvArenaSizes(config, false, FLINT_KV_NVFP4);
  Require(base.FullBytes(1) >= packed.FullBytes(1), "tiny BF16 arena supports packed replay");
  auto capacity = [&](size_t full_budget) {
    return KvStateArena::MaxFullSeqLenForBudget(config, packed.Fixed() + full_budget, false,
                                                FLINT_KV_NVFP4);
  };
  Require(packed.FullBytes(131072) == (1152ull << 20) && capacity(1152ull << 20) == 131072 &&
              capacity(1596ull << 20) > 180000,
          "NVFP4 full KV budgets");
  Require(packed.FullBytes(5) == 8 * 2 * (32768 + 4096), "NVFP4 block-padded planes");
  for (uint32_t tokens : {1u, 5u, 63u, 64u, 65u, 131073u}) {
    size_t bytes = packed.FullBytes(tokens);
    uint32_t padded = (tokens + 63) / 64 * 64;
    Require(capacity(bytes) == padded && capacity(bytes - 1) == padded - 64,
            "NVFP4 inverse block budget");
  }
  auto plan = BuildVisitPlan(config);
  unsigned swa = 0, full = 0;
  for (unsigned i = 0; i < plan.size(); ++i) {
    const auto& v = plan[i];
    unsigned layer = i < 18 ? i : i < 42 ? 6 + (i - 18) % 12 : i - 24;
    unsigned pass = i >= 18 && i < 42 ? 1 + (i - 18) / 12 : 0;
    bool global = layer % 6 == 5;
    Require(v.visit_idx == i && v.physical_layer == layer && v.pass_idx == pass &&
                v.has_messages == (pass != 0) && v.is_block_boundary == (layer % 6 == 0) &&
                v.is_full_attention == global && v.kv_slot_idx == (global ? full++ : swa++),
            "incorrect visit " + std::to_string(i));
  }
  Require(swa == 40 && full == 8, "visit counts");
  return config;
}
void TestBadWeights(const fs::path& dir) {
  auto path = dir / "model.safetensors";
  auto check = [&](auto header, auto payload, auto reason) {
    WriteFile(path, header, payload);
    Reject(reason, [&] { WeightsArena::Load(dir); });
  };
  check(R"({"model.llm.unembed.weight":{"dtype":"F8_E4M3","shape":[1],"data_offsets":[0,1]}})", "x",
        "invalid FP8 scale");
  check(
      R"({"model.llm.unembed.weight":{"dtype":"F8_E4M3","shape":[1],"data_offsets":[0,1]},"model.llm.unembed.weight_scale":{"dtype":"F32","shape":[1,1],"data_offsets":[1,5]}})",
      "xxxxx", "invalid FP8 scale");
  // Validate the real unembed dimensions without allocating or transferring a
  // vocabulary-sized fixture. Valid pairs advance to the missing target fields.
  for (int block : {32, 64, 128}) {
    constexpr size_t rows = 201024, width = 2304, bytes = rows * width;
    size_t end = bytes + 4 * bytes / block;
    std::ostringstream header;
    header
        << R"({"model.llm.unembed.weight":{"dtype":"F8_E4M3","shape":[201024,2304],"data_offsets":[0,)"
        << bytes << R"(]},"model.llm.unembed.weight_scale":{"dtype":"F32","shape":[201024,)"
        << width / block << R"(],"data_offsets":[)" << bytes << "," << end << "]}}";
    WriteFile(path, header.str(), "");
    fs::resize_file(path, fs::file_size(path) + end);
    Reject(block == 32 ? "unsupported FP8 block size" : "missing tensor",
           [&] { WeightsArena::Load(dir); });
  }
  check("{}", "", "missing tensor");
  check(R"({"__metadata__":{"layout_tag":"raw_exl3"}})", "", "missing tensor");
  check(R"({"__metadata__":{"layout_tag":"moe_attn_segmented"}})", "", "missing tensor");
  check(R"({"__metadata__":{"layout_tag":"unknown"}})", "",
        "unsupported weight layout_tag: unknown");
  check(R"({"0.self_attn.q_proj.linear.mul1":{"dtype":"I32","shape":[],"data_offsets":[0,4]}})",
        "1234", "bad mul1 magic");
  check(R"({"extra":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}})", "x",
        "unexpected tensor extra");
  check(R"({"0.experts.gate_up_proj.1.suh":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}})",
        "xx", "wrong dtype or shape");
}
size_t FreeBytes() {
  size_t free, total;
  Cuda(cudaMemGetInfo(&free, &total));
  return free;
}
void Aligned(const void* p) {
  Require(p && reinterpret_cast<uintptr_t>(p) % 256 == 0, "unaligned arena pointer");
}
void TestFixedSnapshot() {
  // Gaps between the live planes must survive restore. The snapshot itself is packed.
  const std::array<float, 7> input{1, 0, 2, 3, 0, 4, 5};
  auto live = AllocateDeviceBuffer(sizeof(input));
  auto* base = static_cast<float*>(live.get());
  KvStateArenaView kv{.swa_kv = base, .kv_conv_state = base + 2, .sublayer_conv_state = base + 5};
  KvArenaSizes sizes{
      .swa = sizeof(float), .kv_conv = 2 * sizeof(float), .sublayer_conv = 2 * sizeof(float)};
  auto snapshot = AllocateDeviceBuffer(sizes.Fixed());
  Cuda(cudaMemcpy(base, input.data(), sizeof(input), cudaMemcpyHostToDevice));
  CopyFixedKvToSnapshot(snapshot.get(), kv, sizes, nullptr);
  std::array<float, 5> packed;
  Cuda(cudaMemcpy(packed.data(), snapshot.get(), sizeof(packed), cudaMemcpyDeviceToHost));
  Require(packed == std::array{1.f, 2.f, 3.f, 4.f, 5.f}, "packed fixed KV snapshot");
  Cuda(cudaMemsetAsync(base, 0, sizeof(input), nullptr));
  CopySnapshotToFixedKv(kv, snapshot.get(), sizes, nullptr);
  std::array<float, 7> restored;
  Cuda(cudaMemcpy(restored.data(), base, sizeof(restored), cudaMemcpyDeviceToHost));
  Require(restored == input, "noncontiguous fixed KV snapshot");
}
void TestArenas(const ModelConfig& config) {
  size_t before = FreeBytes();
  {
    auto kv = KvStateArena::Allocate(config, 256);
    auto scratch = ScratchArena::Allocate(16ull << 20);
    auto& v = kv.view();
    Aligned(v.arena_base);
    Aligned(v.swa_kv);
    Aligned(v.full_kv);
    Aligned(v.kv_conv_state);
    Aligned(v.sublayer_conv_state);
    Aligned(scratch.view().device_ptr);
    Require(scratch.view().bytes == 16ull << 20 && v.max_full_seq_len == 256 &&
                v.arena_base == v.swa_kv && v.num_total_visits == 48 && v.conv_state_len == 3,
            "arena geometry");
    Require(KvStateArena::MaxFullSeqLenForBudget(config, v.arena_bytes) == 256 &&
                KvStateArena::MaxFullSeqLenForBudget(config, v.arena_bytes - 1) == 255 &&
                KvStateArena::MaxFullSeqLenForBudget(config, 0) == 0,
            "inverse budget");
    Cuda(cudaMemset(v.arena_base, 0xab, v.arena_bytes));
    kv.Reset();
    std::vector<unsigned char> buffer(4ull << 20);
    for (size_t offset = 0; offset < v.arena_bytes; offset += buffer.size()) {
      size_t n = std::min(buffer.size(), v.arena_bytes - offset);
      Cuda(cudaMemcpy(buffer.data(), static_cast<char*>(v.arena_base) + offset, n,
                      cudaMemcpyDeviceToHost));
      Require(std::all_of(buffer.begin(), buffer.begin() + n, [](auto x) { return x == 0; }),
              "KV reset");
    }
  }
  {
    auto kv = KvStateArena::Allocate(config, 131, false, FLINT_KV_NVFP4);
    const auto& v = kv.view();
    const auto sizes = ComputeKvArenaSizes(config, false, FLINT_KV_NVFP4);
    auto last = VisitFullKvNvfp4(v.full_kv, 131, v.num_full_visits - 1);
    Require(v.full_kv_format == FLINT_KV_NVFP4 &&
                v.arena_bytes == sizes.Fixed() + sizes.FullBytes(131) &&
                last.scale_v + 3 * 4096 == reinterpret_cast<uint8_t*>(v.kv_conv_state),
            "NVFP4 allocation and last scale plane");
    VisitPlanEntry visit{.is_full_attention = 1, .kv_slot_idx = uint8_t(v.num_full_visits - 1)};
    auto prefix = VisitSnapshotRanges(v, visit, 65);
    auto tail = VisitSnapshotRanges(v, visit, 7, 125);
    auto empty = VisitSnapshotRanges(v, visit, 0, 65);
    Require(prefix.size() == 6 && tail.size() == 6, "NVFP4 snapshot slice count");
    const std::array planes{last.k, last.v, last.scale_k, last.scale_v};
    const std::array kinds{KvSliceKind::kKey, KvSliceKind::kValue, KvSliceKind::kKeyScale,
                           KvSliceKind::kValueScale};
    for (unsigned i = 0; i < planes.size(); ++i) {
      const size_t stride = i < 2 ? 512 : 64;
      Require(empty[i].bytes == 0, "empty packed interval");
      Require(prefix[i].offset == size_t(planes[i] - static_cast<uint8_t*>(v.arena_base)) &&
                  prefix[i].bytes == 128 * stride && prefix[i].kind == kinds[i] &&
                  prefix[i].dtype == KvSliceDType::kU8 &&
                  tail[i].offset == prefix[i].offset + 64 * stride && tail[i].bytes == 128 * stride,
              "NVFP4 snapshot plane layout");
    }
    for (unsigned i : {4u, 5u})
      Require(prefix[i].dtype == KvSliceDType::kF32 && tail[i].offset == prefix[i].offset &&
                  tail[i].bytes == prefix[i].bytes,
              "convolution snapshot independent of row");
  }
  Require(FreeBytes() == before, "unit arena VRAM leak");
}

void Compare(const SafetensorsFile& file, const char* name, const void* device) {
  Aligned(device);
  auto* entry = file.Find(name);
  Require(entry != nullptr, "missing readback tensor "s + name);
  auto source = file.Bytes(*entry);
  std::vector<std::byte> buf(std::min<size_t>(8ull << 20, source.size()));
  for (size_t pos = 0; pos < source.size(); pos += buf.size()) {
    auto n = std::min(buf.size(), source.size() - pos);
    Cuda(cudaMemcpy(buf.data(), static_cast<const std::byte*>(device) + pos, n,
                    cudaMemcpyDeviceToHost));
    Require(memcmp(buf.data(), source.data() + pos, n) == 0, "readback mismatch: "s + name);
  }
  std::cout << "readback " << name << " " << source.size() << " B OK\n";
}
void CheckExperts(const ModelWeightsView& w) {
  Aligned(w.expert_table);
  constexpr size_t count = FLINT_NUM_PHYSICAL_LAYERS * 2 * FLINT_NUM_EXPERTS;
  Require(reinterpret_cast<uintptr_t>(w.expert_table) + count * sizeof(Exl3ExpertDesc) ==
              reinterpret_cast<uintptr_t>(w.arena_base) + w.arena_bytes,
          "expert table at end of weights arena");
  std::vector<Exl3ExpertDesc> table(count);
  Cuda(cudaMemcpy(table.data(), w.expert_table, count * sizeof(Exl3ExpertDesc),
                  cudaMemcpyDeviceToHost));
  size_t index = 0;
  for (const auto& layer : w.layers)
    for (auto projection : {std::span(layer.gate_up_proj), std::span(layer.down_proj)})
      for (const auto& m : projection) {
        const auto& desc = table[index++];
        Require(desc.trellis == m.trellis && desc.suh == m.suh && desc.svh == m.svh &&
                    desc.k2 == m.k2 && desc.trellis_segmented == m.trellis_segmented,
                "expert descriptor binding");
      }
}

void TestDraftBinding(const ModelWeightsView& model, const fs::path& dir) {
  auto file = SafetensorsFile::Open(dir / "model.safetensors");
  const auto& draft = model.draft;
  auto matrix = [&](const std::string& name, const void* bf16, Fp8MatrixView fp8, bool packed) {
    const auto* entry = file.Find(name);
    Require(entry && entry->shape.size() == 2, name);
    if (packed) {
      Require(!bf16 && entry->dtype == TensorDType::kF8E4M3 && fp8.k == entry->shape[1] &&
                  fp8.n == entry->shape[0] && (fp8.block_k == 128 || fp8.block_k == 64),
              "FP8 draft binding " + name);
      Compare(file, name.c_str(), fp8.data);
      Compare(file, (name + "_scale").c_str(), fp8.scale);
    } else {
      Require(!fp8.data && !fp8.scale && entry->dtype == TensorDType::kBF16, name);
      Aligned(bf16);
    }
  };
  auto matrix_q4 = [&](const std::string& name, const void* bf16, Fp8MatrixView fp8,
                       Q4MatrixView q4, bool is_fp8) {
    if (is_fp8 && draft.weights_q4 && !fp8.data) {
      const auto* entry = file.Find(name);
      Require(entry && !bf16 && entry->dtype == TensorDType::kF8E4M3 && q4.data && q4.scale &&
                  q4.n == int32_t(entry->shape[0]) && q4.k == int32_t(entry->shape[1]),
              "NF4 draft binding " + name);
      Aligned(q4.data);
      Aligned(q4.scale);
      return;
    }
    matrix(name, bf16, fp8, is_fp8);
  };
  matrix("fc.weight", draft.fc, draft.fc_fp8, draft.weights_fp8);
  for (int i = 0; i < 5; ++i) {
    auto& l = draft.layers[i];
    auto& ql = draft.layers_q4[i];
    auto prefix = "layers." + std::to_string(i) + ".";
    matrix_q4(prefix + "self_attn.q_proj.weight", l.q_proj, l.q_proj_fp8, ql.q_proj,
              draft.weights_fp8);
    matrix(prefix + "self_attn.k_proj.weight", l.k_proj, l.k_proj_fp8, draft.weights_fp8);
    matrix(prefix + "self_attn.v_proj.weight", l.v_proj, l.v_proj_fp8, draft.weights_fp8);
    matrix_q4(prefix + "self_attn.o_proj.weight", l.o_proj, l.o_proj_fp8, ql.o_proj,
              draft.weights_fp8);
    matrix_q4(prefix + "mlp.gate_proj.weight", l.gate_proj, l.gate_proj_fp8, ql.gate_proj,
              draft.weights_fp8);
    matrix_q4(prefix + "mlp.up_proj.weight", l.up_proj, l.up_proj_fp8, ql.up_proj,
              draft.weights_fp8);
    matrix_q4(prefix + "mlp.down_proj.weight", l.down_proj, l.down_proj_fp8, ql.down_proj,
              draft.weights_fp8);
  }
  if (file.Find("unembed.weight")) matrix("unembed.weight", nullptr, draft.unembed_fp8, true);
}
void TestModel(const fs::path& dir, const fs::path& draft_dir) {
  const size_t before = FreeBytes();
  size_t peak_free = 0;
  {
    auto start = std::chrono::steady_clock::now();
    auto weights = WeightsArena::Load(dir, nullptr, draft_dir);
    double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    const auto& w = weights.view();
    CheckExperts(w);
    size_t draft_count = 0;
    if (!draft_dir.empty()) {
      TestDraftBinding(w, draft_dir);
      draft_count = SafetensorsFile::Open(draft_dir / "model.safetensors").tensors().size();
    }
    Require(w.mapped_tensor_count == 25582 + draft_count + (w.unembed_fp8.data != nullptr) &&
                w.verified_mul1_count == 6264,
            "real tensor counts");
    auto scratch = ScratchArena::Allocate();
    const size_t kv_budget = FreeBytes();
    auto kv = KvStateArena::Allocate(w.config, 65536);
    peak_free = FreeBytes();
    Require(before >= kv_budget && before - kv_budget >= w.arena_bytes + scratch.view().bytes &&
                kv_budget >= peak_free && kv_budget - peak_free >= kv.view().arena_bytes,
            "device memory accounting");
    auto file = SafetensorsFile::Open(dir / "model.safetensors");
    const auto tag = file.metadata().find("layout_tag");
    const bool dense = tag != file.metadata().end() && tag->second == "moe_attn_segmented";
    const bool experts =
        dense || (tag != file.metadata().end() && tag->second == "moe_gate_k12_down_k6");
    for (const auto& layer : w.layers) {
      for (const auto* matrix :
           {&layer.q_proj, &layer.k_proj, &layer.v_proj, &layer.o_gate_proj, &layer.o_proj})
        Require(matrix->trellis_segmented == dense && matrix->k2 == 12, "attention layout binding");
      for (const auto matrices : {std::span(layer.gate_up_proj), std::span(layer.down_proj)})
        for (const auto& matrix : matrices)
          Require(matrix.trellis_segmented == experts, "expert layout binding");
    }
    auto payload = file.payload_bytes() - sizeof(uint32_t) * w.verified_mul1_count;
    std::cout << std::fixed << std::setprecision(6) << "mapped=" << w.mapped_tensor_count
              << " markers=" << w.verified_mul1_count
              << " uploaded=" << w.mapped_tensor_count - w.verified_mul1_count
              << " file_B=" << file.file_size() << " uploaded_B=" << payload
              << " weights_B=" << w.arena_bytes << " kv_B=" << kv.view().arena_bytes
              << " scratch_B=" << scratch.view().bytes << " wall_s=" << seconds
              << " effective_GBps=" << payload / seconds / 1e9
              << " H2D_ms=" << weights.transfer_ms()
              << " H2D_GBps=" << w.arena_bytes / (weights.transfer_ms() * 1e6)
              << " max_tokens_3550_MiB="
              << KvStateArena::MaxFullSeqLenForBudget(w.config, 3550ull << 20)
              << " available_KV_budget_B=" << kv_budget << " max_tokens_available="
              << KvStateArena::MaxFullSeqLenForBudget(w.config, kv_budget) << "\n";
    Compare(file, "model.llm.embed.weight", w.embed_weight);
    if (w.unembed_fp8.data) {
      Require(!w.unembed_weight, "unexpected BF16 unembed");
      Compare(file, "model.llm.unembed.weight", w.unembed_fp8.data);
      Compare(file, "model.llm.unembed.weight_scale", w.unembed_fp8.scale);
    } else
      Compare(file, "model.llm.unembed.weight", w.unembed_weight);
    Compare(file, "0.self_attn.q_proj.linear.trellis", w.layers[0].q_proj.trellis);
    Compare(file, "0.experts.gate_up_proj.0.trellis", w.layers[0].gate_up_proj[0].trellis);
    Compare(file, "0.experts.gate_up_proj.1.trellis", w.layers[0].gate_up_proj[1].trellis);
    Compare(file, "model.llm.layers.5.attn.k_sconv.static_w", w.layers[5].k_static_w);
    Compare(file, "model.llm.attn_res.attn_queries.4", w.layers[5].attn_query);
    Compare(file, "model.llm.layers.6.controllers.attn.down_weight",
            w.layers[6].controllers[0].down_weight);
    Compare(file, "model.llm.middle_cycle_cross_pass_queries", w.cross_pass_queries);
    Compare(file, "model.llm.layers.0.mlp.gate.weight", w.layers[0].router_weight);
    Compare(file, "model.llm.layers.0.attn_norm.weight", w.layers[0].attn_norm);
    Compare(file, "model.llm.layers.0.attn.rel_logits_proj.proj", w.layers[0].rel_logits_proj);
    Compare(file, "0.experts.down_proj.1.svh", w.layers[0].down_proj[1].svh);
    Require(!w.layers[0].attn_query && !w.layers[0].controllers[0].down_weight &&
                !w.layers[5].attn_norm && !w.layers[0].q_input_norm,
            "nonapplicable bindings");
  }
  const size_t after = FreeBytes();
  std::cout << "free_before_B=" << before << " free_at_peak_B=" << peak_free
            << " free_after_B=" << after << "\n";
  if (before != after && !draft_dir.empty()) {
    // First GPU kernel launch inside WeightsArena::Load (UnembedQ2/NF4 build) initializes
    // one-time CUDA driver module state (~2 MiB). Verify a second Load/Destroy leaks 0 bytes.
    {
      auto second = WeightsArena::Load(dir, nullptr, draft_dir);
      (void)second;
    }
    const size_t after2 = FreeBytes();
    std::cout << "free_after_second_load_B=" << after2 << "\n";
    Require(after == after2, "real arena VRAM leak");
  } else {
    Require(before == after, "real arena VRAM leak");
  }
}
}  // namespace
int main(int argc, char** argv) {
  try {
    const char* dir = std::getenv("FLINT_TEST_MODEL_DIR");
    fs::path draft_dir;
    const char* golden = std::getenv("FLINT_TEST_GOLDEN_FILE");
    for (int i = 1; i < argc; ++i) {
      std::string_view opt = argv[i];
      Require(++i < argc, "missing option value");
      if (opt == "--model-dir")
        dir = argv[i];
      else if (opt == "--draft-dir")
        draft_dir = argv[i];
      else if (opt == "--golden-file")
        golden = argv[i];
      else
        throw std::runtime_error("unknown option " + std::string(opt));
    }
    TempDir temp;
    TestFile(temp.dir / "test.safetensors");
    auto config = TestConfig(temp.dir / "config.json");
    TestBadWeights(temp.dir);
    Cuda(cudaFree(nullptr));
    TestFixedSnapshot();
    TestArenas(config);
    if (dir) TestModel(dir, draft_dir);
    if (golden) {
      auto file = SafetensorsFile::Open(golden);
      Require(!file.tensors().empty(), "empty golden file");
      std::cout << "golden tensors=" << file.tensors().size() << " file_B=" << file.file_size()
                << " payload_B=" << file.payload_bytes() << "\n";
    }
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << ex.what() << '\n';
    return 1;
  }
}
