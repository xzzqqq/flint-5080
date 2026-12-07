#include "loader/arenas.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <functional>
#include <optional>
#include <stdexcept>
#include <unordered_map>

#include "common/cuda_check.h"
#include "loader/kv_layout.h"
#include "loader/safetensors.h"
#include "ops/dflash2_q4_ops.h"
#include "ops/unembed_q2_ops.h"

namespace flint {
DeviceBuffer AllocateDeviceBuffer(size_t bytes) {
  void* ptr = nullptr;
  CheckCuda(cudaMalloc(&ptr, bytes), "allocate device arena");
  return DeviceBuffer(ptr);
}

namespace {
using D = TensorDType;
using Shape = std::vector<int64_t>;
constexpr size_t kAlignment = 256;
size_t Align(size_t offset) { return (offset + kAlignment - 1) & ~(kAlignment - 1); }

// Enumerate the model once. An empty setter denotes a host-only codebook marker.
struct Binding {
  D dtype;
  Shape shape;
  std::function<void(const void*)> set;
  bool streamed = false;
};
using Schema = std::unordered_map<std::string, Binding>;
class Fields {
 public:
  Fields(Schema& schema, std::string prefix) : schema_(schema), prefix_(std::move(prefix)) {}
  template <class T>
  void Add(const std::string& name, D dtype, Shape shape, const T*& dst) {
    Insert(name, {dtype, std::move(shape),
                  [&dst](const void* address) { dst = static_cast<const T*>(address); }});
  }
  void Dense(const SafetensorsFile& file, const std::string& name, uint32_t n, uint32_t k, bool fp8,
             const void*& bf16, Fp8MatrixView& packed) {
    if (!fp8) {
      Add(name, D::kBF16, {n, k}, bf16);
      return;
    }
    Fp8(file, name, n, k, packed);
  }
  void Fp8(const SafetensorsFile& file, const std::string& name, uint32_t n, uint32_t k,
           Fp8MatrixView& packed) {
    const auto scale_name = name + "_scale";
    const auto* scales = file.Find(prefix_ + scale_name);
    if (!scales || scales->dtype != D::kF32 || scales->shape.size() != 2 || scales->shape[0] != n ||
        scales->shape[1] <= 0 || k % scales->shape[1] != 0)
      throw std::runtime_error("invalid FP8 scale " + prefix_ + scale_name);
    const auto block = k / scales->shape[1];
    if (block != 64 && block != 128)
      throw std::runtime_error("unsupported FP8 block size for " + prefix_ + name);
    packed = {.k = k, .n = n, .block_k = static_cast<uint16_t>(block)};
    Add(name, D::kF8E4M3, {n, k}, packed.data);
    Add(scale_name, D::kF32, {n, k / block}, packed.scale);
  }
  uint16_t ValidateFp8Only(const SafetensorsFile& file, const std::string& name, uint32_t n,
                           uint32_t k) {
    const auto scale_name = name + "_scale";
    const auto* scales = file.Find(prefix_ + scale_name);
    if (!scales || scales->dtype != D::kF32 || scales->shape.size() != 2 || scales->shape[0] != n ||
        scales->shape[1] <= 0 || k % scales->shape[1] != 0)
      throw std::runtime_error("invalid FP8 scale " + prefix_ + scale_name);
    const auto block = k / scales->shape[1];
    if (block != 64 && block != 128)
      throw std::runtime_error("unsupported FP8 block size for " + prefix_ + name);
    Insert(name, {D::kF8E4M3, {n, k}, {}, true});
    Insert(scale_name, {D::kF32, {n, k / block}, {}, true});
    return static_cast<uint16_t>(block);
  }
  void Matrix(const std::string& name, uint32_t k, uint32_t n, uint8_t k2, Exl3MatrixView& dst,
              bool segmented = false) {
    dst.k = k;
    dst.n = n;
    dst.k2 = k2;
    dst.trellis_segmented = segmented;
    Add(name + ".trellis", D::kI16,
        segmented ? Shape{12, n / 16, k2 == 12 ? k / 768 : 3, 4 * k2, k2 == 12 ? 4 : k / 576, 2}
                  : Shape{k / 16, n / 16, 8 * k2},
        dst.trellis);
    Add(name + ".suh", D::kF16, {k}, dst.suh);
    Add(name + ".svh", D::kF16, {n}, dst.svh);
    Insert(name + ".mul1", {D::kI32, {}, {}});
  }

 private:
  void Insert(const std::string& name, Binding binding) {
    if (!schema_.emplace(prefix_ + name, std::move(binding)).second)
      throw std::logic_error("duplicate model binding " + prefix_ + name);
  }
  Schema& schema_;
  std::string prefix_;
};

bool IsFp8(const SafetensorsFile& file, const char* name) {
  const auto* entry = file.Find(name);
  return entry && entry->dtype == D::kF8E4M3;
}

Schema WeightSchema(const SafetensorsFile& file, ModelWeightsView& model, bool segmented,
                    bool attention) {
  Schema schema;
  Fields global(schema, "model.llm.");
  global.Add("embed.weight", D::kBF16, {model::kVocabSize, model::kHiddenSize}, model.embed_weight);
  global.Add("embed_norm.weight", D::kBF16, {model::kHiddenSize}, model.embed_norm_weight);
  global.Add("norm.weight", D::kBF16, {model::kHiddenSize}, model.final_norm_weight);
  global.Dense(file, "unembed.weight", model::kVocabSize, model::kHiddenSize,
               IsFp8(file, "model.llm.unembed.weight"), model.unembed_weight, model.unembed_fp8);
  global.Add("attn_res.output_query", D::kF32, {model::kHiddenSize}, model.output_query);
  global.Add("middle_cycle_cross_pass_queries", D::kF32,
             {2 * (model::kLoopCoreEnd - model::kLoopCoreStart), model::kHiddenSize},
             model.cross_pass_queries);
  global.Add("middle_cycle_cross_pass_kv_queries", D::kF32,
             {2 * (model::kLoopCoreEnd - model::kLoopCoreStart), model::kHiddenSize},
             model.cross_pass_kv_queries);
  for (unsigned i = 0; i < model::kNumPhysicalLayers; ++i) {
    auto& layer = model.layers[i];
    layer.is_full_attention = model.config.is_full_layer[i];
    layer.is_loop_layer = i >= model.config.loop_core_start && i < model.config.loop_core_end;
    const auto id = std::to_string(i);
    Fields f(schema, "model.llm.layers." + id + ".");
    if (layer.is_full_attention) {
      f.Add("q_input_norm.weight", D::kBF16, {model::kHiddenSize}, layer.q_input_norm);
      f.Add("k_input_norm.weight", D::kBF16, {model::kHiddenSize}, layer.k_input_norm);
      f.Add("v_input_norm.weight", D::kBF16, {model::kHiddenSize}, layer.v_input_norm);
      f.Add("attn.k_sconv.static_w", D::kBF16, {model::kSconvKernelSize, model::kKvDim},
            layer.k_static_w);
      f.Add("attn.v_sconv.static_w", D::kBF16, {model::kSconvKernelSize, model::kKvDim},
            layer.v_static_w);
      f.Add("attn.k_sconv.weight_proj", D::kBF16, {model::kDynConvProjDim, model::kHiddenSize},
            layer.k_weight_proj);
      f.Add("attn.v_sconv.weight_proj", D::kBF16, {model::kDynConvProjDim, model::kHiddenSize},
            layer.v_weight_proj);
    } else {
      f.Add("attn_norm.weight", D::kBF16, {model::kHiddenSize}, layer.attn_norm);
      f.Add("attn.k_sconv.weight", D::kBF16, {model::kKvDim, 1, model::kSconvKernelSize},
            layer.k_sconv);
      f.Add("attn.v_sconv.weight", D::kBF16, {model::kKvDim, 1, model::kSconvKernelSize},
            layer.v_sconv);
    }
    f.Add("mlp_norm.weight", D::kBF16, {model::kHiddenSize}, layer.mlp_norm);
    f.Add("attn_sconv.weight", D::kBF16, {model::kHiddenSize, 1, model::kSconvKernelSize},
          layer.attn_sconv);
    f.Add("mlp_sconv.weight", D::kBF16, {model::kHiddenSize, 1, model::kSconvKernelSize},
          layer.mlp_sconv);
    f.Add("attn.wr_du.weight", D::kBF16, {model::kRelProjDim, model::kHiddenSize}, layer.wr_du);
    f.Add("attn.rel_logits_proj.proj", D::kBF16, {model::kRelDim, model::kRelExtent},
          layer.rel_logits_proj);
    f.Add("attn.q_l2_clip.scale", D::kBF16, {model::kNumQHeads, model::kHeadDim},
          layer.q_l2_clip_scale);
    f.Add("attn.rel_l2_clip.scale", D::kBF16, {model::kNumQHeads, model::kRelDim},
          layer.rel_l2_clip_scale);
    f.Add("attn.attn_sink_proj.weight", D::kBF16, {model::kNumQHeads, model::kHiddenSize},
          layer.attn_sink_proj);
    if (i > 0)
      global.Add("attn_res.attn_queries." + std::to_string(i - 1), D::kF32,
                 layer.is_full_attention ? Shape{3, model::kHiddenSize} : Shape{model::kHiddenSize},
                 layer.attn_query);
    global.Add("attn_res.mlp_queries." + id, D::kF32, {model::kHiddenSize}, layer.mlp_query);
    f.Add("mlp.gate.weight", D::kBF16, {model::kNumExperts, model::kHiddenSize},
          layer.router_weight);
    f.Add("mlp.gate.bias", D::kF32, {model::kNumExperts}, layer.router_bias);
    Fields attn(schema, id + ".self_attn.");
    attn.Matrix("q_proj.linear", model::kHiddenSize, model::kQDim, 12, layer.q_proj, attention);
    attn.Matrix("k_proj.linear", model::kHiddenSize, model::kKvDim, 12, layer.k_proj, attention);
    attn.Matrix("v_proj.linear", model::kHiddenSize, model::kKvDim, 12, layer.v_proj, attention);
    attn.Matrix("o_proj.gate_proj", model::kHiddenSize, model::kQDim, 12, layer.o_gate_proj,
                attention);
    attn.Matrix("o_proj.linear", model::kQDim, model::kHiddenSize, 12, layer.o_proj, attention);
    Fields experts(schema, id + ".experts.");
    for (int j = 0; j < model::kNumExperts; ++j) {
      experts.Matrix("gate_up_proj." + std::to_string(j), model::kHiddenSize, model::kGateUpSize,
                     6 + j % 2, layer.gate_up_proj[j], segmented);
      experts.Matrix("down_proj." + std::to_string(j), model::kIntermediateSize, model::kHiddenSize,
                     6 + j % 2, layer.down_proj[j], segmented);
    }
    if (layer.is_loop_layer) {
      const char* names[] = {"attn", "k", "v", "mlp"};
      for (size_t j = 0; j < std::size(names); ++j) {
        auto prefix = std::string("controllers.") + names[j] + ".";
        auto& ctl = layer.controllers[j];
        f.Add(prefix + "down_weight", D::kBF16, {model::kLoopGateRank, model::kMessageGateInDim},
              ctl.down_weight);
        f.Add(prefix + "forget_weight", D::kBF16, {model::kHiddenSize, model::kLoopGateRank},
              ctl.forget_weight);
        f.Add(prefix + "gain_weight", D::kBF16, {model::kHiddenSize, model::kLoopGateRank},
              ctl.gain_weight);
      }
    }
  }
  return schema;
}

struct StreamQ4Spec {
  std::string name;
  uint32_t n, k;
  uint16_t block_k;
  Q4MatrixView* dst;
};

Schema DraftSchema(const SafetensorsFile& file, DraftWeightsView& w,
                   std::vector<StreamQ4Spec>& streamed_q4) {
  Schema schema;
  Fields f(schema, "");
  w.weights_fp8 = IsFp8(file, "fc.weight");
  f.Dense(file, "fc.weight", 2304, 9216, w.weights_fp8, w.fc, w.fc_fp8);
  if (file.Find("unembed.weight"))
    f.Fp8(file, "unembed.weight", model::kVocabSize, model::kHiddenSize, w.unembed_fp8);
  f.Add("hidden_norm.weight", D::kBF16, {2304}, w.hidden_norm);
  f.Add("norm.weight", D::kBF16, {2304}, w.norm);
  f.Add("candidate_selector.hidden_projection.weight", D::kBF16, {256, 2304}, w.projection);
  f.Add("candidate_selector.predecessor_codebook", D::kBF16, {201024, 256}, w.predecessor);
  f.Add("candidate_selector.successor_codebook", D::kBF16, {201024, 256}, w.successor);
  for (int i = 0; i < 5; ++i) {
    const auto prefix = "layers." + std::to_string(i) + ".";
    Fields layer(schema, prefix);
    auto& l = w.layers[i];
    auto& ql = w.layers_q4[i];
    auto stream_or_bf16 = [&](const std::string& rel, uint32_t n, uint32_t k, const void*& bf16,
                              Q4MatrixView& q4_dst) {
      if (!w.weights_fp8) {
        layer.Add(rel, D::kBF16, {n, k}, bf16);
      } else {
        uint16_t blk = layer.ValidateFp8Only(file, rel, n, k);
        streamed_q4.push_back({prefix + rel, n, k, blk, &q4_dst});
      }
    };
    layer.Add("attention_conv.base_kernel", D::kBF16, {2, 2, 2304}, l.attention_base);
    layer.Add("attention_conv.kernel_projection.weight", D::kBF16, {576, 2304}, l.attention_kernel);
    layer.Add("mlp_conv.base_kernel", D::kBF16, {2, 2, 2304}, l.mlp_base);
    layer.Add("mlp_conv.kernel_projection.weight", D::kBF16, {576, 2304}, l.mlp_kernel);
    layer.Add("input_layernorm.weight", D::kBF16, {2304}, l.input_layernorm);
    layer.Add("post_attention_layernorm.weight", D::kBF16, {2304}, l.post_attention_layernorm);
    stream_or_bf16("self_attn.q_proj.weight", 4096, 2304, l.q_proj, ql.q_proj);
    layer.Dense(file, "self_attn.k_proj.weight", 1024, 2304, w.weights_fp8, l.k_proj, l.k_proj_fp8);
    layer.Dense(file, "self_attn.v_proj.weight", 1024, 2304, w.weights_fp8, l.v_proj, l.v_proj_fp8);
    stream_or_bf16("self_attn.o_proj.weight", 2304, 4096, l.o_proj, ql.o_proj);
    layer.Add("self_attn.q_norm.weight", D::kBF16, {128}, l.q_norm);
    layer.Add("self_attn.k_norm.weight", D::kBF16, {128}, l.k_norm);
    stream_or_bf16("mlp.gate_proj.weight", 6912, 2304, l.gate_proj, ql.gate_proj);
    stream_or_bf16("mlp.up_proj.weight", 6912, 2304, l.up_proj, ql.up_proj);
    stream_or_bf16("mlp.down_proj.weight", 2304, 6912, l.down_proj, ql.down_proj);
  }
  return schema;
}

struct Copy {
  std::span<const std::byte> source;
  size_t offset;
  std::function<void(const void*)> set;
};
void PlanWeights(const SafetensorsFile& file, ModelWeightsView& model, Schema schema,
                 std::vector<Copy>& plan) {
  static_assert(std::endian::native == std::endian::little);

  for (const auto& tensor : file.tensors()) {
    auto node = schema.extract(tensor.name);
    if (node.empty()) throw std::runtime_error("unexpected tensor " + tensor.name);
    auto& binding = node.mapped();
    if (binding.dtype != tensor.dtype || binding.shape != tensor.shape)
      throw std::runtime_error("wrong dtype or shape for " + tensor.name);
    auto bytes = file.Bytes(tensor);
    if (binding.set) {
      size_t offset = Align(model.arena_bytes);
      plan.push_back({bytes, offset, std::move(binding.set)});
      model.arena_bytes = offset + bytes.size();
    } else if (!binding.streamed) {
      uint32_t magic;
      std::memcpy(&magic, bytes.data(), sizeof(magic));
      if (magic != FLINT_EXL3_MUL1_MAGIC)
        throw std::runtime_error("bad mul1 magic for " + tensor.name);
      ++model.verified_mul1_count;
    }
  }
  if (!schema.empty()) throw std::runtime_error("missing tensor " + schema.begin()->first);
}

constexpr size_t kExpertCount = FLINT_NUM_PHYSICAL_LAYERS * 2 * FLINT_NUM_EXPERTS;

std::vector<Exl3ExpertDesc> BuildExpertTable(const ModelWeightsView& model) {
  std::vector<Exl3ExpertDesc> table;
  table.reserve(kExpertCount);
  for (const auto& layer : model.layers)
    for (auto projection : {std::span(layer.gate_up_proj), std::span(layer.down_proj)})
      for (const auto& matrix : projection) {
        if (matrix.k2 != 6 && matrix.k2 != 7)
          throw std::runtime_error("unsupported EXL3 expert bitrate");
        table.push_back(
            {matrix.trellis, matrix.suh, matrix.svh, matrix.k2, matrix.trellis_segmented});
      }
  return table;
}

struct Event {
  cudaEvent_t event{};
  Event() { CheckCuda(cudaEventCreate(&event), "create transfer event"); }
  ~Event() { cudaEventDestroy(event); }
};

float Upload(const std::vector<Copy>& plan, std::byte* device, cudaStream_t stream) {
  constexpr size_t capacity = 64ull << 20;
  void* host;
  CheckCuda(cudaMallocHost(&host, capacity), "allocate pinned staging buffer");
  std::unique_ptr<void, decltype(&cudaFreeHost)> staging(host, cudaFreeHost);
  auto* buffer = static_cast<std::byte*>(host);
  size_t sent = 0, used = 0;
  float elapsed = 0;
  Event start, finish;
  auto flush = [&] {
    CheckCuda(cudaEventRecord(start.event, stream), "record transfer start");
    CheckCuda(cudaMemcpyAsync(device + sent, buffer, used, cudaMemcpyHostToDevice, stream),
              "upload weights");
    CheckCuda(cudaEventRecord(finish.event, stream), "record transfer finish");
    CheckCuda(cudaEventSynchronize(finish.event), "wait for staging buffer");
    float ms;
    CheckCuda(cudaEventElapsedTime(&ms, start.event, finish.event), "measure transfer");
    elapsed += ms;
    sent += used;
    used = 0;
  };
  for (const auto& copy : plan) {
    // Each staging chunk starts on a 256-byte boundary, so the padding always fits.
    size_t pad = copy.offset - (sent + used);
    std::memset(buffer + used, 0, pad);
    used += pad;
    auto source = copy.source;
    while (!source.empty()) {
      size_t n = std::min(source.size(), capacity - used);
      std::memcpy(buffer + used, source.data(), n);
      used += n;
      source = source.subspan(n);
      if (used == capacity) flush();
    }
  }
  if (used) flush();
  return elapsed;
}

}  // namespace

WeightsArena WeightsArena::Load(const std::filesystem::path& dir, cudaStream_t stream,
                                const std::filesystem::path& draft_dir) {
  WeightsArena result;
  auto& view = result.view_;
  view.config = LoadModelConfig(dir / "config.json");
  auto file = SafetensorsFile::Open(dir / "model.safetensors");
  const auto& metadata = file.metadata();
  auto tag = metadata.find("layout_tag");
  bool attention = tag != metadata.end() && tag->second == "moe_attn_segmented";
  bool segmented = attention || (tag != metadata.end() && tag->second == "moe_gate_k12_down_k6");
  if (tag != metadata.end() && tag->second != "raw_exl3" && !segmented)
    throw std::runtime_error("unsupported weight layout_tag: " + tag->second);
  std::vector<Copy> plan;
  PlanWeights(file, view, WeightSchema(file, view, segmented, attention), plan);
  view.mapped_tensor_count = file.tensors().size();
  std::optional<SafetensorsFile> draft;
  std::vector<StreamQ4Spec> streamed_q4;
  if (!draft_dir.empty()) {
    view.config.draft = LoadDraftConfig(draft_dir / "config.json");
    view.config.has_draft = 1;
    draft.emplace(SafetensorsFile::Open(draft_dir / "model.safetensors"));
    PlanWeights(*draft, view, DraftSchema(*draft, view.draft, streamed_q4), plan);
    view.has_draft = 1;
    view.mapped_tensor_count += draft->tensors().size();
  }
  const bool build_q2 = view.has_draft && (view.draft.unembed_fp8.n || view.unembed_fp8.n);
  size_t q2_data_off = 0, q2_scale_off = 0;
  if (build_q2) {
    q2_data_off = Align(view.arena_bytes);
    view.arena_bytes =
        q2_data_off + flint_unembed_q2_data_bytes(model::kVocabSize, model::kHiddenSize);
    q2_scale_off = Align(view.arena_bytes);
    view.arena_bytes =
        q2_scale_off + flint_unembed_q2_scale_bytes(model::kVocabSize, model::kHiddenSize);
  }
  const bool build_q4 = view.has_draft && view.draft.weights_fp8;
  struct Q4Slot {
    const Fp8MatrixView* src;
    Q4MatrixView* dst;
    size_t data_off, scale_off;
  };
  struct StreamQ4Slot {
    StreamQ4Spec spec;
    size_t data_off, scale_off;
  };
  std::vector<Q4Slot> q4_slots;
  std::vector<StreamQ4Slot> stream_q4_slots;
  if (build_q4) {
    auto alloc_q4 = [&](int n, int k) -> std::pair<size_t, size_t> {
      size_t d_off = Align(view.arena_bytes);
      view.arena_bytes = d_off + flint_q4_data_bytes(n, k);
      size_t s_off = Align(view.arena_bytes);
      view.arena_bytes = s_off + flint_q4_scale_bytes(n, k);
      return {d_off, s_off};
    };
    for (int i = 0; i < 5; ++i) {
      const auto& fl = view.draft.layers[i];
      auto& ql = view.draft.layers_q4[i];
      auto [kd, ks] = alloc_q4(int(fl.k_proj_fp8.n), int(fl.k_proj_fp8.k));
      q4_slots.push_back({&fl.k_proj_fp8, &ql.k_proj, kd, ks});
      auto [vd, vs] = alloc_q4(int(fl.v_proj_fp8.n), int(fl.v_proj_fp8.k));
      q4_slots.push_back({&fl.v_proj_fp8, &ql.v_proj, vd, vs});
    }
    for (const auto& s : streamed_q4) {
      auto [d_off, s_off] = alloc_q4(int(s.n), int(s.k));
      stream_q4_slots.push_back({s, d_off, s_off});
    }
  }
  const size_t table_offset = Align(view.arena_bytes);
  view.arena_bytes = table_offset + kExpertCount * sizeof(Exl3ExpertDesc);
  result.allocation_ = AllocateDeviceBuffer(view.arena_bytes);
  view.arena_base = result.allocation_.get();
  auto* base = static_cast<std::byte*>(view.arena_base);
  for (const auto& copy : plan) copy.set(base + copy.offset);
  const auto table = BuildExpertTable(view);
  view.expert_table = reinterpret_cast<const Exl3ExpertDesc*>(base + table_offset);
  result.transfer_ms_ = Upload(plan, base, stream);
  CheckCuda(cudaMemcpyAsync(base + table_offset, table.data(),
                            table.size() * sizeof(Exl3ExpertDesc), cudaMemcpyHostToDevice, stream),
            "upload expert table");
  if (build_q2) {
    const auto src = view.draft.unembed_fp8.data ? view.draft.unembed_fp8 : view.unembed_fp8;
    void* q2_data = base + q2_data_off;
    void* q2_scale = base + q2_scale_off;
    CheckCuda(flint_unembed_q2_build_from_fp8(src, q2_data, q2_scale, stream),
              "build draft unembed q2");
    CheckCuda(cudaStreamSynchronize(stream), "sync draft unembed q2");
    view.draft.unembed_q2 = {q2_data, static_cast<const uint32_t*>(q2_scale), int32_t(src.n),
                             int32_t(src.k)};
  }
  if (build_q4) {
    for (const auto& slot : q4_slots) {
      void* d_ptr = base + slot.data_off;
      void* s_ptr = base + slot.scale_off;
      CheckCuda(flint_q4_build_from_fp8(*slot.src, d_ptr, s_ptr, stream), "build draft q4");
      *slot.dst = {d_ptr, static_cast<const uint32_t*>(s_ptr), int32_t(slot.src->n),
                   int32_t(slot.src->k)};
    }
    if (!stream_q4_slots.empty()) {
      size_t max_stage = 0;
      for (const auto& sl : stream_q4_slots) {
        size_t w_bytes = size_t(sl.spec.n) * sl.spec.k;
        size_t s_bytes = size_t(sl.spec.n) * (sl.spec.k / sl.spec.block_k) * sizeof(float);
        max_stage = std::max(max_stage, Align(w_bytes) + s_bytes);
      }
      auto stage = AllocateDeviceBuffer(max_stage);
      auto* stage_base = static_cast<std::byte*>(stage.get());
      for (const auto& sl : stream_q4_slots) {
        const auto* wt = draft->Find(sl.spec.name);
        const auto* st = draft->Find(sl.spec.name + "_scale");
        auto wb = draft->Bytes(*wt);
        auto sb = draft->Bytes(*st);
        size_t s_off = Align(wb.size());
        CheckCuda(cudaMemcpyAsync(stage_base, wb.data(), wb.size(), cudaMemcpyHostToDevice, stream),
                  "stage draft fp8 weight");
        CheckCuda(cudaMemcpyAsync(stage_base + s_off, sb.data(), sb.size(), cudaMemcpyHostToDevice,
                                  stream),
                  "stage draft fp8 scale");
        Fp8MatrixView staged{.data = reinterpret_cast<const uint8_t*>(stage_base),
                             .scale = reinterpret_cast<const float*>(stage_base + s_off),
                             .k = sl.spec.k,
                             .n = sl.spec.n,
                             .block_k = sl.spec.block_k};
        void* d_ptr = base + sl.data_off;
        void* s_ptr = base + sl.scale_off;
        CheckCuda(flint_q4_build_from_fp8(staged, d_ptr, s_ptr, stream), "build streamed draft q4");
        *sl.spec.dst = {d_ptr, static_cast<const uint32_t*>(s_ptr), int32_t(sl.spec.n),
                        int32_t(sl.spec.k)};
      }
      CheckCuda(cudaStreamSynchronize(stream), "sync streamed draft q4");
    } else {
      CheckCuda(cudaStreamSynchronize(stream), "sync draft q4");
    }
    view.draft.weights_q4 = 1;
  }
  if (!build_q2 && !build_q4) CheckCuda(cudaStreamSynchronize(stream), "sync expert table");
  return result;
}

uint32_t KvStateArena::MaxFullSeqLenForBudget(const ModelConfig& c, size_t budget, bool with_draft,
                                              FlintKvFormat full_kv_format,
                                              uint32_t num_fixed_slots) {
  if (num_fixed_slots != 1 && num_fixed_slots != 2)
    throw std::invalid_argument("invalid fixed slot count");
  auto l = ComputeKvArenaSizes(c, with_draft, full_kv_format);
  if (budget < num_fixed_slots * l.Fixed()) return 0;
  size_t available = budget - num_fixed_slots * l.Fixed();
  uint32_t tokens = std::min<size_t>(UINT32_MAX, available / l.per_token);
  // The unpadded byte rate gives an upper bound. Only the last few rows can overlap padding.
  while (l.FullBytes(tokens) > available) --tokens;
  return tokens;
}
KvStateArena KvStateArena::Allocate(const ModelConfig& c, uint32_t tokens, bool with_draft,
                                    FlintKvFormat full_kv_format, uint32_t num_fixed_slots) {
  if (num_fixed_slots != 1 && num_fixed_slots != 2)
    throw std::invalid_argument("invalid fixed slot count");
  if (!tokens) throw std::invalid_argument("empty full KV context");
  auto l = ComputeKvArenaSizes(c, with_draft, full_kv_format);
  KvStateArena result;
  auto& v = result.view_;
  v.full_kv_format = full_kv_format;
  size_t full_bytes = l.FullBytes(tokens);
  result.num_fixed_slots_ = num_fixed_slots;
  result.fixed_bytes_ = l.Fixed();
  v.arena_bytes = num_fixed_slots * l.Fixed() + full_bytes;
  result.allocation_ = AllocateDeviceBuffer(v.arena_bytes);
  auto* base = static_cast<std::byte*>(result.allocation_.get());
  v.arena_base = v.swa_kv = base;
  // Preserve the original single-slot layout used by forge snapshots.
  v.full_kv = base + (num_fixed_slots == 1 ? l.swa : num_fixed_slots * l.Fixed());
  auto* conv = base + l.swa + (num_fixed_slots == 1 ? full_bytes : 0);
  v.kv_conv_state = reinterpret_cast<float*>(conv);
  v.sublayer_conv_state = reinterpret_cast<float*>(conv + l.kv_conv);
  if (with_draft) {
    v.has_draft_kv = 1;
    v.draft_swa_window = c.draft.sliding_window_size + c.draft.block_size;
    v.draft_swa_kv = conv + l.kv_conv + l.sublayer_conv;
  }
  v.max_full_seq_len = tokens;
  v.swa_window = c.sliding_window_size;
  v.num_swa_visits = model::kNumSwaVisits;
  v.num_full_visits = model::kNumFullVisits;
  v.num_total_visits = model::kNumLogicalVisits;
  v.num_kv_heads = c.num_key_value_heads;
  v.hidden_size = c.hidden_size;
  v.head_dim = c.head_dim;
  v.conv_state_len = c.sconv_kernel_size - 1;
  return result;
}
KvStateArenaView KvStateArena::slot_view(uint32_t fixed_slot, uint32_t token_offset,
                                         uint32_t capacity) const {
  if (!view_.arena_base || fixed_slot >= num_fixed_slots_ || token_offset % kNvfp4BlockTokens ||
      token_offset > view_.max_full_seq_len || capacity > view_.max_full_seq_len - token_offset)
    throw std::out_of_range("invalid KV slot window");
  auto kv = view_;
  size_t offset = fixed_slot * fixed_bytes_;
  kv.swa_kv = static_cast<std::byte*>(kv.swa_kv) + offset;
  kv.kv_conv_state += offset / sizeof(float);
  kv.sublayer_conv_state += offset / sizeof(float);
  if (kv.draft_swa_kv) kv.draft_swa_kv = static_cast<std::byte*>(kv.draft_swa_kv) + offset;
  kv.full_kv_token_offset = token_offset;
  kv.full_kv_visit_stride = view_.max_full_seq_len;
  kv.max_full_seq_len = capacity;
  return kv;
}
void KvStateArena::Reset(cudaStream_t stream) {
  CheckCuda(cudaMemsetAsync(view_.arena_base, 0, view_.arena_bytes, stream), "reset KV state");
}
ScratchArena ScratchArena::Allocate(size_t bytes) {
  if (!bytes) throw std::invalid_argument("empty scratch arena");
  ScratchArena result;
  result.allocation_ = AllocateDeviceBuffer(bytes);
  result.view_ = {result.allocation_.get(), bytes};
  return result;
}
}  // namespace flint
