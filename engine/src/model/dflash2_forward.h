#pragma once
#include "loader/model_views.h"
#include "ops/dflash2_ops.h"
#include "ops/gemm_cublas.h"

struct DFlash2StoreParams;
struct DFlash2Fp8StoreParams;

namespace flint {
class InklingRunner;
struct DFlash2Capture {
  // Optional teacher-forcing for layer-local error measurement. Capture the
  // computed output before substituting the next layer's reference input.
  const void* reference_layer_out[5]{};
  void *embed_block{}, *layer_out[5]{}, *head_hidden{};
  float *unary{}, *scores{};
};
class DFlash2Runner {
 public:
  static constexpr size_t kScratchBytes = 16ull << 20;
  static ScratchArenaView ReserveScratch(ScratchArenaView& shared);
  DFlash2Runner(const ModelWeightsView&, const KvStateArenaView&, ScratchArenaView, cudaStream_t,
                const InklingRunner* target = nullptr);
  ~DFlash2Runner();
  DFlash2Runner(const DFlash2Runner&) = delete;
  DFlash2Runner& operator=(const DFlash2Runner&) = delete;
  // Graph callers may supply the ring position and live row count on device
  // for a fixed shape of up to eight rows. taps covers the full shape.
  bool StoreContextKv(const void* taps, uint32_t tokens, uint32_t pos,
                      const int32_t* d_pos = nullptr, const int32_t* d_count = nullptr);
  void EnqueueStoreContextDevice(const void* taps, uint32_t len, const int32_t* d_pos,
                                 const int32_t* d_accepted_draft, const int32_t* d_error_code,
                                 const SpecAcceptPath* path = nullptr);
  void MarkInGraphStored(const void* taps, uint32_t pos, uint32_t committed);
  void ClearStoredContext() { stored_.taps = nullptr; }
  void EnqueueBlock() { EnqueueBlockAt(spec_); }
  void EnqueueBlockAt(const ForwardDraftSpec* spec, SpecTreeMeta* tree = nullptr) {
    RunBlock(spec, nullptr, tree);
  }
  static void EnqueueBlockPair(DFlash2Runner& a, DFlash2Runner& b, const ForwardDraftSpec* spec_a,
                               const ForwardDraftSpec* spec_b, SpecTreeMeta* tree_a = nullptr,
                               SpecTreeMeta* tree_b = nullptr);
  void DraftDevice(const ForwardDraftSpec&);
  [[nodiscard]] const ForwardDraftSpec* device_spec() const { return spec_; }
  [[nodiscard]] const ForwardDraftResult* device_result() const { return result_; }
  void Draft(const ForwardDraftSpec&, ForwardDraftResult&, DFlash2Capture* = nullptr);

 private:
  DFlash2Fp8StoreParams Fp8Store(const DFlash2StoreParams&) const;
  void EnqueueSmallStore(DFlash2StoreParams params, const void* taps,
                         const SpecAcceptPath* path = nullptr);
  struct {
    const void* taps{};
    uint32_t pos{}, committed{};
    uint64_t generation{};
  } stored_;
  const InklingRunner* target_;
  void EnqueueDraft(const ForwardDraftSpec&, DFlash2Capture*);
  void RunBlock(const ForwardDraftSpec*, DFlash2Capture*, SpecTreeMeta* tree = nullptr);
  DraftKv Cache(int layer) const;
  const ModelWeightsView& w_;
  const KvStateArenaView& kv_;
  ScratchArenaView scratch_;
  Gemm gemm_;
  ForwardDraftSpec* spec_;
  ForwardDraftResult* result_;
  cudaGraphExec_t graph_{};
};
}  // namespace flint
