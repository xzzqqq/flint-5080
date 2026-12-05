#pragma once

#include <array>
#include <memory>
#include <span>

#include "model/dflash2_forward.h"
#include "model/forward_types.h"

namespace flint {
class C2BatchRunner {
 public:
  struct ArOutput {
    int32_t token;
    std::span<const float> logits;  // Valid until the next step.
  };
  static size_t SpecScratchBytes(uint32_t verify_len);
  C2BatchRunner(const ModelWeightsView&, std::array<KvStateArenaView, 2>,
                std::array<DFlash2Runner*, 2>, ScratchArenaView scratch, float* device_logits,
                cudaStream_t, bool match_batched_reductions);
  ~C2BatchRunner();
  std::array<SpecVerifyOutput, 2> RunSpecRound(const std::array<SpecVerifyInput, 2>&,
                                               std::array<SpecSampleMode, 2>, uint32_t verify_len,
                                               bool use_cuda_graph);
  void RollbackShortened(int slot, uint32_t pos, uint32_t len, uint32_t committed,
                         uint32_t graph_committed);
  std::array<ArOutput, 2> RunArStep(std::array<int32_t, 2>, std::array<uint32_t, 2>,
                                    std::array<bool, 2> need_logits, bool use_cuda_graph);
  [[nodiscard]] ForwardGraphStats graph_stats() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
}  // namespace flint
