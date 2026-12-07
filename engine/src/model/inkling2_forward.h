#pragma once
#include <cuda_runtime_api.h>

#include <memory>

#include "model/forward_types.h"
#include "ops/spec_tree.h"
namespace flint {
class InklingRunner {
 public:
  InklingRunner(const ModelWeightsView&, const KvStateArenaView&, ScratchArenaView, cudaStream_t,
                bool match_batched_reductions = false);
  ~InklingRunner();
  ForwardRunResult Run(const ForwardRunSpec&, const ForwardOptions&,
                       const ForwardCapture* = nullptr);
  ForwardRunResult RunAsync(const ForwardRunSpec&, const ForwardOptions&);
  [[nodiscard]] cudaStream_t stream() const;
  [[nodiscard]] bool match_batched_reductions() const;
  [[nodiscard]] ScratchArenaView scratch_tail() const;
  ForwardRunResult RunVerify(ForwardRunSpec, const ForwardOptions& = {}, bool device_only = false);
  void SetMoeCapture(int* device_ids, unsigned width);
  void PrepareInGraphVerify(uint32_t pos, uint32_t len);
  bool RollbackInGraphVerify(uint32_t pos, uint32_t len, uint32_t committed,
                             uint32_t graph_committed, const SpecAcceptPath* host_path = nullptr);
  void BeginExternalVerify(uint32_t pos, uint32_t len);
  void CancelExternalVerify();
  void EnqueueVerifyBody(ForwardRunSpec spec, const ForwardOptions&, const int32_t* d_pos,
                         const SpecTreeMeta* tree = nullptr);
  void EnqueueCommitDevice(uint32_t len, const int32_t* d_pos, const int32_t* d_accepted_draft,
                           const int32_t* d_error_code, const SpecAcceptPath* path = nullptr);
  void MarkInGraphCommitted(uint32_t pos, uint32_t len, uint32_t committed);
  [[nodiscard]] uint64_t forward_generation() const;
  bool CommitVerify(uint32_t pos_offset, uint32_t verify_len, uint32_t accepted_len,
                    const SpecAcceptPath* path = nullptr);
  [[nodiscard]] ForwardGraphStats graph_stats() const;

 private:
  ForwardRunResult Enqueue(const ForwardRunSpec&, const ForwardOptions&, const ForwardCapture*,
                           bool device_only);
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
}  // namespace flint
