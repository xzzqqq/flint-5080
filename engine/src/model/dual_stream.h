#pragma once

#include "common/cuda_check.h"

namespace flint {
// Runner-owned resources can be reused once the preceding join is enqueued.
class DualStream {
 public:
  DualStream() {
    try {
      CheckCuda(cudaStreamCreateWithFlags(&aux_, cudaStreamNonBlocking));
      CheckCuda(cudaEventCreateWithFlags(&fork_ev_, cudaEventDisableTiming));
      CheckCuda(cudaEventCreateWithFlags(&join_ev_, cudaEventDisableTiming));
    } catch (...) {
      Destroy();
      throw;
    }
  }
  ~DualStream() { Destroy(); }
  DualStream(const DualStream&) = delete;
  DualStream& operator=(const DualStream&) = delete;

  cudaStream_t aux() const { return aux_; }
  void Fork(cudaStream_t primary) {
    CheckCuda(cudaEventRecord(fork_ev_, primary));
    CheckCuda(cudaStreamWaitEvent(aux_, fork_ev_, 0));
  }
  cudaError_t Join(cudaStream_t primary) noexcept {
    auto err = cudaEventRecord(join_ev_, aux_);
    return err == cudaSuccess ? cudaStreamWaitEvent(primary, join_ev_, 0) : err;
  }

  class Branch {
   public:
    Branch(DualStream* streams, cudaStream_t primary) : streams_(streams), primary_(primary) {
      if (streams_) streams_->Fork(primary_);
    }
    ~Branch() {
      if (streams_) streams_->Join(primary_);
    }
    Branch(const Branch&) = delete;
    Branch& operator=(const Branch&) = delete;
    void Join() {
      if (streams_) CheckCuda(streams_->Join(primary_));
      streams_ = nullptr;
    }

   private:
    DualStream* streams_;
    cudaStream_t primary_;
  };

 private:
  void Destroy() noexcept {
    if (join_ev_) cudaEventDestroy(join_ev_);
    if (fork_ev_) cudaEventDestroy(fork_ev_);
    if (aux_) cudaStreamDestroy(aux_);
  }
  cudaStream_t aux_{};
  cudaEvent_t fork_ev_{}, join_ev_{};
};
}  // namespace flint
