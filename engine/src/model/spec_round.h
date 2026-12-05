#pragma once

#include "model/dflash2_forward.h"
#include "model/inkling2_forward.h"

namespace flint {
class SpeculativeRunner {
  struct Impl;

 public:
  SpeculativeRunner(const ModelWeightsView&, const KvStateArenaView&,
                    ScratchArenaView draft_scratch, InklingRunner&);
  ~SpeculativeRunner();
  DFlash2Runner& draft();
  ForwardSpecRoundResult Run(const ForwardSpecRoundSpec&, const ForwardOptions&);
  void CommitSync(uint32_t pos, uint32_t len, uint32_t committed, const void* taps);

  struct AsyncRound {
    SpecVerifyOutput output;
    uint32_t pos{}, len{};
    bool lookahead_launched{};
  };

  // Holds exclusive use of the runner and its rollback traces, including after the final wait.
  class AsyncSession {
   public:
    AsyncSession() = default;
    ~AsyncSession();
    AsyncSession(AsyncSession&& other) noexcept;
    AsyncSession& operator=(AsyncSession&& other) noexcept;
    AsyncSession(const AsyncSession&) = delete;
    AsyncSession& operator=(const AsyncSession&) = delete;

    [[nodiscard]] bool active() const { return runner_ != nullptr; }
    [[nodiscard]] AsyncRound Step(bool chain_next);
    void ExpectLookaheadSkipped();
    void RollbackShortened(uint32_t pos, uint32_t len, uint32_t committed,
                           uint32_t graph_committed);
    void DrainLookahead();

   private:
    friend class SpeculativeRunner;
    enum class AsyncState { kIdle, kOneInFlight, kTwoInFlight };
    AsyncSession(Impl& runner, uint32_t pos, uint32_t len);
    void Release() noexcept;
    SpecVerifyOutput WaitOldest();

    Impl* runner_{};
    AsyncState state_ = AsyncState::kIdle;
    int oldest_{};
    uint32_t pos_{}, len_{}, last_committed_{};
  };
  [[nodiscard]] AsyncSession StartAsync(const ForwardSpecRoundSpec&, const ForwardOptions&,
                                        const SpecStopConfig&);
  [[nodiscard]] ForwardGraphStats graph_stats() const;

 private:
  std::unique_ptr<Impl> impl_;
};

inline ForwardGraphStats operator+(ForwardGraphStats a, ForwardGraphStats b) {
  return {a.captures + b.captures, a.launches + b.launches};
}
}  // namespace flint
