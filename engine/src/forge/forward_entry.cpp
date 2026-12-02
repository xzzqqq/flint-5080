#include <optional>

#include "common/cuda_check.h"
#include "forge/forward_abi.h"
#include "model/dflash2_forward.h"
#include "model/spec_round.h"
struct ForwardContext {
  ScratchArenaView draft_scratch;
  flint::InklingRunner runner;
  std::optional<flint::SpeculativeRunner> speculative;
  ForwardContext(const ModelWeightsView& w, const KvStateArenaView& kv, ScratchArenaView ws,
                 cudaStream_t s)
      : draft_scratch(w.has_draft ? flint::DFlash2Runner::ReserveScratch(ws) : ScratchArenaView{}),
        runner(w, kv, ws, s) {
    if (w.has_draft) speculative.emplace(w, kv, draft_scratch, runner);
  }
};
extern "C" int flint_forward_supports_moe_k12k6() { return 3; }
uint32_t flint_forward_abi_version() { return FLINT_FORWARD_ABI_VERSION; }
ForwardContext* flint_forward_create(const ModelWeightsView* weights, const KvStateArenaView* kv,
                                     const ScratchArenaView* scratch, void* stream) {
  if (!weights || !kv || !scratch) return nullptr;
  try {
    return new ForwardContext(*weights, *kv, *scratch, static_cast<cudaStream_t>(stream));
  } catch (const std::exception&) {
    return nullptr;
  }
}
void flint_forward_set_moe_capture(ForwardContext* c, int32_t* device_ids, uint32_t width) {
  c->runner.SetMoeCapture(device_ids, width);
}
void flint_forward_destroy(ForwardContext* c) { delete c; }
ForwardGraphStats flint_forward_graph_stats(const ForwardContext* c) {
  using flint::operator+;
  return c->runner.graph_stats() +
         (c->speculative ? c->speculative->graph_stats() : ForwardGraphStats{});
}
int32_t flint_forward_run_layers_capture(ForwardContext* c, const ForwardRunSpec* s,
                                         const ForwardOptions* o, ForwardRunResult* r,
                                         const ForwardCapture* capture) {
  if (!r) return cudaErrorInvalidValue;
  *r = {.status = cudaErrorInvalidValue, .next_token_id = -1};
  if (!c || !s || !o) return r->status;
  try {
    *r = c->runner.Run(*s, *o, capture);
  } catch (const flint::CudaError& err) {
    r->status = err.code();
  } catch (const std::length_error&) {
    r->status = cudaErrorMemoryAllocation;
  } catch (const std::invalid_argument&) {
    r->status = cudaErrorInvalidValue;
  } catch (const std::exception&) {
    r->status = cudaErrorUnknown;
  }
  return r->status;
}
int32_t flint_forward_run_layers(ForwardContext* c, const ForwardRunSpec* s,
                                 const ForwardOptions* o, ForwardRunResult* r) {
  return flint_forward_run_layers_capture(c, s, o, r, nullptr);
}
namespace {
template <class F>
int DraftCall(ForwardContext* c, F call) {
  if (!c || !c->speculative) return cudaErrorInvalidValue;
  try {
    return call();
  } catch (const flint::CudaError& e) {
    return e.code();
  } catch (const std::length_error&) {
    return cudaErrorMemoryAllocation;
  } catch (const std::invalid_argument&) {
    return cudaErrorInvalidValue;
  } catch (const std::exception&) {
    return cudaErrorUnknown;
  }
}
}  // namespace
int32_t flint_forward_store_context(ForwardContext* c, const void* taps, uint32_t count,
                                    uint32_t pos) {
  return DraftCall(c, [&]() {
    c->speculative->draft().StoreContextKv(taps, count, pos);
    return 0;
  });
}
int32_t flint_forward_draft(ForwardContext* c, const ForwardDraftSpec* spec,
                            ForwardDraftResult* result) {
  return DraftCall(c, [&]() {
    if (!spec || !result) return int(cudaErrorInvalidValue);
    c->speculative->draft().Draft(*spec, *result);
    return 0;
  });
}
int32_t flint_forward_verify(ForwardContext* c, const ForwardRunSpec* spec,
                             const ForwardOptions* opts, ForwardRunResult* result) {
  return DraftCall(c, [&]() {
    if (!spec || !opts || !result) return int(cudaErrorInvalidValue);
    *result = c->runner.RunVerify(*spec, *opts);
    return 0;
  });
}
int32_t flint_forward_commit(ForwardContext* c, uint32_t pos, uint32_t len, uint32_t accepted) {
  return DraftCall(c, [&]() {
    c->runner.CommitVerify(pos, len, accepted);
    return 0;
  });
}

int32_t flint_forward_spec_round(ForwardContext* c, const ForwardSpecRoundSpec* spec,
                                 const ForwardOptions* opts, ForwardSpecRoundResult* result) {
  return DraftCall(c, [&]() {
    if (!spec || !opts || !result) return int(cudaErrorInvalidValue);
    *result = c->speculative->Run(*spec, *opts);
    return 0;
  });
}
