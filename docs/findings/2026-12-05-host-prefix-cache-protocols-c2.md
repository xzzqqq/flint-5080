# Host Pinned RAM Prefix Cache, Multi-Protocol Agent Server & C1-Isolated C2 Scheduling

**Date**: 2026-12-05  
**Hardware**: One NVIDIA GeForce RTX 5080 (GB203, `sm_120a`, 16,303 MiB GDDR7 @ 960 GB/s, driver `580.105.08`), i9-13900K, 125 GiB DDR5 RAM, PCIe 5.0 x16  
**Weights**: `Maxrio/Inkling-2-Mini-exl3` (`3.3bpw`, `moe_attn_segmented`) + `incoai/Inkling-2-Mini-DFlash2`, block-128 FP8 drafter and shared unembed (`12.60 GB` resident weights arena)  
**Production defaults**: `--max-concurrent 2`, `--host-cache-mib 4096`, `--host-cache-min-tokens 512`, `--prefix-cache-slots 0`, `--vram-reserve-mib 512`, `--prefill-chunk-size 2048`, NVFP4 Full KV (`max_context = 241,408` tokens; `265,536` with `--max-concurrent 1`).

---

## 1. C1 Non-Regression Gate (`@post-agent-upgrade` vs `@kld-decode-{short,agent}`)

Matched-condition loopback HTTP runs on RTX 5080 with both `--max-concurrent 2` and `--host-cache-mib 4096` enabled by default (`max_context = 241,408`, 6 fixed host slots + 1,276 deduplicated 256-token Full-KV host blocks):

| Suite | Metric | Cand / Base Geomean | 95% Bootstrap CI | Verdict |
|---|---|---:|---|---|
| `short` (3 cases, n=9) | `server_tpot_ms` | **1.0001×** | `[0.9991, 1.0017]` | 0.0% regression (`10.56 ms` pooled, `550.2 tok/s` `short_chat`) |
| `short` | `server_decode_tok_s` | **1.0001×** | `[0.9991, 1.0009]` | Identical |
| `short` | `tokens_per_round` | **1.0000×** | `[1.0000, 1.0000]` | Identical |
| `agent` (10.8K–55.2K, n=12) | `server_tpot_ms` | **0.9991×** | `[0.9989, 0.9995]` | 0.0% regression (`11.49 ms` pooled, `423.7 tok/s`) |
| `agent` | `server_decode_tok_s` | **1.0007×** | `[1.0004, 1.0010]` | Identical |
| `agent` | `prefill_ms` | **1.0012×** | `[1.0008, 1.0017]` | +0.12% cold overhead while saving/spilling host checkpoints |
| `canary` (6/6) | All assertions + parity | **6/6 PASS** | — | Incremental tool-call SSE reconstructs identically |

---

## 2. Pillar 1: Two-Tier Host Pinned RAM Prefix Cache (Real 27.4K & 55.2K Agent Sessions)

Static 4 GiB pinned host RAM allocation (0 B VRAM overhead): fixed-state slab (`6 × 203.81 MiB`) + deduplicated 256-token NVFP4 Full-KV block pool (`1,276 × 2.25 MiB = 326,656` cached tokens), packed/unpacked via `kv_pack.cu` through idle `ScratchArena`:

| Scenario | Prompt Tokens | Cached Prefix | Prefill (ms) | Client TTFT (ms) | Restore Path | Speedup vs Cold |
|---|---:|---:|---:|---:|---|---:|
| `pallets__flask-5014` Turn 1 (Cold) | 27,403 | 0 | 2,641.9 | 2,705.3 | Cold prefill | 1.0× |
| Turn 2 (Client stripped `reasoning_content` + tool result) | 27,463 | **27,403 (99.8%)** | **39.6** | **103.1** | Fixed-only H2D (VRAM Full KV intact) | **66.8×** |
| Turn 3 (After unrelated side request clobbered VRAM) | 27,519 | **27,463 (99.8%)** | **43.9** | **104.7** | Lazy spill + Full PCIe H2D restore | **60.2×** |
| `psf__requests-1142` Turn 1 (Cold 55.2K) | 55,302 | 0 | 5,785.1 | — | Cold prefill | 1.0× |
| `psf__requests-1142` Turn 2 (After VRAM clobber) | 55,593 | **55,302 (99.5%)** | **77.4** | — | Lazy spill + Full PCIe H2D restore | **74.8×** |

---

## 3. Pillar 2: Multi-Protocol Agent Server (`server/`)

Verified live against the RTX 5080 model binary plus 42 Rust unit/integration tests:

- **Chat Completions (`POST /v1/chat/completions`)**: True incremental `tool_calls` argument streaming (`write_file` emitted 123 SSE chunks instead of 1 end-of-message dump), `role: "developer"` normalization, `tool_choice` (`none`/`auto`/`required`/specific function), reasoning parameter aliases, CORS (`OPTIONS` 204), `context_window` on `/v1/models`, and default `max_tokens = 16,384`.
- **OpenAI Responses (`POST /v1/responses`)**: Full SSE event stream (`response.created` → `output_item.added` → `output_text`/`reasoning_text`/`function_call_arguments` deltas → `response.completed`), non-streaming JSON, and bounded 128-entry in-memory `previous_response_id` chaining (verified multi-turn recall live).
- **Anthropic Messages (`POST /v1/messages`, `POST /v1/messages/count_tokens`)**: `x-api-key` + `Authorization: Bearer` auth, `system` / `thinking` / `tool_use` / `tool_result` translation, `input_json_delta` streaming, `cache_read_input_tokens`, and exact template+tokenizer token counting.

---

## 4. Pillar 3: C1-Isolated C2 Dual-Concurrency (`C2BatchRunner`)

Two independent fixed-state regions over one shared Full-KV arena (`slot 0`: `[0..241K)` solo, `[0..120.7K)` paired; `slot 1`: `[120.7K..241.4K)` paired). Solo requests never enter C2 and retain exact C1 CUDA Graphs.

- **Batched `T=16` DFlash 2 (`2 × 512` coding generation)**:
  - Sequential C1: `3.464 s` wall (`295.6 tok/s` aggregate, Request B waits ~1.8 s for TTFT).
  - Concurrent C2 (`c2_rounds = 158`): **`3.011 s` wall (`340.0 tok/s` aggregate, `1.15×` speedup)**, **`17.70 ms/round`** joint `T=16` round latency, Request B TTFT **`71.3 ms`** (**25× lower TTFT**, zero head-of-line blocking).
- **Steady-state C2 coding pair (`short_review` + `short_debug`, `2 × 256` tokens)**: `16.92 ms/round` joint TPOT, **`352.0 tok/s`** aggregate (`c2_rounds = 60`).
- **Interleaved 16.9K Prefill + Active Decode**: Streaming request A (512 tokens) continued smoothly while 16,937-token `pydata__xarray-4687` prefilled on slot 1 — Stream A worst-case inter-chunk gap was **`79.5 ms`** (`p95 = 71.2 ms`) vs **`1,580 ms`** full-prefill stall (**20× stall reduction**).
- **Numerical & Memory Verification**:
  - `matched-reductions` C2 AR vs solo C1 AR: **186/186** bit-exact (`short_math` + `short_code`).
  - Native C2 DFlash 2 (`T=16`) vs solo C1 DFlash 2 (`T=8`): **186/186** bit-exact (`short_math` + `short_code`).
  - Mixed greedy + stochastic C2, mid-C2 cancellation survivor integrity, `half_cap` seamless resumption, and **0 B VRAM teardown drift**.

---

## 5. Verification Summary

- `dev check --local`: **PASS** (`247` pytest, `42` cargo tests, `clang-format`, `cargo fmt`, `ruff format`, `cargo clippy`, `ruff check`, hygiene).
- `dev check --gpu` (FP8): **5/5 PASS** (`ctest` 12/12 incl. GPU `prefix_cache_tests`, `ops-golden`, `runtime-golden`, `forge-host`, `server` smoke + chat-golden).
- BF16 golden gates (`flint-moe-attn-seg` + BF16 drafter): `e2e_tests` **PASS** (288/288, `teardown_loss_bytes=0`) and `dflash2_tests` **PASS** (`short_math` 49/49, `teardown_delta_bytes=0`).
- `bench run --suite all --tag post-agent-upgrade`: **PASS** (6/6 canary, 0.0% C1 regression).

---

## 6. Post-Integration Structural Cleanup

- **Explicit `SpecRound` async state machine & runtime split**: Encapsulated double-slot lookahead lifecycle inside RAII `SpeculativeRunner::AsyncSession` (`StartAsync`, `Step`, `ExpectLookaheadSkipped`, `RollbackShortened`, `DrainLookahead`) plus `InklingRunner::PrepareInGraphVerify` / `RollbackInGraphVerify` (removing cross-layer `BeginExternalVerify` / `CancelExternalVerify` / `MarkInGraphCommitted` coupling), added `spec_async_fallbacks` to `/ready`, and extracted `ModelExecutor` into `engine/src/runtime/model_executor.{h,cpp}` (`engine_runtime.cpp`: `993 → 299` lines).
- **Mechanical CUDA TU splits (0-diff, 0 B spills across 54 kernels)**:
  - `attention.cu` (`1,883` lines) → `attn_scalar.cuh` (`87`), `attn_nvfp4_common.cuh` (`156`), `attn_prefill_mma.cuh` (`175`), `attn_kv_cache.cu` (`143`), `attn_swa.cu` (`680`), `attn_nvfp4_decode.cu` (`385`), `attn_nvfp4_prefill.cu` (`368`).
  - `loop_res.cu` (`1,104` lines) → `loop_res_common.cuh` (`81`), `block_residual.cu` (`441`), `block_residual_prefill.cu` (`420`), `message_gate.cu` (`206`).
- **Post-cleanup verification**: `forge ptxas` **0 B spills** across all 8 `.cu` files (58 kernels incl. `kv_pack.cu`), **5/5 FP8** + **7/7 BF16** GPU gates passing with `0 B` VRAM teardown drift, and `short` pooled TPOT `10.55 ms` (`550.3 tok/s` `short_chat`, 0.0% C1 change).
