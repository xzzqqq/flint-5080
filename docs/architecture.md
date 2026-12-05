# Flint-5080 Architecture

> **Target hardware**: Single Linux **RTX 5080 16 GiB** (`sm_120a`), with optional laptop → remote 5080 development over SSH.
> **Target workload**: Low-concurrency personal chat and coding agents serving **Inkling 2 Mini** (with DFlash 2 speculative decoding)—decode-first C1 latency, C2 when feasible without an artificial concurrency cap, and 128K+ context resident in 16 GiB VRAM.
> **Related docs**: Model specs, weight/KV layouts, and 960 GB/s roofline in [model.md](model.md); HTTP benchmark protocol in [benchmark.md](benchmark.md); dated GPU experiments and dead ends in [findings/](findings/README.md); engineering guardrails in [AGENTS.md](../AGENTS.md).

---

## 1. Design Principles & Capabilities

### 1.1 Core Principles

1. **Per-model, per-GPU simplicity**
   No multi-model dispatch, multi-architecture fallbacks, multi-GPU abstractions, or heavy cross-language state machines—keeping compile times fast and giving the engine direct control over `sm_120a` hardware.
2. **Optimization freedom with closed-loop verification**
   Inside `engine/`, operator boundaries, layer boundaries, weight/KV layouts, stream topology, and CUDA Graphs are free to evolve. Standard `safetensors` checkpoints (including offline repacks and FP8 quantizations), static VRAM arenas, and second-scale whole-graph `forward.so` hot-reload (`forge`) let changes iterate rapidly and validate via `weights kld` and `bench`.

### 1.2 Current Capabilities & Reserved Extensions

**Current capabilities**

- **Resident engine.** The engine loads memory-mapped safetensors into static GPU arenas. With the production FP8 drafter and unembed, NVFP4 Full KV, zero VRAM snapshot slots and a 512 MiB reserve, `/ready` reports `max_context = 241408` with `--max-concurrent 2` (default; `265536` with `--max-concurrent 1`) on the RTX 5080. Target and drafter SWA rings use BF16.
- **Chunked prefill.** The default `prefill_chunk_size = 2048` is configurable from 1 to 2,048. Two input-ID buffers allow asynchronous non-final chunks. Each steady-state prefill graph sets the current position on the device before running the 48 visits. Decode and verify retain their existing paths through eight rows. At 9–32 rows SWA retains the rounded scores and two-term BF16 probability/value product with FP32 accumulation, and NVFP4 Full attention accumulates query/key scores in FP32. Above 32 rows the wide kernels use FP16 accumulation for those products. Wide prefill computes learned relative bias in attention (with 32-key cooperative FP16-dequant NVFP4 Full and 64-key SWA kernels), applies WHT and BF16 rounding in Dense Q/K/V/gate, fuses MoE Gate/Up SwiGLU into Down fragment preparation, fuses sublayer SConvs into attention/MLP finish kernels, uses a coalesced FP32-MMA loop controller, and reuses a 450 MiB scratch arena across visits.
- **DFlash 2 speculative decoding**: Loads a BF16 or blockwise FP8 drafter via `--draft-dir` (`--no-spec` switches to plain AR; `--spec-verify-len 2..8`, default 8). A shared `SpeculativeRunner` (compiled into both `libengine.a` and `forward.so`) executes drafting, verify-input assembly, SWA backup, target verification, GPU-side acceptance/rejection sampling, and device-driven SWA restore / SConv commit / drafter context-KV updates in a single CUDA Graph launch (combining single-pass `BlockResidual`, cross-op dense/MoE/SConv fusions, double-buffered `cp.async` SWA verify, and dual-stream overlap). When output/context headroom permits, a CUDA conditional graph (`CU_GRAPH_COND_TYPE_IF`) pipelines the next speculative round asynchronously behind double-buffered pinned host slots so token callbacks overlap with GPU execution.
- **Two-tier VRAM + Host Pinned RAM prefix cache**: Defaults to zero GPU snapshot slots (`--prefix-cache-slots 0`) plus a static 4 GiB pinned host RAM pool (`--host-cache-mib 4096`, `--host-cache-min-tokens 512`; `0` disables). Live continuation runs at zero copy cost. Checkpoints save fixed state (`203.81 MiB`) to pinned host RAM and lazily spill deduplicated 256-token NVFP4/BF16 Full-KV blocks (content-hashed via 128-bit rolling prefix hashes and packed through idle `ScratchArena` via `kv_pack.cu`) only when VRAM is about to be overwritten—yielding ~4 ms fixed-only turn rollbacks (e.g., stripped `reasoning_content` or cancelled decodes) and ~10–40 ms cross-session Full-KV restores at zero VRAM cost. Optional `--prefix-cache-slots N` retains in-VRAM fixed-state snapshots.
- **C1-isolated C2 dual-concurrency scheduling**: Configured via `--max-concurrent 1|2` (server default `2`). Allocates two fixed-state regions over one shared Full-KV arena: solo C1 requests use the full `241K` window (`slot 0`) and run the untouched C1 double-buffered prefill and conditional lookahead CUDA Graph with zero overhead. When a second request arrives within the `half_cap` (~120.7K) window, the scheduler interleaves bounded prefill chunks (`<= 512` tokens) with active decode rounds and then executes both requests simultaneously in `C2BatchRunner` (`T = 16` batched target verify + dual DFlash 2, or `T = 2` AR, CUDA-Graph-captured) amortizing all 48 visits of dense, MoE, and unembed weights. If slot 0 crosses `half_cap` while slot 1 is active, slot 0 pauses cleanly and resumes seamlessly into the full `241K` window once slot 1 finishes.
- **Multi-protocol Agent Rust server**: Serves OpenAI Chat Completions (`POST /v1/chat/completions`, with incremental streaming `tool_calls` argument deltas, `developer` role normalization, `tool_choice` support, and reasoning aliases), OpenAI Responses (`POST /v1/responses` with SSE lifecycle events and bounded in-memory `previous_response_id` chaining), Anthropic Messages (`POST /v1/messages` and `POST /v1/messages/count_tokens` with `x-api-key` auth, thinking, and `tool_use`/`tool_result`), CORS, Hugging Face-aligned tokenization and Jinja chat templates, plus unauthenticated `/health`, `/ready`, and Prometheus `/metrics`.
- **Tuning & numerical verification**: Resident `forge-host` + whole-graph `forward.so` hot-reload, interleaved A/B timing, live profiling, four-tier golden fixtures, FP64 teacher-forced KLD (`weights kld`), and black-box HTTP benchmarks (`bench`).

**Reserved extension points**

- **Vision**: `engine_api.h` reserves `MediaSlice` fields; vision weights (`model-vision.safetensors`) are currently skipped.
- **Web UI**: `server/` can mount static `/ui/` assets when needed.

---

## 2. Layered Architecture & Boundaries

```text
┌─────────────────────────────────────────────────────────────────────────┐
│  Tooling & Evaluation (tools/ — lightweight Python, off serving path)   │
│  Shared stdlib core (.dev.toml, remote sync, GPU lease lock, JSON logs) │
│  • dev (build/serve/check)  • forge (hot-reload)  • bench  • weights    │
└─────────────────────────────────────────────────────────────────────────┘
                                  │ HTTP (OpenAI API)
                                  ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  Thin Serving Shell (server/ — single-crate Rust, zero CUDA/KV logic)   │
│  HTTP, HF-aligned tokenization/templates, stream parsers, /metrics      │
└─────────────────────────────────────────────────────────────────────────┘
                 │ Single cross-language boundary: engine/include/engine_api.h
                 ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  Self-Contained Engine (engine/ — pure C++/CUDA sm_120a, no Rust dep)   │
│  Static VRAM arenas, prefix cache, scheduler, AR/DFlash 2, CUDA Graphs  │
│  Two modes: libengine.a (serving) / forge-host + forward.so (tuning)    │
└─────────────────────────────────────────────────────────────────────────┘
```

- **Cross-language contract ([engine_api.h](../engine/include/engine_api.h))**: All inference state lives inside `engine/`. The C ABI exposes request-level operations only: JSON init, per-round batched token callbacks, cancellation (`engine_cancel` triggered on client disconnect/timeout), and terminal telemetry/stop reasons. `server/` compiles to a standalone native binary with zero Python runtime dependency; tokenizer/template parity is locked offline via `weights chat-golden`.
- **Dual runtime modes**: Production serving links `server` statically against `libengine.a`. Tuning runs the standalone C++ `forge-host` daemon, hot-reloading `forward.so` via `dlopen`. Both share the exact same Release (`-O3`, `sm_120a`) engine core and coordinate the single RTX 5080 via a lease lock.

---

## 3. Engine Invariants

Internal dataflow lives in `engine/src/` and hardware budgets live in [model.md](model.md). All internal refactors preserve three structural invariants:

1. **Static VRAM arenas**: Weights, KV/conv state, optional prefix snapshots, and scratch workspace are allocated once at startup; dynamic `cudaMalloc`/`cudaFree` on inference hot paths is forbidden.
2. **Standard `safetensors` checkpoints**: Offline repacks and blockwise FP8 quantizations remain standard `safetensors` directories with metadata tags (`layout_tag`), with no proprietary container formats.
3. **Internal encapsulation**: Scheduling, prefix reuse, CUDA Graphs, speculative drafting/verification, and rollback live entirely inside `engine/`; as long as the Request C ABI holds, internal ops, layer boundaries, and layouts may change freely.

---

## 4. Tuning Workbench & Three-Tier Verification (`forge` + `weights` + `bench`)

- **Whole-graph `forward.so` hot-reload**: Instead of fixed per-op plugin slots, the entire forward orchestration, CUDA Graphs, DFlash 2 runner, and ops compile into one `forward.so` ([forward_abi.h](../engine/src/forge/forward_abi.h)). Cross-op fusion, cross-layer rewrites, KV layout changes, and dual-stream overlap all hot-reload without restarting or reloading weights. Single-arch `sm_120a`, no `-rdc`, dynamic CUDA runtime linkage, and header-isolated `ops/*.cu` keep single-file edit → reload turnaround around ~1.3 s.
- **Lazy range replay & leak guard**: `forward.so` accepts a logical visit range `(begin, end)`; on first partial replay, `forge-host` captures and caches entry/reference tensors from the frozen `baseline.so` automatically. Every `dlopen`/`dlclose` checks VRAM delta to catch leaks. `forge` defaults to NVFP4 Full KV (auto-sized with a 512 MiB reserve) and maintains separate frozen baselines per checkpoint layout.
- **Three-tier verification**:
  - **`forge`**: Resident latency/SOL timing (round time, host commit, E2E), fixed-proposal and layer-range replay, interleaved A/B comparison (with post-timing logit, sublayer SConv, and drafter distribution parity checks), live `nsys` profiling (including MoE route-multiplicity histograms), state-inclusive tensor dumps (`dump --with-state`), and per-kernel `ptxas` register/spill inspection.
  - **`weights`**: Checkpoint inspection, offline EXL3 segmented repacking (`repack`) and blockwise FP8 quantization (`quantize`), four-tier golden fixture generation (`ops`, `e2e`, `dflash2`, `chat`), and FP64 teacher-forced KLD (`kld`, supporting cross-checkpoint replay and long-context continuations through `forge-host`).
  - **`bench`**: Black-box OpenAI HTTP benchmarking (`short`, `agent`, `agent48`, `canary`) and paired bootstrap statistical comparisons (`compare`).

---

## 5. Toolchain & Directory Layout

All development and evaluation tooling lives under `tools/` on a zero-dependency stdlib core (`tools/common/` — `.dev.toml` config, workspace-isolated sync, shared weights/`ccache`, single-GPU lease supervision, `--json` output, and `.runs/` archiving), exposed through four CLI entrypoints (see `--help` for flags):

- **`bin/dev`**: Status, incremental builds, production server lifecycle (`serve`), formatting (`fmt`), and local/GPU acceptance gates (`check`).
- **`bin/forge`**: Resident GPU hot-reload daemon control, replay, interleaved A/B, profiling, and `ptxas` checks.
- **`bin/bench`**: Black-box OpenAI HTTP benchmarks, canary checks, and paired comparisons.
- **`bin/weights`**: Stdlib frontend (with isolated Python/PyTorch execution for offline transforms) for checkpoint inspection, `repack`, FP8 `quantize`, goldens, and `kld`.

| Directory | Responsibility |
|---|---|
| `bin/` | Thin CLI wrappers for `dev`, `forge`, `bench`, and `weights` |
| `engine/` | Self-contained C++/CUDA `sm_120a` engine, CMake/Ninja build, and C++ unit/integration tests |
| `server/` | Single-crate Rust OpenAI HTTP shell and protocol/text parity tests |
| `tools/` | Shared stdlib core and CLI implementations (kept strictly off production serving paths) |
| `workloads/` | Fixed benchmark, canary, chat, and golden case manifests |
| `docs/` | Living docs (`architecture.md`, `model.md`, `benchmark.md`) and dated `findings/` archive |

Build-speed and boundary guardrails (`ops/*.cu` isolation, lean `sm_120a` instantiations, zero hot-path allocations, cross-layer boundaries) are governed by [AGENTS.md](../AGENTS.md).
