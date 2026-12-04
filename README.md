# Flint-5080

A from-scratch `sm_120a` inference engine for **Inkling 2 Mini** on a single **RTX 5080 16 GB**, built for decode-first, low-concurrency 128K+ coding agents and personal chat via **per-model infrastructure**, **whole-graph hot-reload**, and an **agent-native engineering loop**.

On a 48-case SWE-bench coding-agent suite (3.4K–77.9K context), Flint-5080 sustains **415 tok/s median** (**459 tok/s** pooled, peaking at **617 tok/s**) decode—the fastest open-source single-RTX 5080 decode for Inkling 2 Mini as of Dec 2026—while sustaining **5,374 tok/s** cold prefill.

---

## Model Setup & Tradeoffs

- **Constraint**: Keep Inkling 2 Mini, its speculative drafter, and 128K+ KV cache completely inside 16 GiB VRAM with zero CPU RAM offload.
- **Choice**: `3.3 bpw` EXL3 target (`Maxrio/Inkling-2-Mini-exl3`, segmented MMA repack) + DFlash 2 drafter (`incoai/Inkling-2-Mini-DFlash2`), block-128 FP8 for the drafter and shared unembed, and NVFP4 Full KV with BF16 SWA/drafter KV—leaving **268,032 tokens** of context capacity in 16 GiB VRAM ([model & VRAM budget](docs/model.md)).
- **Tradeoffs**: Decode latency is the primary optimization target (weight layout and `3.3 bpw` EXL3 prioritize decode DRAM bandwidth over native FP4 prefill peak, and prefill optimizations enforce zero decode regression); `3.3 bpw` EXL3 introduces a small distance from the ~20 GB official checkpoint (`0.0121` teacher-forced KL; block-128 FP8 drafter/unembed adds `5.1e-5` agent KL, and prefill-only `T > 32` 1-pass FP16 MMA adds `0.0011` agent KL with `99.63%` top-1 agreement while `T <= 32` decode stays bit-exact); scope is Linux single-RTX 5080, low concurrency (C1 first, C2 when feasible), text-only.

---

## Benchmarks

Single **RTX 5080 16 GB** (`sm_120a`, 960 GB/s, CUDA 13.0), C1 greedy, NVFP4 Full KV, DFlash 2 width 8, block-128 FP8 drafter and shared unembed (`prefill_chunk_size = 1024`, `max_context = 268,032`). See [Benchmark Protocol](docs/benchmark.md), the [prefill optimization report](docs/findings/2026-12-04-prefill-optimization.md), and the [48-case baseline report](docs/findings/2026-12-03-agent48-full-benchmark.md).

| Workload | Context | Decode tok/s | ms/round | tok/round | Prefill tok/s |
|---|---:|---:|---:|---:|---:|
| **`agent48` (48 SWE-bench cases)** | **3.4K–77.9K** (mean 27.6K) | **415.1** median / **459.2** pooled\* (peak **616.8**) | **12.05** med / **12.20** pooled | **4.94** med / **5.60** pooled | **5,374** pooled / **5,600** median |
| `agent48` Q4 (longest quartile) | 37.7K–77.9K | **420.2** pooled (peak **550.8** @ 77.9K) | 12.51 | 5.26 | **5,106** pooled |
| `short` (`chat` / `debug` / `review`) | 63–1,091 | **278.6–483.7** | 10.91–11.44 | 3.15–5.25 | **2,019–5,591** |
| AR `--no-spec` (`short_math`, Forge) | 27 | **144.5** | 6.92 ms/tok | 1.00 | — |

*\*47/48 cases finish cleanly with `tool_calls` (**422.4 tok/s** pooled across those 47); 1 case hits `max_tokens = 8192` under greedy decoding.*

Context scaling is nearly flat at **`11.71 + 0.015 ms / 1K tokens`** (**550.8 tok/s** decode and **4,749 tok/s** prefill at 77.9K context); isolated `T=1024` prefill reaches **6,594 tok/s** in Forge.

---

## Design Philosophy

General-purpose inference engines exist because building a bespoke stack per model used to be too expensive; coding agents invert the economics when paired with fast hot-reload and automated verification.

### 1. Per-Model, Per-GPU Infrastructure

Flint-5080 targets a single point in the design space: **Inkling 2 Mini + DFlash 2** on one **RTX 5080** (`sm_120a`, 16 GiB, 960 GB/s), with no multi-model dispatch, multi-architecture fallbacks, or multi-GPU abstractions to maintain.

Because nothing inside `engine/` has to generalize to another model or card, operator boundaries, layer boundaries, weight and KV layouts, stream topology, and CUDA Graphs can all be co-designed directly around this model's exact shapes and this GPU's roofline.

### 2. Whole-Graph Hot-Reload

Kernel optimization is an empirical search, and coding agents perform best when every hypothesis gets immediate hardware feedback. Rebuilding a binary and reloading 12+ GiB of weights on every edit turns iteration into a bottleneck.

Our resident tuning workbench, `forge`, keeps weights and KV arenas pinned in VRAM while hot-reloading the entire forward pass—kernels, fusions, stream forks, and CUDA Graphs—as a single `forward.so` in **~1.3 s**. Even structural, cross-layer experiments get instant timing, interleaved A/B comparison, and live profiling without restarting, making aggressive exploration cheap.

### 3. Agent-Native Engineering Loop

The repository is structured around how coding agents actually work—composable CLI workflows, objective verification, and stateless sessions:

- **Purpose-built CLIs**: Instead of scattered scripts and manual SSH, the entire lifecycle is exposed through four composable entrypoints with transparent remote 5080 sync, single-GPU lease locking, archived runs (`.runs/`), and `--json` output:

| Command | Role |
|---|---|
| `bin/dev` | Build, server lifecycle, single-GPU lease status, and acceptance gates |
| `bin/forge` | Resident GPU hot-reload, interleaved A/B, and live profiling |
| `bin/bench` | Black-box OpenAI HTTP benchmarks and paired statistical comparison |
| `bin/weights` | Checkpoint inspection, offline repack, FP8 quantization, goldens, and `kld` |

- **Graded, executable verification**: Exact semantics are checked by golden fixtures, while non-bitwise optimizations (Tensor Core MMA, reordering, quantization) are measured with FP64 teacher-forced `kld`, paired benchmarks, and HTTP canaries—letting agents validate candidates reliably and escalate real quality tradeoffs with data rather than stalling on bitwise diffs.
- **Cross-session memory**: Compact living docs stay updated in place, while dated experiment logs and **rejected dead ends** live in [docs/findings/](docs/findings/README.md) so fresh agent sessions do not repeat failed paths.

---

## Quick Start

**Requirements**: Linux with one **RTX 5080 16 GB** (`sm_120a`), CUDA 13.0+, CMake, Ninja, C++20 compiler, Rust toolchain, and Python 3.11+ for the CLI/offline tooling (the production `server` binary has zero Python dependency).

Copy `.dev.toml.example` to `.dev.toml` and set `[remote].enabled = false` when running directly on the 5080 host (or configure SSH for remote development).

### 1. Prepare Weights

Download [`Maxrio/Inkling-2-Mini-exl3`](https://huggingface.co/Maxrio/Inkling-2-Mini-exl3) (`3.3bpw`) and [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2), then repack the EXL3 target once on the execution host (keep the checkpoint basename to reuse golden fixtures):

```bash
./bin/weights repack \
  --path /path/to/raw/Maxrio--Inkling-2-Mini-exl3--3.3bpw \
  --out /path/to/repacked/Maxrio--Inkling-2-Mini-exl3--3.3bpw
```

*(Recommended)* Quantize the drafter and shared unembed to block-128 FP8 (`max_context` 181K → **268K**, +10–13% decode speed):

```bash
./bin/weights quantize --unembed --block-k 128 \
  --path /path/to/repacked/Maxrio--Inkling-2-Mini-exl3--3.3bpw \
  --out /path/to/fp8/Maxrio--Inkling-2-Mini-exl3--3.3bpw

./bin/weights quantize --draft --block-k 128 \
  --path /path/to/incoai--Inkling-2-Mini-DFlash2 \
  --out /path/to/fp8/incoai--Inkling-2-Mini-DFlash2
```

### 2. Build, Serve & Verify

Set `[model].weights_dir` and `[model].draft_weights_dir` in `.dev.toml` (or pass `--model-dir` / `--draft-dir`; pass `--no-spec` for AR):

```bash
./bin/dev build
./bin/dev serve start
./bin/bench run --suite canary --no-archive
./bin/bench run --suite agent48
```

Endpoints: `POST /v1/chat/completions` (SSE and non-streaming, reasoning, tool calls), `GET /ready`, `GET /metrics`.

---

## Architecture

```text
OpenAI HTTP (SSE / JSON, /ready, /metrics)
        │
        ▼
server/   (Thin single-crate Rust shell)
          HTTP, tokenization, Jinja templates, reasoning & tool-call stream parsing
        │
        │  Request-level C ABI (engine/include/engine_api.h)
        ▼
engine/   (Self-contained C++/CUDA sm_120a engine)
          safetensors mmap loader, static VRAM arenas (NVFP4 Full KV / BF16 SWA KV),
          live prefix reuse, scheduler, CUDA Graphs, AR + DFlash 2 forward & kernels
```

The engine builds into two mutually exclusive modes sharing the same `sm_120a` kernels: a single native **`server`** binary statically linked against `libengine.a`, and the resident **`forge-host` + `forward.so`** tuning workbench ([architecture details](docs/architecture.md)).

---

## License

Licensed under the [Apache License 2.0](LICENSE).
