# Flint-5080

A from-scratch `sm_120a` inference engine for **Inkling 2 Mini** on a single **RTX 5080 16 GB**, built for decode-first, low-concurrency 128K+ coding agents and personal chat via **per-model infrastructure**, **whole-graph hot-reload**, and an **agent-native engineering loop**.

On the 48-case SWE-bench coding-agent suite (3.4K–77.9K context, 24.9K median), Flint-5080 sustains **437 tok/s median** decode (up to **688 tok/s**, **11.41 ms/round**, **438 tok/s** pooled across 48/48 `tool_calls`) and **10.4K tok/s median** cold prefill (**9,958 tok/s** pooled, up to **12.0K tok/s** at `2K`, `133.1 s` for 1.33M tokens) on a single RTX 5080 16 GB ([prefill SOL round 2](docs/findings/2026-12-05-prefill-sol-round2.md) · [decode SOL](docs/findings/2026-12-04-track-a-decode-sol-optimization.md)).

---

## Model Setup & Tradeoffs

- **Constraint**: Keep Inkling 2 Mini, its speculative drafter, and 128K+ KV cache completely inside 16 GiB VRAM with zero CPU RAM offload.
- **Choice**: `3.3 bpw` EXL3 target (`Maxrio/Inkling-2-Mini-exl3`, segmented MMA repack) + DFlash 2 drafter (`incoai/Inkling-2-Mini-DFlash2`), block-128 FP8 for the drafter and shared unembed, and NVFP4 Full KV with BF16 SWA/drafter KV—leaving **265,536 tokens** of context capacity with the default 2,048-token prefill chunk in 16 GiB VRAM ([model & VRAM budget](docs/model.md)).
- **Tradeoffs**: Decode latency is the primary optimization target (weight layout and `3.3 bpw` EXL3 prioritize decode DRAM bandwidth over native FP4 prefill peak, and prefill optimizations enforce zero decode regression); `3.3 bpw` EXL3 introduces a small distance from the ~20 GB official checkpoint (`0.0121` teacher-forced KL; block-128 FP8 drafter/unembed adds `5.1e-5` agent KL, and wide `T > 32` prefill adds `0.00145` agent continuation KL with `99.82%` top-1 agreement over the prior prefill baseline while `T <= 32` decode and short prefill remain bit-exact); scope is Linux single-RTX 5080, low concurrency (C1 first, C2 when feasible), text-only.

---

## Benchmarks

Single **RTX 5080 16 GB** (`sm_120a`, 960 GB/s), C1 greedy ([protocol](docs/benchmark.md) · [prefill SOL round 2](docs/findings/2026-12-05-prefill-sol-round2.md) · [decode SOL](docs/findings/2026-12-04-track-a-decode-sol-optimization.md) · [comparison](docs/findings/2026-12-05-external-agent48-comparison.md) · [agent48](docs/findings/2026-12-03-agent48-full-benchmark.md)).

### Same-GPU Comparison (`agent48`, client-side)

| Engine | Weights / KV / Spec | Host RAM Offload | Max Context | Prefill (tok/s) | Decode (tok/s) | Q4 Decode (38K–78K) | Wall Time |
|---|---|---|---:|---:|---:|---:|---:|
| **Flint-5080** | EXL3 3.3bpw + FP8 (12.6 GB) · NVFP4 KV · **DFlash 2** | **0 GB** | **266K** | **9,752** | **458.6** | **477.0** | **174 s** |
| **Basalt** (`49fc44f`)\* | NVFP4-MX8 (19.6 GB) · NVFP4 KV · **DFlash 2** | 6.5 GiB (1,060 experts) | 92K | 8,851 *(1.10×)* | 294.9 *(1.56×)* | 294.1 *(1.62×)* | 194 s *(1.11×)* |
| **Strata** (`v0.2.25`) | SQ-10 (11.0 GB) · FP8 KV · **DFlash 2** | 0 GB | 92K | 3,333 *(2.93×)* | 245.7 *(1.87×)* | 207.0 *(2.30×)* | 485 s *(2.79×)* |
| **`llama.cpp`** (`dd6b0fad`) | `UD-Q3_K_XL` (13.6 GB) · Q8_0 KV · AR | 0 GB | 92K | 2,123 *(4.59×)* | 102.9 *(4.46×)* | 97.3 *(4.90×)* | 836 s *(4.80×)* |

*\*Basalt keeps the official 19.6 GB NVFP4/MXFP8 routed experts (lower weight KLD) by spilling 1,060 experts + embedding to 6.5 GiB host RAM (15 CPU workers on i9-13900K, 96.8% GPU expert cache hit rate); Flint-5080, Strata, and `llama.cpp` run 100% resident in 16 GB VRAM with zero CPU offload. Paired 48-case `bench compare` (Flint-5080 vs Basalt): **1.12×** faster TTFT (`0.895`, 95% CI `[0.858, 0.922]`), **1.18×** faster E2E (`0.845`, `[0.781, 0.921]`).*

### Server Telemetry Breakdown (`agent48` + `short`)

| Workload | Context | Decode tok/s | ms/round | tok/round | Prefill tok/s |
|---|---:|---:|---:|---:|---:|
| **`agent48` (48 SWE-bench cases)** | **3.4K–77.9K** (mean 27.6K) | **436.6** median / **438.4** pooled\* (peak **688.0**) | **11.47** med / **11.41** pooled | **4.92** med / **5.00** pooled | **9,958** pooled / **10,361** median |
| `agent48` Q4 (longest quartile) | 37.7K–77.9K | **450.4** pooled (peak **577.3** @ 77.9K) | **11.83** | 5.33 | **9,468** pooled |
| `short` (`chat` / `debug` / `review`) | 63–1,091 | **368.1–545.7** | **10.48–10.70** | 3.94–5.73 | **2,136–10,183** |
| AR `--no-spec` (`short_math`, Forge) | 27 | **144.5** | 6.92 ms/tok | 1.00 | — |

*\*All 48/48 cases finish cleanly with `tool_calls` (the earlier Track A pooled rate of 481.8 tok/s included one 8,192-token length-capped trajectory; round TPOT improved from 11.62 → **11.41 ms/round**). Isolated Forge `T=2048` prefill: **12,027 tok/s** Nsight wall (`170.3 ms`) / **11,871 tok/s** paired (`172.5 ms`).*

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
