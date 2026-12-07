<h1 align="center">Flint-5080</h1>

<p align="center">
  <strong>The fastest Inkling 2 Mini inference engine on a single RTX 5080 16 GB</strong>, built from scratch for <code>sm_120a</code>.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/GPU-RTX%205080%20(sm__120a)-F35B25?style=flat-square&labelColor=141312" alt="RTX 5080 sm_120a" />
  <img src="https://img.shields.io/badge/Model-Inkling%202%20Mini%20%2B%20DFlash%202-2A2826?style=flat-square&labelColor=141312" alt="Inkling 2 Mini + DFlash 2" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-2A2826?style=flat-square&labelColor=141312" alt="Apache-2.0" /></a>
</p>

<p align="center">
  <strong>English</strong> · <a href="README_zh-CN.md">简体中文</a>
  &nbsp;&nbsp;|&nbsp;&nbsp;
  <a href="#design-philosophy">Design Philosophy</a> · <a href="#under-the-hood">Under the Hood</a> · <a href="#quick-start">Quick Start</a> · <a href="#architecture">Architecture</a>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/hero.png" />
    <source media="(prefers-color-scheme: light)" srcset="assets/hero_light.png" />
    <img src="assets/hero.png" alt="Flint-5080 vs Basalt, Strata, llama.cpp, and vLLM/SGLang on a single RTX 5080 16 GB" width="900" />
  </picture>
</p>

<details>
<summary><strong>Full benchmarks, telemetry &amp; numerical audit</strong></summary>

<br />

### Same-GPU Comparison (`agent48`, client-side per-case median)

Single **RTX 5080 16 GB** (`sm_120a`, 960 GB/s GDDR7), 48 **SWE-bench Verified** coding-agent sessions (3.4K–77.9K context, 1.33M prompt tokens, C1 greedy).

| Engine | Weights / KV / Spec | RAM Offload | Max Context | Prefill (tok/s) | Decode (tok/s) | Q4 Decode (38K–78K) | Wall Time |
|---|---|---|---:|---:|---:|---:|---:|
| **Flint-5080** | EXL3 3.3bpw + NF4/Q2/FP8 (12.6 GB) · NVFP4 KV · **Tree DFlash 2** | **0 GB** | **241K** | **11,228** | **520.0** | **511.1** | **147 s** |
| **Basalt** (`49fc44f`)\* | NVFP4-MX8 (19.6 GB) · NVFP4 KV · **DFlash 2** | 6.5 GiB | 92K | 9,368 | 289.8 | 281.2 | 194 s |
| **Strata** (`v0.2.25`) | SQ-10 (11.0 GB) · FP8 KV · **DFlash 2** | 0 GB | 92K | 3,657 | 240.2 | 209.2 | 485 s |
| **`llama.cpp`** (`dd6b0fad`) | `UD-Q3_K_XL` (13.6 GB) · Q8_0 KV · AR | 0 GB | 92K | 2,349 | 105.6 | 99.7 | 836 s |
| **vLLM / SGLang** | Official checkpoint (~20 GB) | 0 GB | — | OOM | OOM | OOM | OOM |

- **vs. Basalt (DFlash 2)**: **1.20×** prefill (**1.23×** pooled) · **1.79×** decode (**1.82×** med / **1.88×** pooled at 38K–78K) · **1.32×** wall time · **2.6×** max context · **0 GB** host RAM offload.
- **vs. Strata (DFlash 2)**: **3.07×** prefill · **2.16×** decode (**2.44×** at 38K–78K) · **3.30×** wall time · **2.6×** max context.
- **vs. `llama.cpp` (AR)**: **4.78×** prefill · **4.92×** decode (**5.13×** at 38K–78K) · **5.69×** wall time · **2.6×** max context.

*\*Per-case medians give all 48 tasks equal weight regardless of completion length (pooled client-side prefill / decode: Flint-5080 `10,854 / 502.9` with Q4 pooled `529.7`, Basalt `8,851 / 294.9`, Strata `3,333 / 245.7`, `llama.cpp` `2,123 / 102.9`). Basalt keeps the 19.6 GB official NVFP4/MXFP8 experts by offloading 6.5 GiB (1,060 experts + embedding) to host RAM (96.8% GPU cache hit rate); the other engines run 100% in VRAM. All 48/48 Flint-5080 cases finish cleanly with `tool_calls`.*

### Server Telemetry Breakdown

| Workload | Context | Decode (tok/s) | ms/round | tok/round | Prefill (tok/s) |
|---|---:|---:|---:|---:|---:|
| **`agent48` (48 SWE-bench cases)** | **3.4K–77.9K** (mean 27.6K) | **490.0** med / **488.5** pooled (peak **678.6**) | **10.69** med / **10.72** pooled | **5.23** med / **5.24** pooled | **11,055** pooled / **11,547** med |
| `agent48` Q4 (longest quartile) | 37.7K–77.9K | **519.0** pooled (peak **609.5** @ 77.9K) | **10.96** | 5.69 | **10,465** pooled |
| `short` (`chat` / `debug` / `review`) | 63–1,091 | **495.7–605.4** | **9.75–10.38** | 4.85–6.30 | **2,325–10,926** |
| AR `--no-spec` (`4K`, Forge) | 4,096 | **167.4** | 5.98 ms/tok | 1.00 | — |

*Isolated Forge `T=2048` prefill reaches **13,726 tok/s** (`149.2 ms`). Matched C2 (2 concurrent 256-token requests) reaches **512.9 tok/s** aggregate.*

### Model Setup & Numerical Audit

- **16 GB VRAM Residency**: `3.3 bpw` EXL3 target (`Maxrio/Inkling-2-Mini-exl3`, segmented MMA repack) + streamed `NF4-g16` / `UnembedQ2` / block-128 FP8 DFlash 2 drafter (`incoai/Inkling-2-Mini-DFlash2`) and shared FP8 unembed (`12.61 GB` total weights) + NVFP4 Full KV (`9 KiB/tok`) / 2-slot C2 BF16 SWA rings → **241,216 tokens** resident in 16 GB with the default 2,048-token prefill chunk and 4 GiB pinned host prefix cache ([VRAM budget](docs/model.md)).
- **Numerical Fidelity**: `3.3 bpw` EXL3 sits at `0.0121` teacher-forced FP64 KL from the ~20 GB official checkpoint; block-128 FP8 unembed adds `5.1e-5` agent KL; overflow-proof block-wise dynamic-scaled FP8 MoE prefill (`v ∈ [2, 46)`) achieves `0.00133` continuation KL vs exact FP32 MoE (`99.65%` top-1, lower than clamped FP16 prefill's `0.00139`) while `T <= 32` decode and short prefill remain bit-exact with zero target KLD from tree speculation, `UnembedQ2`, or `NF4-g16` drafting.
- **Scope**: Linux, single RTX 5080 (`sm_120a`), low concurrency (C1 first, C2 when feasible), text-only.

*Full archives: [protocol](docs/benchmark.md) · [decode spec & FP8 prefill](docs/findings/2026-12-07-decode-spec-and-fp8-prefill-opt.md) · [external comparison](docs/findings/2026-12-05-external-agent48-comparison.md) · [decode residual opt](docs/findings/2026-12-05-kld-decode-residual-opt.md) · [prefill SOL round 2](docs/findings/2026-12-05-prefill-sol-round2.md) · [decode SOL](docs/findings/2026-12-04-track-a-decode-sol-optimization.md)*

</details>

---

## Design Philosophy

> **Software is cheap now. Hardware is not.**

General-purpose inference engines exist because building a bespoke stack per model used to be too expensive in human engineering hours. Coding agents invert that equation: when software is cheap to write and verify, every abstraction layer kept for multi-model generality becomes an avoidable tax on the silicon in front of you.

### 1. Per-Model, Per-GPU Co-Design

With nothing to generalize beyond **Inkling 2 Mini + DFlash 2** on **RTX 5080 (`sm_120a`)**, `engine/` bakes exact model dimensions in at compile time and removes internal boundaries—co-designing segmented EXL3 weight layouts, hybrid `NVFP4 Full + BF16 SWA ring` KV arenas, cross-op fusions across all 48 looped layers, and a single conditional CUDA Graph covering drafting, verification, and on-GPU rollback.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/codesign.png" />
    <source media="(prefers-color-scheme: light)" srcset="assets/codesign_light.png" />
    <img src="assets/codesign.png" alt="Per-model, per-GPU co-design vs general-purpose engines" width="900" />
  </picture>
</p>

### 2. Whole-Graph Hot-Reload

Kernel optimization is an empirical search; rebuilding a binary and reloading 12.6 GB of weights on every edit kills iteration velocity.

`forge` pins weights and KV arenas in VRAM while syncing, incrementally compiling (`nvcc`), and `dlopen`-swapping the entire forward pass—kernels, fusions, stream topology, and CUDA Graphs—as a single `forward.so` in **1.33 s**, with live interleaved A/B timing and zero restart.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/forge.png" />
    <source media="(prefers-color-scheme: light)" srcset="assets/forge_light.png" />
    <img src="assets/forge.png" alt="forge 1.33 s edit-to-GPU hot-reload workbench" width="900" />
  </picture>
</p>

### 3. Agent-Native Engineering Loop

The repository is built around how coding agents actually iterate across stateless sessions:

| Command | Role |
|---|---|
| `bin/dev` | Build, server lifecycle, single-GPU lease status, and acceptance gates |
| `bin/forge` | Resident GPU hot-reload, interleaved A/B, and zero-restart profiling |
| `bin/bench` | Black-box OpenAI HTTP benchmarks and paired statistical comparison |
| `bin/weights` | Checkpoint inspection, offline repack, FP8 quantization, goldens, and `kld` |

- **Graded, executable verification**: Every CLI exposes `--json` output, remote 5080 sync, single-GPU lease locking, and archived runs (`.runs/`). Exact semantics are gated by bit-exact goldens, while MMA fusions and quantization are verified via FP64 teacher-forced `kld` and paired `agent48` benchmarks.
- **Cross-session memory**: Living docs stay updated in place, while dated GPU logs and **rejected dead ends** live in [docs/findings/](docs/findings/README.md) so fresh sessions never repeat failed paths.

---

## Under the Hood

What actually delivers 1.7×–4.7× decode speedups on `sm_120a`:

- **Segmented `sm_120a` EXL3 MMA**: Zero-VRAM-overhead offline weight repack + 22-bit compensated FP16 MMA reaches **88.7%** of RTX 5080's `960 GB/s` logical bandwidth floor on routed MoE projections (**82.0%** full MoE interval), with **0** `ptxas` register spills.
- **Hybrid Static KV Arenas**: Full Attention layers run `BLOCK_T=64` NVFP4 (`9 KiB/tok`) with cooperative Tensor Core attention while SWA layers stay in BF16 ring buffers—fitting **266K context** in 16 GB VRAM with `0 B` hot-path allocation.
- **Whole-Round Conditional CUDA Graph**: DFlash 2 drafting, 8-token verification, commit, and on-GPU rollback run inside a single conditional graph, cutting **360+ kernel launches/round** down to **11.34 ms/round**.
- **Block-128 FP8 Drafter & Shared Unembed**: Frees **777 MiB** of VRAM (`max_context` 181K → **266K**) and speeds up decode by 10–13% at only `5.1e-5` agent KL.

---

## Quick Start

**Requirements**: Linux with one **RTX 5080 16 GB** (`sm_120a`), CUDA 13.0+, CMake, Ninja, C++20 compiler, Rust toolchain, and Python 3.11+ for offline tooling (the production `server` binary has **zero Python dependency**).

Copy `.dev.toml.example` to `.dev.toml` and set `[remote].enabled = false` when running directly on the 5080 host (or configure SSH for remote development).

### 1. Prepare Weights

Download [`Maxrio/Inkling-2-Mini-exl3`](https://huggingface.co/Maxrio/Inkling-2-Mini-exl3) (`3.3bpw`) and [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2), then repack the EXL3 target once on the execution host:

```bash
./bin/weights repack \
  --path /path/to/raw/Maxrio--Inkling-2-Mini-exl3--3.3bpw \
  --out /path/to/repacked/Maxrio--Inkling-2-Mini-exl3--3.3bpw
```

*(Recommended)* Quantize the drafter and shared unembed to block-128 FP8 (`max_context` 181K → **266K**, +10–13% decode speed):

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

Endpoints: `POST /v1/chat/completions` (SSE & JSON, reasoning, incremental tool calls), `POST /v1/responses`, `POST /v1/messages` (+ `/count_tokens`), `GET /ready`, `GET /metrics`.

---

## Architecture

```text
OpenAI Chat & Responses + Anthropic Messages HTTP (SSE / JSON, /ready, /metrics)
        │
        ▼
server/   Thin single-crate Rust shell
          Multi-protocol HTTP, tokenization, Jinja templates, incremental reasoning/tool parsers
        │
        │  Request-level C ABI (engine/include/engine_api.h)
        ▼
engine/   Self-contained C++/CUDA sm_120a engine
          safetensors mmap loader, static VRAM arenas (NVFP4 Full KV / BF16 SWA KV),
          two-tier VRAM + host-RAM prefix cache, C1/C2 scheduler, CUDA Graphs, AR + DFlash 2
```

The same `sm_120a` kernel core builds into two modes: a single native **`server`** binary statically linked against `libengine.a`, and the resident **`forge-host` + `forward.so`** workbench.

- [docs/architecture.md](docs/architecture.md) — system blueprint, module boundaries, and tooling
- [docs/model.md](docs/model.md) — Inkling 2 Mini structure, weight layouts, and 5080 SOL roofline budget
- [docs/benchmark.md](docs/benchmark.md) — fixed evaluation protocol, workloads, and acceptance gates
- [docs/findings/](docs/findings/README.md) — dated GPU experiments, KL audits, and rejected dead ends

---

## License

Licensed under the [Apache License 2.0](LICENSE).
