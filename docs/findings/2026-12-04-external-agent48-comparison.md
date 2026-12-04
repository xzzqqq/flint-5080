# External `agent48` Comparison on RTX 5080 16 GB (Flint-5080 vs Strata vs `llama.cpp`)

**Date**: 2026-12-04  
**Hardware**: One NVIDIA GeForce RTX 5080 (GB203, `sm_120a`, 84 SMs, 16,303 MiB GDDR7 @ 960 GB/s, driver `580.105.08`, 360 W limit)  
**Protocol**: Full 48-case `coding_agent_48` SWE-bench Verified suite (`workloads/agent48_cases.json.gz`, SHA-256 `9765049dc3f41cc0af18e25ab7b6ac338d7f52dd2f48fa5139fb4b376a06b4f6`), C1 greedy, `reasoning_effort = "max"`, `max_tokens = 8192`, zero warmup, one cold-nonce measured round per case, loopback HTTP on the GPU host (`1,325,569` identical prompt tokens, `0` cached prompt tokens across all three engines).

---

## 1. Summary Comparison (Unified Client-Side Timings)

All rates below use the same client-side streaming measurement across all three archives: pooled prefill $= \sum \text{prompt\_tokens} / \sum \text{TTFT}$, pooled effective decode $= \sum(\text{completion\_tokens} - 1) / \sum(\text{E2E} - \text{TTFT})$, where TTFT ends at the first nonempty `content`, `reasoning_content`, or `tool_calls` delta. Wall time is the full suite elapsed duration from the bench archive.

| Engine (zero CPU offload) | Total Weights | KV & Speculative | Max Context | Peak VRAM | Cases (`finish_reason`) | Completion Tokens | Wall Time | Prefill (tok/s) | Decode (tok/s) | Decode / TB/s | Median TTFT / E2E |
|---|---:|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| **Flint-5080** (`@prefill-opt-agent48`) | **12.60 GB** | NVFP4 Full / BF16 SWA · **DFlash 2** | **268,032** | 15,366 MiB | 48/48 (47 `tool_calls`, 1 `length`) | 18,497 | **289.01 s** (`4m 49s`) | **5,315.1** | **478.7** | **498.7** | **4.54 s / 4.90 s** |
| **Strata** (`@ext-strata-dflash2-agent48`) | 11.02 GB | FP8 target KV · **DFlash 2** | 92,160 | 14,211 MiB | 48/48 (48 `tool_calls`) | 21,302 | 485.27 s (`8m 05s`) | 3,332.7 | 245.7 | 255.9 | 6.83 s / 7.97 s |
| **`llama.cpp`** (`@ext-llamacpp-agent48`) | 13.63 GB | Q8_0 K/V · AR | 92,160 | 15,573 MiB | 48/48 (47 `tool_calls`, 1 `length`) | 21,632 | 835.75 s (`13m 56s`) | 2,122.5 | 102.9 | 107.2 | 10.58 s / 12.78 s |

Flint-5080 speedup on matched RTX 5080 16 GB hardware:

- **vs Strata + DFlash 2**: **1.59×** prefill, **1.95×** decode (**2.16×** in Q4), **1.68×** total wall time, **2.91×** max context capacity (`268K` vs `92K`).
- **vs `llama.cpp` (AR)**: **2.50×** prefill, **4.65×** decode (**4.59×** in Q4), **2.89×** total wall time, **2.91×** max context capacity.

*(Flint-5080's internal server-side telemetry on the same run reports `5,374 tok/s` pooled prefill and `459.17 tok/s` pooled decode; see [2026-12-04-prefill-optimization.md](2026-12-04-prefill-optimization.md).)*

---

## 2. Prompt-Length Quartile Breakdown (Q1–Q4)

Each quartile contains 12 cases. Cells report **pooled prefill / effective decode** in `tok/s` (client-side).

| Quartile | Prompt Range (Total) | Flint-5080 | Strata + DFlash 2 | `llama.cpp` | Flint vs Strata (Prefill / Decode) | Flint vs `llama.cpp` (Prefill / Decode) |
|---|---|---:|---:|---:|---:|---:|
| **Q1** | 3.4K–15.1K (`123,071`) | **5,713 / 461.5** | 4,076 / 280.4 | 2,561 / 111.4 | 1.40× / 1.65× | 2.23× / 4.14× |
| **Q2** | 16.0K–25.0K (`248,576`) | **5,599 / 504.7** | 3,808 / 234.8 | 2,425 / 105.0 | 1.47× / 2.15× | 2.31× / 4.81× |
| **Q3** | 24.5K–36.1K (`352,471`) | **5,446 / 458.2** | 3,542 / 244.8 | 2,265 / 102.6 | 1.54× / 1.87× | 2.40× / 4.47× |
| **Q4** | 37.7K–77.9K (`601,451`) | **5,065 / 446.8** | 2,966 / 207.0 | 1,889 / 97.3 | **1.71× / 2.16×** | **2.68× / 4.59×** |
| **Q1 → Q4 change** | — | **−11.3% / −3.2%** | −27.2% / −26.2% | −26.2% / −12.7% | — | — |

Per-quartile wall time (sum of client request durations, excluding inter-request dispatch) and completion token counts:

| Quartile | Flint-5080 (Wall s / Toks) | Strata + DFlash 2 (Wall s / Toks) | `llama.cpp` (Wall s / Toks) |
|---|---:|---:|---:|
| **Q1** | 27.91 s / 2,951 | 57.83 s / 7,762 | 65.65 s / 1,973 |
| **Q2** | 62.74 s / 9,272 | 103.20 s / 8,914 | 197.81 s / 10,022 |
| **Q3** | 71.24 s / 2,998 | 106.45 s / 1,712 | 191.38 s / 3,679 |
| **Q4** | 126.05 s / 3,276 | 216.79 s / 2,914 | 379.43 s / 5,958 |

---

## 3. Configurations & Reproducibility

### Flint-5080

- **Revision**: `53b9d723` / `b54d8a7c` (CUDA 13.0.88, `sm_120a`, Rust 1.99.1).
- **Weights**: `Maxrio/Inkling-2-Mini-exl3` (`3.3bpw`, `moe_attn_segmented`) + `incoai/Inkling-2-Mini-DFlash2` with block-128 FP8 drafter and shared unembed (`12,603,535,360` bytes / `12.60 GB` / `11.74 GiB` resident weights arena).
- **Runtime**: NVFP4 Full KV, BF16 SWA and drafter KV, DFlash 2 width 8, CUDA Graphs, `prefill_chunk_size = 1024`, zero GPU prefix snapshots, 512 MiB reserve (`max_context = 268,032`), zero CPU offload.
- **Archive**: `@prefill-opt-agent48` (`20261203T181759.693279Z-bench-run-4e98dbef.json`).

### Strata + DFlash 2

- **Revision**: `Niko1221/Strata` v0.2.25 HTTP frontend (`781d7d55abe30e99eb9394a8601f68536cf99f6c`) + official CUDA 13.0 Linux `strata-inkling` binary 0.1.73 (`5fc48465d8f74f3ea66c0ba0668bed2ddcba90d2`, `sm_120` in build manifest).
- **Weights**: `strata-engine/Inkling-2-Mini-Strata` `Inkling-2-Mini-SQ-10.strata` (`5623ceb4`, `10,471,526,400` bytes) + `strata-engine/Inkling-2-Mini-DFlash2` `Inkling-2-Mini-DFlash2-mix.safetensors` (`04ecd36f`, `551,600,700` bytes) = `11.02 GB` total.
  - *Tier selection*: Strata's placement estimator projected `1.79 GB` of host-offloaded experts for `SQ-15` (`14.35 GB`) at `92,160` context, so `SQ-10` was selected to keep all 3,072 experts and drafter codebooks 100% GPU resident (`14,211 MiB` peak sampled VRAM, KV offload off, disk conversation cache disabled).
- **Launch**: `strata-inkling --serve --native Inkling-2-Mini-SQ-10.strata --max-context 92160 --parallel 1 --kv fp8 --kv-offload off --draft on` behind `Strata/terminal/serve/server.py` with `STRATA_INK_DFLASH2_CODEBOOK=gpu`.
- **Archive**: `@ext-strata-dflash2-agent48` (`20261204T074025.168253Z-bench-run-29fcb475.json`).

### `llama.cpp`

- **Revision**: `ggml-org/llama.cpp` commit `dd6b0fadf77357ac8ddd51b597ae72322e8237b1`, built with CUDA 13.0 for `sm_120`.
- **Weights**: `unsloth/Inkling-2-Mini-GGUF` `Inkling-2-Mini-UD-Q3_K_XL.gguf` (`8078d149`, `13,631,779,296` bytes / `13.63 GB`). All tensors on `CUDA0`, `Q8_0` K/V cache on GPU, `92,160` context, `15,573 MiB` peak sampled VRAM, zero CPU offload, autoregressive decoding.
- **Launch**:
  ```sh
  llama-server -m Inkling-2-Mini-UD-Q3_K_XL.gguf \
    -ngl 999 -ot '.*=CUDA0' --fit off -c 92160 -np 1 -ctk q8_0 -ctv q8_0 \
    -fa on -b 512 -ub 256 --jinja --reasoning-format deepseek --cache-ram 0 \
    --host 127.0.0.1 --port 8080
  ```
- **Archive**: `@ext-llamacpp-agent48` (`20261204T073207.942782Z-bench-run-437a1040.json`).

---

## 4. Notes on Scope

- **Single-request probes**: Both external engines accepted an 86,626-token streamed chat request with a tool definition and `stream_options.include_usage`. Strata emitted `reasoning_content` and a parsed tool call; `llama.cpp` reached the probe's 256-token cap without emitting a visible reasoning/tool delta, and subsequently returned 47 parsed `tool_calls` finishes across `agent48` (its reasoning field was not separately audited).
- **Greedy trajectory variance**: Different weight quantizations produce slightly different completion token totals under greedy decoding (`18,497` vs `21,302` vs `21,632`), which affects total wall time in addition to per-token prefill/decode rates.
- **Why vLLM / SGLang are excluded from the 16 GB table**: The official `thinkingmachines/Inkling-2-Mini` mixed NVFP4/MXFP8 checkpoint (~20 GB) and existing community W4A16 checkpoints (`16.6–19.8 GB`) exceed 16 GiB VRAM before adding runtime overhead, 86K+ KV cache, and a drafter; neither framework currently supports sub-4-bit checkpoints for `inkling2`.
