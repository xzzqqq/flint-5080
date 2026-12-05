# External `agent48` Comparison on RTX 5080 16 GB (Flint-5080 vs Basalt vs Strata vs `llama.cpp`)

**Date**: 2026-12-05  
**Hardware**: One NVIDIA GeForce RTX 5080 (GB203, `sm_120a`, 84 SMs, 16,303 MiB GDDR7 @ 960 GB/s, driver `580.105.08`, 360 W limit) on Intel Core i9-13900K (24C/32T, AVX2 + AVX-VNNI), 125 GiB DDR5 RAM, PCIe 5.0 x16  
**Protocol**: Full 48-case `coding_agent_48` SWE-bench Verified suite (`workloads/agent48_cases.json.gz`, SHA-256 `9765049dc3f41cc0af18e25ab7b6ac338d7f52dd2f48fa5139fb4b376a06b4f6`), C1 greedy, `reasoning_effort = "max"`, `max_tokens = 8192`, zero warmup, one cold-nonce measured round per case, loopback HTTP on the GPU host (`1,325,569` identical prompt tokens, `0` cached prompt tokens across all four engines).

---

## 1. Summary Comparison (Unified Client-Side Timings)

All rates below use the same client-side streaming measurement across all four archives: pooled prefill $= \sum \text{prompt\_tokens} / \sum \text{TTFT}$, pooled effective decode $= \sum(\text{completion\_tokens} - 1) / \sum(\text{E2E} - \text{TTFT})$, where TTFT ends at the first nonempty `content`, `reasoning_content`, or `tool_calls` delta. Wall time is the full suite elapsed duration from the bench archive.

| Engine | Total Weights | Host RAM Offload | KV & Speculative | Max Context | Peak VRAM | Cases (`finish_reason`) | Completion Tokens | Wall Time | Prefill (tok/s) | Decode (tok/s) | Decode / TB/s | Median TTFT / E2E |
|---|---:|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| **Flint-5080** (`@kld-decode-agent48`) | **12.60 GB** | **0 GB** (100% VRAM) | NVFP4 Full / BF16 SWA · **DFlash 2** | **265,536** | ~15.4 GiB\* | 48/48 (48 `tool_calls`) | 16,930 | **174.01 s** (`2m 54s`) | **9,725.6** | **461.8** | **481.1** | **2.50 s / 2.87 s** |
| **Basalt** (`@ext-basalt-dflash2-nvfp4kv-agent48`) | 19.59 GB | 6.5 GiB (1,060 experts + emb) | NVFP4 Full / FP8 SWA · **DFlash 2** | 92,160 | 15,525 MiB | 48/48 (48 `tool_calls`) | 12,641 | 193.98 s (`3m 14s`) | 8,851.0 | 294.9 | 307.1 | 2.53 s / 3.26 s |
| **Strata** (`@ext-strata-dflash2-agent48`) | 11.02 GB | 0 GB (100% VRAM) | FP8 target KV · **DFlash 2** | 92,160 | 14,211 MiB | 48/48 (48 `tool_calls`) | 21,302 | 485.27 s (`8m 05s`) | 3,332.7 | 245.7 | 255.9 | 6.83 s / 7.97 s |
| **`llama.cpp`** (`@ext-llamacpp-agent48`) | 13.63 GB | 0 GB (100% VRAM) | Q8_0 K/V · AR | 92,160 | 15,573 MiB | 48/48 (47 `tool_calls`, 1 `length`) | 21,632 | 835.75 s (`13m 56s`) | 2,122.5 | 102.9 | 107.2 | 10.58 s / 12.78 s |

*\*Flint-5080 pre-allocates static VRAM arenas against a 512 MiB reserve (`15,366 MiB` sampled under `prefill_chunk_size = 1024`; `prefill_chunk_size = 2048` trades 2,496 KV positions with 0 B extra headroom loss).*

Flint-5080 speedup on matched RTX 5080 16 GB hardware:

- **vs Basalt + DFlash 2 (NVFP4 KV, 6.5 GiB RAM spill)**: **1.10×** prefill (**1.13×** in Q4; paired `client_ttft_ms` **1.11×**, 95% CI `[1.08×, 1.16×]`), **1.57×** pooled decode (**1.72×** median: `498.0` vs `289.8 tok/s`; **1.63×** Q4 pooled / **1.84×** Q4 median), **1.11×** total wall time (**1.18×** paired `client_e2e_ms`, 95% CI `[1.08×, 1.28×]`, even while generating 34% more completion tokens), **2.88×** max context (`266K` vs `92K`), and **zero** host RAM offload.
- **vs Strata + DFlash 2 (zero offload)**: **2.92×** prefill, **1.88×** decode (**2.32×** in Q4), **2.79×** total wall time, **2.88×** max context capacity (`266K` vs `92K`).
- **vs `llama.cpp` (AR, zero offload)**: **4.58×** prefill, **4.49×** decode (**4.94×** in Q4), **4.80×** total wall time, **2.88×** max context capacity.

*(Internal engine telemetry on the same runs: Flint-5080 reports `9,928.9 tok/s` pooled prefill and `441.46 tok/s` pooled decode at `11.34 ms/round` / `5.01 tok/round`, see [2026-12-05-kld-decode-residual-opt.md](2026-12-05-kld-decode-residual-opt.md); Basalt reports `9,028.7 tok/s` pooled prefill, `282.4 tok/s` pooled decode, `73.5%` draft acceptance, and `96.80%` decode expert GPU cache hit rate with `0` memory shortages.)*

---

## 2. Prompt-Length Quartile Breakdown (Q1–Q4)

Each quartile contains 12 cases. Cells report **pooled prefill / effective decode** in `tok/s` (client-side).

| Quartile | Prompt Range (Total) | Flint-5080 | Basalt + DFlash 2 | Strata + DFlash 2 | `llama.cpp` | Flint vs Basalt (Prefill / Decode) | Flint vs Strata (Prefill / Decode) | Flint vs `llama.cpp` (Prefill / Decode) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Q1** | 3.4K–15.1K (`123,071`) | **10,268 / 469.0** | 8,655 / 308.3 | 4,076 / 280.4 | 2,561 / 111.4 | **1.19× / 1.52×** | 2.52× / 1.67× | 4.01× / 4.21× |
| **Q2** | 16.0K–25.0K (`248,576`) | **10,204 / 403.9** | 9,652 / 276.2 | 3,808 / 234.8 | 2,425 / 105.0 | **1.06× / 1.46×** | 2.68× / 1.72× | 4.21× / 3.85× |
| **Q3** | 24.5K–36.1K (`352,471`) | **9,968 / 511.1** | 9,574 / 299.7 | 3,542 / 244.8 | 2,265 / 102.6 | **1.04× / 1.71×** | 2.81× / 2.09× | 4.40× / 4.98× |
| **Q4** | 37.7K–77.9K (`601,451`) | **9,312 / 480.7** | 8,242 / 294.1 | 2,966 / 207.0 | 1,889 / 97.3 | **1.13× / 1.63×** | **3.14× / 2.32×** | **4.93× / 4.94×** |
| **Q1 → Q4 change** | — | **−9.3% / +2.5%** | −4.8% / −4.6% | −27.2% / −26.2% | −26.2% / −12.7% | — | — | — |

Per-quartile wall time (sum of client request durations, excluding inter-request dispatch) and completion token counts:

| Quartile | Flint-5080 (Wall s / Toks) | Basalt + DFlash 2 (Wall s / Toks) | Strata + DFlash 2 (Wall s / Toks) | `llama.cpp` (Wall s / Toks) |
|---|---:|---:|---:|---:|
| **Q1** | 26.46 s / 6,802 | 24.61 s / 3,216 | 57.83 s / 7,762 | 65.65 s / 1,973 |
| **Q2** | 33.43 s / 3,676 | 35.53 s / 2,712 | 103.20 s / 8,914 | 197.81 s / 10,022 |
| **Q3** | 41.19 s / 2,992 | 47.39 s / 3,180 | 106.45 s / 1,712 | 191.38 s / 3,679 |
| **Q4** | 71.76 s / 3,460 | 84.95 s / 3,533 | 216.79 s / 2,914 | 379.43 s / 5,958 |

---

## 3. Configurations & Reproducibility

### Flint-5080

- **Revision**: `kld-decode-v1` on top of `4d9149b` / `76f7b79` (cluster-free single-pass `BlockResidual`, `MsgGate` padding, 16-split drafter SWA; CUDA 13.0.88, `sm_120a`, Rust 1.99.1).
- **Weights**: `Maxrio/Inkling-2-Mini-exl3` (`3.3bpw`, `moe_attn_segmented`) + `incoai/Inkling-2-Mini-DFlash2` with block-128 FP8 drafter and shared unembed (`12,603,535,360` bytes / `12.60 GB` / `11.74 GiB` resident weights arena).
- **Runtime**: NVFP4 Full KV, BF16 SWA and drafter KV, DFlash 2 width 8, CUDA Graphs, `prefill_chunk_size = 2048`, zero GPU prefix snapshots, 512 MiB reserve (`max_context = 265,536`), zero CPU offload.
- **Archive**: `@kld-decode-agent48` (`20261205T052751.217563Z-bench-run-df8da327.json`; previous `@prefill-r2-agent48` archive `20261204T203438.387425Z-bench-run-6232ce9e.json`).

### Basalt + DFlash 2

- **Revision**: `jesdga95/basalt` `main` commit `49fc44f3fdf44429c3314c5bd724fdbcbb1c2ee8` (`v0.6.2` + 512 commits, 2026-12-04), built from source with CUDA 13.0.88 + GCC 15.3.0, `-DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=inkling2` (`sm_120`).
- **Weights**: `lzty/Inkling-2-Mini-Basalt-Packs` `Inkling-2-Mini-NVFP4-MX8-DFlash2.basalt` (`19,591,697,818` bytes / `19.59 GB`, SHA-256 `db4ac08ee5595502d0059041bd4050d565f1994af32ab6c3db3813890818d318`). Keeps the official checkpoint's NVFP4 experts (layers 0–19) and MXFP8 experts (layers 20–23) bit-for-bit, Q8_0 dense projections and output head, BF16 token embedding in page-locked RAM, and embedded DFlash 2 drafter with Basalt's default 32,768-token draft vocabulary (`data/draft-vocab/inkling2-dflash2.txt`).
- **Placement & Offload**: On 16 GB VRAM at `--max-context 92160 --kv nvfp4 --vram-reserve-mib 512`, Basalt places `10.7 GiB` on GPU (`1.14 GiB` dense + `0.49 GiB` DFlash 2 + `9.19 GiB` / `2,012` permanent experts + `572 MiB` prompt staging + `1,122 MiB` KV pool) and `6.5 GiB` in host RAM (`0.86 GiB` embedding + `5.41 GiB` / `1,060` spilled experts computed by 15 CPU worker threads on the i9-13900K during decode). Elastic copy-back + prompt loan dynamically cache up to `~507–643` spilled experts on GPU while KV permits, achieving `96.80%` decode expert cache hits across `agent48` (`15,525 MiB` peak sampled VRAM, `0` memory shortages). *(Setting `--max-context 262144` increases permanently spilled experts from `1,060` to `1,426`.)*
- **Launch**:
  ```sh
  ./bin/basalt serve Inkling-2-Mini-NVFP4-MX8-DFlash2.basalt \
    --host 127.0.0.1 --port 8080 --max-running 1 --max-context 92160 \
    --kv nvfp4 --vram-reserve-mib 512 --prompt-cache-root 0 \
    --conversation-cache-mib 0 --answer-room 0 --thinking-loop-tokens 0 \
    --vision off
  ```
  *(`--answer-room 0 --thinking-loop-tokens 0` disable Basalt's synthetic thinking-budget wrap-up and loop-break overrides so greedy trajectories match raw model generation like the other three engines.)*
- **Archive**: `@ext-basalt-dflash2-nvfp4kv-agent48` (`20261204T173729.365038Z-bench-run-2057e5da.json`).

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

## 4. Notes on Scope & Tradeoffs

- **Two distinct 16 GB design points (Flint-5080 vs Basalt)**:
  - **Flint-5080** compresses weights to `3.3 bpw` EXL3 + block-128 FP8 (`12.60 GB`) to stay **100% resident in 16 GB VRAM** with **266K context**, zero CPU offload, and the highest decode and prefill throughput across all four quartiles (`9,726` prefill / `461.8` pooled decode / `498.0` median decode).
  - **Basalt** preserves the official ~20 GB NVFP4/MXFP8 routed experts (reported mean KLD `~0.0067` with `--kv nvfp4` vs BF16-expanded reference on 100 WikiText chunks, closer to the official checkpoint than `3.3 bpw` EXL3's `0.0121` weight KLD) by spilling `6.5 GiB` (embedding + 1,060 experts) into host RAM and computing misses on the i9-13900K CPU pool. Even with 96.8% GPU expert hits via elastic copy-back and prompt loan, the larger weights and remaining CPU-spilled misses cap decode at `294.9 tok/s` pooled (`289.8` median) and constrain max context to `92K` at this spill tier.
- **Single-request 86K probes**: All external engines accepted an 86,626-token streamed chat request with a tool definition and `stream_options.include_usage`. Strata emitted `reasoning_content` and a parsed tool call; Basalt (`--answer-room 0`) streamed `reasoning_content` at `7,647 tok/s` prefill / `310.2 tok/s` decode to the 256-token probe cap (and emitted a parsed `report_number` tool call under default `--answer-room auto`), then finished `48/48` `tool_calls` across `agent48`; `llama.cpp` reached the 256-token probe cap without emitting a visible reasoning/tool delta and subsequently returned 47 parsed `tool_calls` finishes across `agent48`.
- **Greedy trajectory variance**: Different weight quantizations produce different completion token totals under greedy decoding (`16,930` vs `12,641` vs `21,302` vs `21,632`), which affects total wall time in addition to per-token prefill/decode rates.
- **Why vLLM / SGLang are excluded from the 16 GB table**: The official `thinkingmachines/Inkling-2-Mini` mixed NVFP4/MXFP8 checkpoint (~20 GB) and existing community W4A16 checkpoints (`16.6–19.8 GB`) exceed 16 GiB VRAM before adding runtime overhead, 86K+ KV cache, and a drafter; neither framework currently supports sub-4-bit checkpoints for `inkling2`.
