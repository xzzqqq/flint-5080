# NVFP4 Full Attention Optimization (Prefill & Decode) on RTX 5080

**Date**: 2026-11-30  
**Base revision**: `469ed5d1d93c695f48dff1bed1e14eaadb760666`  
**Hardware**: One NVIDIA GeForce RTX 5080 (GB203, `sm_120a`, 84 SMs, 16,303 MiB GDDR7 @ 960 GB/s, driver 580.105.08, 360 W limit)  
**Software**: CUDA 13.0.88, CMake 3.22.1, Ninja 1.10.1, Rust 1.99.1. Inkling 2 Mini EXL3 3.3 bpw + DFlash 2 (verify width 8, 450 MiB scratch, 0 GPU snapshot slots, 512 MiB reserve)  
**Final `forward.so` SHA-256**: `46f88ccbbbce8277550d170f4443ed9d5f1ce65d47af07af45279d210cb98b80` (all 77 CUDA `.text` sections byte-identical to `phase3-scheme-b-p4` `c30ac53ef287c0bf33cdc8ef2c8382a241877b923298cfc1beeb56dd1d74b5cb`)

---

## Executive Summary

After the initial NVFP4 Target Full KV rollout (`2026-11-28-nvfp4-full-kv.md`), 55K DFlash 2 decode was still `~4.7 ms/rnd` slower than BF16 (`58.09` vs `53.36 ms/rnd`) and 128K cold prefill took `645.5 s`. This round replaces the legacy SIMT `Flash<Mode::Nvfp4>` kernel with dedicated `sm_120a` Tensor Core kernels (`Nvfp4DecodeMma`, `Nvfp4PrefillMma`, `Nvfp4DecodeT1`), upgrades NVFP4 Full KV to a `BLOCK_T = 64` block-major layout, and lifts `submodules.cpp` prefill attention chunking from 32 to scratch-aware 256 tokens.

**Headline end-to-end production results (HTTP over `remote_loopback`, RTX 5080):**

- **55K decode (`psf__requests-1142`, DFlash 2 `T=8`)**: NVFP4 Full Attention (8 visits) dropped **24.8×** (`18.995 ms → 0.764 ms`, `~70%` of the `0.530 ms` 960 GB/s NVFP4 GDDR7 floor); HTTP round latency dropped from **`58.09 → 39.29 ms/rnd`** (`−18.80 ms/rnd`, beating historical BF16 `53.36 ms/rnd` by **`14.07 ms/rnd`**); decode throughput rose **`+52.1%`** (`86.71 → 131.90 tok/s`).
- **128K cold prompt (exact Tier 4 131,000-token replay)**:
  - Prefill: **`645.524 s → 295.935 s`** (**2.18×**, saving **349.6 s**; isolated 128K $O(L^2)$ Full Attention fell **~23.5×** from `~287 s → 12.20 s`).
  - Decode: **`83.592 → 39.548 ms/rnd`** (**2.11×**; 128K decode is now within `3.2 ms/rnd` of 63-token `short_chat`).
  - Turn-2 live continuation (131,255 reused tokens): **`298.0 → 127.3 ms`** prefill, **`83.21 → 38.70 ms/rnd`** decode.
- **`agent` suite (4 SWE-bench Verified prompts, 10.8K–55.2K)**: paired geomean prefill **`0.687×` (−31.3%)**, round latency **`0.813×` (−18.7%)**, decode throughput **`1.180×` (+18.0%)**, E2E **`0.691×` (−30.9%)**.
- **`short` suite**: paired geomean prefill **`0.811×` (−18.9%)**, round latency **`0.982×`**, decode throughput **`1.019×`**.
- **Numerical accuracy**: BF16-reference `agent --continuation 256` mean KL improved from Tier 2's `0.001548` (p95 `0.01057`) to **`0.001445`** (p95 **`0.007748`**, Top-1 **635/640**). All 7 `dev check --gpu` groups (11/11 CTests, `e2e-golden`, `runtime-golden`, 0 B teardown) and 6/6 HTTP canaries pass.

---

## 1. Architectural & Design Decisions

### 1.1 Why NVFP4 `T=8` Decode Was Compute-Bound on SIMT

For Inkling 2 Mini (`GQA = 24Q / 8KV = 3`, `head_dim = 128`), DFlash 2 verify (`T = 8`) shares each KV head across `M_q = 8 × 3 = 24` query vectors. Compressing KV by `3.56×` from `512 B/tok/head` (BF16) to `144 B/tok/head` (NVFP4: `64 B` data + `8 B` scale × 2) raises `T=8` arithmetic intensity from `24.0 FLOP/B` to **`85.3 FLOP/B`**. Saturating 960 GB/s GDDR7 therefore requires **`81.9 TFLOPS`**, exceeding RTX 5080's entire FP32 SIMT peak (`56.3 TFLOPS` dense). On `sm_120a`, Tensor Cores are mandatory even for `T=8` decode.

### 1.2 RTX 5080 (`sm_120a`) Tensor Core Tiers and Scheme A / B / C Trade-offs

Consumer Blackwell (`sm_120a`, no `tcgen05` UMMA) exposes warp-level `mma.sync.aligned` with distinct GeForce throughput tiers (official 2.62 GHz dense boost ratings):

| Precision & instruction | RTX 5080 dense peak | Ridge point @ 960 GB/s | Role in this study |
|---|---:|---:|---|
| FP32 SIMT | 56.3 TFLOPS | 58.6 FLOP/B | Legacy `Flash<Mode::Nvfp4>` |
| FP16/BF16 MMA (`f32.f16.f16.f32`, FP32 acc) | 112.6 TFLOPS | 117 FLOP/B | GeForce half-rate; used for `Q @ K^T` in Schemes A & B, and `P @ V` in Scheme A |
| FP16 MMA (`f16.f16.f16.f16`, FP16 acc) | 225.1 TFLOPS | 234 FLOP/B | Full-rate 2×; used for inner-tile `P @ V` in **Scheme B** (promoted to FP32 outer accumulator) |
| NVFP4 MMA (`m16n8k64.kind::mxf4nvf4`, FP32 acc) | 900.5 TFLOPS | 938 FLOP/B | Native 16-element `ue4m3` block-scaled FP4; evaluated for `Q @ K^T` in **Scheme C** |

**Key precision and layout invariants:**

1. **Exact FP16 register dequantization (Schemes A & B)**: `E2M1` (1-bit mantissa) × `E4M3` (3-bit mantissa) has ≤ 5 mantissa bits and is **100% mathematically exact in FP16** (10-bit mantissa, exceeding BF16's 7 bits). Using `sm_120a` `cvt.rn.f16x2.e2m1x2` + `cvt.rn.f16x2.e4m3x2` + `mul.rn.f16x2` directly in registers keeps unshifted E4M3 scales inside FP16 normal range and folds `kNvfp4InvScaleShift = 0.0625f` once into FP32 score scaling (`QK^T`) and the final output epilogue (`PV`). `kNvfp4BlockSize = 16` matches `m16n8k16`'s `K = 16` 1:1.
2. **Why `P @ V` cannot cleanly use native FP4 MMA (`m16n8k64.kind::mxf4nvf4`)**:
   - *Reduction-axis mismatch*: block-scaled FP4 MMA requires 16-element `ue4m3` scales along the reduction axis (`K_mma`), which for `P @ V` is the token axis (`seq_len`), whereas `V` is quantized along `head_dim`.
   - *Softmax probability sparsity*: `E2M1` has only a `12:1` intra-block dynamic range (`6 / 0.5`), crushing long-tail attention weights `< 0.04` to zero whenever a 16-key block contains a sharp peak.
3. **Why Scheme B (single-pass `0.25f`-scaled FP16 `P @ V` + FP32 outer accumulator) won**:
   - Scaling per-tile softmax probabilities `P ∈ [0, 1]` by `0.25f` before `MmaHalf` (and multiplying back by `4.0f` when merging into the persistent FP32 `O_acc`) guarantees zero FP16 overflow even at worst-case `64 × 6 × 448` while delivering full-rate **225.1 TFLOPS** on `P @ V` (combined Scheme B ceiling **150 TFLOPS**, ~1.8× headroom above `T=8`'s 82 TFLOPS bandwidth requirement).
   - **Rejected dead end — double-pass PV residual compensation (Phase 1)**: Trying to satisfy the legacy `1e-5` synthetic FP32 oracle via 3× `MmaHalf` (`hi`, `err`, `lo` + `residual`) inflated `Nvfp4DecodeMma` to **168 regs/thread** (16.4% occupancy) and ran slower than pure FP32-acc Scheme A (`38.34` vs `38.26 ms`). Removing it in Phase 2/3 cut registers to **112/thread**, doubled occupancy (`16.4% → 30.8%`), and *improved* agent continuation mean KL (`0.001603 → 0.001445`).
4. **Why Scheme C (`m16n8k64.kind::mxf4nvf4` for `Q @ K^T`) was rejected for production (Phase 4)**:
   - See §3 for full matched numbers. In brief: `T=8` decode was already near the 960 GB/s GDDR7 wall under Scheme B, so Scheme C changed whole-model decode by `≤ 0.03 ms` (`37.282 → 37.263 ms` at 55K; `37.732 → 37.754 ms` at 128K). On 128K prefill, Scheme C sped up isolated Full Attention by **1.57×** (`12.20 → 7.79 s`, saving `4.41 s` = `~1.5%` of total 296 s prefill), at the cost of **+49.7% agent continuation mean KL** (`0.001445 → 0.002162`, Top-1 `635 → 631/640`) for All-C and **+19.7%** (`0.001729`, still worse than Tier 2 `0.001548`) for Prefill-C / Decode-B. Revisit only if future EXL3 MoE prefill optimization brings linear 128K prefill into the tens-of-seconds regime and Q-quantization error is mitigated.

### 1.3 Block-Major (`BLOCK_T = 64`) KV Layout, Swizzle, and Split-KV Policy

- **KV layout (`engine/src/loader/kv_layout.h`)**: Switched from token-major `[cap][8][64B / 8B]` (which suffered 32.7% prefill / 66.4% decode L2 sector efficiency from strided 8-byte scale reads) to **block-major (`kNvfp4BlockTokens = 64`)**: `[ceil(cap/64)][8 kv_heads][64][64B / 8B]`. Each 64-token KV tile is a single contiguous `4,096 B` data + `512 B` scale transfer per head, while each visit's live prefix `[0, ceil(live/64) * block_bytes)` stays a single contiguous range for future host KV-RAM offload. Maximum capacity rounding cost across 8 visits is `63 × 9 KiB = 0.554 MiB` (`max_context`: `181,596 → 181,568`).
- **Zero bank-conflict shared memory & partner-lane `V` dequant**: Keeping 16B `cp.async` chunks row-local with XOR column swizzle eliminated 4-way bank conflicts (**907M → 20K** load conflicts at 128K prefill; actual/ideal shared wavefronts **`2.96 → 1.000`** across all kernels). Grouping `PV` into 16-channel scale blocks with partner-lane `__shfl_xor_sync(~0u, ..., 4)` eliminated 2× discarded nibbles and 4× redundant `ScalePair` calls.
- **Far/Near relative-bias split + Graph-safe dynamic Split-KV**: Keys before `pos_min - 1024` (99.2% of 128K) run bias-free and mask-free. Decode launches fixed CUDA-Graph grids (`kVerifySplits = 42`, `kArSplits = 42` → `336 CTAs = 4.00 CTAs/SM` on 84 SMs) and computes `active_splits` inside the kernel from `*d_pos` (short context runs 1 split directly to `p.y` with `CombineNvfp4` early exit). Prefill uses `splits = 1` below 4K, `2` below 8K, and `4` at ≥ 8K (chosen over `3` because `p4` improved agent continuation mean KL from `0.001891` to `0.001445` at `+0.09 ms` per 64K chunk).
- **Prefill chunk lift & BF16/diagnostic parity guards (`engine/src/model/submodules.cpp`)**: Lifted hardcoded `kAttentionChunkTokens = 32` to scratch-aware `min(256, t)` (safe down to 64 MiB target scratch), cutting GPU kernel launches per 256-token chunk **3.8×** (`68,149 → 18,029`) and eliminating 8× repeated KV reads and 8× repeated EXL3 attention weight loads across all 48 visits. For BF16 Full KV with `t <= 32`, `wr_du`, `attn_sink_proj`, and dynamic-conv `k/v_weight_proj` retain `RunParityRowMatmul` so `e2e-golden` `short_code` max top-64 logit error stays `5.358 < 5.5` (zero impact on production NVFP4, which is bitwise identical). Under the diagnostic `match_batched_reductions=true` flag, singleton AR routes through `Nvfp4DecodeMma` and prefill chunks at `<= 8`, preserving strict 288/288 AR vs DFlash parity.

---

## 2. Iterative `forge` & `ncu` Progression (Phases 0 → 3)

### 2.1 Whole-Model Decode (`forge`, `short_math` tiled, CUDA Graphs, fixed proposal for `T=8`)

| Prefix | T | Phase 0 (Baseline) | Phase 1 (Decode MMA) | Phase 2 (+Prefill) | Phase 3 (Block64 + Clean B) | Total Speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 27 | 8 | 33.349 ms | 33.866 ms | 33.300 ms | **33.328 ms** | 1.001× |
| 27 | 1 | 12.522 ms | 12.644 ms | 12.587 ms | **12.583 ms** | 0.995× |
| 55,232 | 8 | 56.224 ms | 38.461 ms | 38.570 ms | **37.336 ms** (`37.282` p4) | **1.508×** |
| 55,232 | 1 | 18.436 ms | 14.601 ms | 14.553 ms | **14.196 ms** | **1.299×** |
| 131,072 | 8 | 81.728 ms | 39.398 ms | 39.753 ms | **37.718 ms** (`37.732` p4) | **2.166×** |
| 131,072 | 1 | 25.340 ms | 16.158 ms | 16.102 ms | **15.269 ms** | **1.660×** |

### 2.2 55K Nsight Systems Attribution (Sum of 8 Full Visits) & Isolated NCU Counters

| Phase | T | Attention ms | Combine + KV Write ms | Full Total ms | NCU DRAM GB/s (% peak) | Occupancy | L2 Sector Eff. | Actual/Ideal Smem Wavefronts |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Phase 0 | 8 | 18.965 | 0.030 | 18.995 | 23.2 (2.45%) | 50.0% | 90.73% | — |
| Phase 1 | 8 | 1.428 | 0.030 | 1.457 | 305.1 (32.24%) | 16.4% | 66.37% | 2.985 |
| **Phase 3 (p4)** | **8** | **0.727** | **0.037** | **0.764** | **512.3 (54.16%)** | **30.9%** | **90.50%** | **1.000** |
| Phase 0 | 1 | 5.041 | 0.029 | 5.070 | 87.6 (9.26%) | 19.0% | 98.60% | — |
| Phase 1 | 1 | 1.151 | 0.026 | 1.176 | 351.7 (37.17%) | 48.8% | 94.82% | 1.308 |
| **Phase 3 (p4)** | **1** | **0.783** | **0.031** | **0.815** | **488.6 (51.63%)** | **51.5%** | **99.85%** | **1.000** |

### 2.3 Prefill Progression (First 256 Tokens & Isolated `Nvfp4PrefillMma` `T=256`)

- **First 256 tokens (`forge`)**: `650.65 ms` (Phase 0, `577.47 ms` GPU kernels, `68,149` launches) → **`510.30 ms`** (Phase 2, `490.53 ms` GPU kernels, `18,029` launches; auxiliary attention `71.37 → 6.99 ms`, attention EXL3 `99.69 → 78.57 ms`, NVFP4 Full `2.26 → 0.38 ms`) → **`511.45 ms`** (final Phase 5B).
- **Isolated `Nvfp4PrefillMma` (`T=256`) & Cumulative 8-Visit Full Attention**:

| Prior tokens | Phase 2 ms (TFLOP/s) | Phase 3 p4 ms (TFLOP/s) | P3 NCU Occupancy | P3 L2 Sector Eff. | P3 Smem Wavefronts |
|---:|---:|---:|---:|---:|---:|
| 32,768 | 3.819 (27.10) | **1.520 (68.07)** | 15.13% | 86.84% | 1.000 |
| 65,536 | 7.442 (27.76) | **2.944 (70.17)** | 15.13% | 92.72% | 1.000 |
| 131,072 | 14.925 (27.65) | **5.839 (70.68)** | 15.13% | 96.16% | 1.000 |
| **Cumulative 32K (8 visits)** | 1.945 s | **0.820 s** | — | — | — |
| **Cumulative 128K (8 visits)** | 30.510 s | **12.197 s** (vs `~287 s` Phase 0) | — | — | — |

### 2.4 Final Production `ptxas` (`engine/src/ops/attention.cu`, `sm_120a`)

All 13 kernels report **0 stack bytes and 0/0 spill store/load bytes** (`20261129T221146.192323Z-forge-ptxas-b89053f1.json`):
`Nvfp4PrefillMma`: 144 regs / 35,328 B smem · `Nvfp4DecodeMma`: 112 regs / 24,576 B smem · `Nvfp4DecodeT1`: 64 regs / 18,432 B smem · `CombineNvfp4`: 40 regs / 260 B smem · `CacheNvfp4`: 31 regs / 0 B · `DequantNvfp4`: 15 regs / 0 B.

---

## 3. Phase 4 Controlled Experiment: Scheme B (`p4`) vs Native FP4 MMA Scheme C (`m16n8k64.kind::mxf4nvf4`)

All builds used identical `42 / 42 / 4` splits, block-major KV, and Scheme B single-pass `0.25f`-scaled FP16 `P @ V`. Scheme C (`e37b3652…`) quantized `Q` online per-16 elements to `E2M1 + ue4m3` (`scale_shift = 16`, shrinking prefill Q smem from `16,384 B` to `4,608 B` and raising prefill CTA residency from 2 to 3 CTAs/SM) and executed `Q @ K^T` with `mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3`. Hybrid `H` (`287cb100…`) applied Scheme C only to prefill and kept Scheme B for decode.

- **PTX correctness & scale audit**: 0 / 32,768 raw dot products exceeded reduction tolerance against an independent double-precision quantized-operand oracle (`max_abs = 5.91e-5`); 0 saturated or underflowed Q scales across 405,504 clipped model query blocks (393,216 prefill + 12,288 verify); 0 spills (`ptxas`: verify 128 regs / 20,160 B smem; prefill 144 regs / 23,552 B smem). At `pos=9000, T=256`, Scheme C attention RMSE was `4.10e-5` vs quantized-Q reference and `2.48e-3` vs original BF16-Q (vs Scheme B `4.04e-5`).

### 3.1 Matched Performance (`phase3-scheme-b-p4` vs `phase4-scheme-c-fp4qk`)

| Workload | Scheme B (`p4`) | Scheme C (FP4 `QK^T`) | Delta / Ratio |
|---|---:|---:|---:|
| `forge ab` `T=8` round, 27 tok | 33.490 ms | 33.520 ms | +0.030 ms (`0.999×`) |
| `forge ab` `T=8` round, 55,232 tok | 37.282 ms | 37.263 ms | −0.018 ms (`1.0005×`) |
| `forge ab` `T=8` round, 131,072 tok | 37.732 ms | 37.754 ms | +0.022 ms (`0.999×`) |
| `nsys` 55K 8× Full Attention (`T=8`) | 0.7644 ms | 0.7015 ms | −0.063 ms (`1.09×`) |
| `ncu` 55K `T=8` DRAM GB/s (% peak) | 512.3 (54.2%) | 645.2 (68.2%) | +132.9 GB/s |
| Isolated `T=256` prefill @ 32K | 1.520 ms (68.1 TFLOP/s) | 0.990 ms (104.6 TFLOP/s) | **1.536×** |
| Isolated `T=256` prefill @ 64K | 2.944 ms (70.2 TFLOP/s) | 1.874 ms (110.2 TFLOP/s) | **1.570×** (occ `15.1% → 20.6%`) |
| Isolated `T=256` prefill @ 128K | 5.839 ms (70.7 TFLOP/s) | 3.713 ms (111.2 TFLOP/s) | **1.573×** |
| Cumulative 8-visit Full Attn, 32K | 0.820 s | 0.536 s | **1.529×** (−0.28 s) |
| Cumulative 8-visit Full Attn, 128K | 12.197 s | 7.791 s | **1.566×** (−4.41 s) |

### 3.2 Matched BF16-Reference Teacher-Forced KLD

| Suite / Case | Scheme B (`p4`) mean KL (p95 / max / Top-1) | All Scheme C mean KL (p95 / max / Top-1) | Prefill C + Decode B (`H`) mean KL (p95 / max / Top-1) |
|---|---|---|---|
| **Golden (288 rows)** | 0.003176 (0.0139 / 0.0953 / 285) | 0.003244 (0.0173 / 0.0485 / 285) | 0.003018 (0.0156 / 0.0587 / 287) |
| **Agent continuation (640 rows)** | **0.001445** (**0.0077** / **0.0669** / **635**) | 0.002162 (0.0116 / 0.1711 / 631) | 0.001729 (0.0102 / 0.0809 / 634) |
| `django__django-11099` (55) | 0.000830 (55/55) | 0.001773 (55/55) | 0.001483 (55/55) |
| `pydata__xarray-4687` (73) | 0.003180 (71/73) | 0.004099 (71/73) | 0.002520 (71/73) |
| `pallets__flask-5014` (256) | 0.001271 (254/256) | 0.001910 (252/256) | 0.001608 (254/256) |
| `psf__requests-1142` (256) | 0.001256 (255/256) | 0.001945 (253/256) | 0.001678 (254/256) |

**Decision**: Promote **Scheme B (`p4`)** and remove experimental Scheme C code from production `attention.cu`.

---

## 4. Final Production Acceptance (HTTP `bench`, 128K Replay, KLD, and GPU Checks)

Server `/ready`: `full_kv_format="nvfp4"`, `max_context=181568`, `vram_free_bytes=515768320`, `vram_reserve_bytes=536870912`, `prefix_cache_slots=0`, `speculative_active=true`, `spec_verify_len=8`, `prefill_chunk_size=256`.

### 4.1 `short` & `agent` HTTP Suites vs Frozen Tier 3 NVFP4 Baseline (`@tier3-nvfp4-short` / `@tier3-nvfp4-agent`)

| Suite / Case | Prompt | Prefill (Tier 3 → Final) | ms/round (Tier 3 → Final) | Decode tok/s (Tier 3 → Final) | tok/rnd (acc/rnd) | Est. round SOL |
|---|---:|---:|---:|---:|---:|---:|
| `short_chat` | 63 | 201.2 → **170.5 ms** | 36.24 → 36.34 | 158.05 → 157.59 | 5.73 (4.82) | 24.3% |
| `short_debug` | 273 | 755.8 → **603.7 ms** | 36.84 → 36.66 | 122.02 → 122.75 | 4.50 (3.57) | 24.2% |
| `short_review` | 1,091 | 2,948.0 → **2,323.7 ms** | 37.88 → **35.93** | 97.82 → **103.13** | 3.71 (2.77) | 25.1% |
| **Short paired geomean (95% CI)** | — | **0.811×** `[0.788, 0.847]` | **0.982×** `[0.949, 1.003]` | **1.019×** `[0.997, 1.054]` | — | — |
| `django__django-11099` | 10,817 | 31.26 → **23.32 s** | 41.85 → **38.23** | 105.53 → **126.04** | 4.82 (3.91) | 23.9% |
| `pydata__xarray-4687` | 16,937 | 50.91 → **36.84 s** | 44.94 → **39.20** | 130.32 → **149.41** | 5.86 (4.91) | 23.4% |
| `pallets__flask-5014` | 27,320 | 86.77 → **59.49 s** | 47.39 → **38.43** | 97.59 → 90.72\* | 3.49 (2.51) | 24.2% |
| `psf__requests-1142` | 55,232 | 201.64 → **121.51 s** | 58.09 → **39.29** | 86.71 → **131.90** | 5.18 (4.20) | 24.3% |
| **Agent paired geomean (95% CI)** | — | **0.687×** `[0.631, 0.735]` | **0.813×** `[0.721, 0.893]` | **1.180×** `[0.990, 1.417]` | — | — |

*\*On `pallets__flask-5014`, round latency improved **18.9%** (`47.39 → 38.43 ms/rnd`), while greedy output length changed (`112 → 130` tokens) with lower draft acceptance (`3.67 → 2.51 acc/rnd`, reproduced at `90.31 tok/s` / `38.61 ms/rnd` on clean restart; same `bash` tool payload).*

### 4.2 Exact Tier 4 128K Replay & Turn-2 Live Continuation

| Turn | Build | Prompt | Reused | Output | Prefill | ms/round | Rounds | HTTP Wall |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Cold Turn 1 | Tier 4 baseline | 131,000 | 0 | 256 | 645.524 s | 83.592 | 65 | 651.05 s |
| **Cold Turn 1** | **Final Scheme B** | **131,000** | **0** | **256** | **295.935 s (2.18×)** | **39.548 (2.11×)** | **69** | **298.77 s** |
| Turn 2 continuation | Tier 4 baseline | 131,291 | 131,255 | 64 | 297.98 ms | 83.208 | 14 | 1.555 s |
| **Turn 2 continuation** | **Final Scheme B** | **131,291** | **131,255** | **64** | **127.31 ms (2.34×)** | **38.699 (2.15×)** | **14** | **0.760 s** |

All three needle values appeared verbatim in reasoning (matching Tier 4's `3/3` reasoning / `0/3` visible content at the 256-token cap).

### 4.3 Final Gates & Archive Index (`.runs/`)

- **All gates PASS**: `dev fmt` (`20261129T221143.682519Z-dev-fmt-0b815baf.json`), `dev check --local` (`20261129T221231.239653Z-dev-check-b5d1407c.json`), `dev build` (`20261129T221151.320852Z-dev-build-0c760446.json`), `dev check --gpu` all 7 groups / 11/11 CTests / `e2e-golden` `5.358 < 5.5` / `runtime-golden` 288/288 AR vs DFlash parity / 0 B teardown (`20261129T221537.558464Z-dev-check-b67e1bcb.json`), HTTP `canary` 6/6 (`.runs/phase5b/canary.json`), and clean GPU release `0/16303 MiB` (`20261129T221707.600296Z-dev-status-7839e32a.json`).
- **HTTP & KLD archives**: `short` `20261129T214314.052262Z-bench-run-b15ed8e8.json` (`@nvfp4-attn-opt-short`), compare `20261129T214314.158103Z-bench-compare-44cea8f3.json`; `agent` `20261129T214721.290585Z-bench-run-1fc6401b.json` (`@nvfp4-attn-opt-agent`), compare `20261129T214721.396373Z-bench-compare-58e974a2.json`; 128K replay `20261129T215221.985592Z-phase5a-128k-HTTP-acceptance-b298e3c2.json`; KLD golden `20261129T215234.065403Z-weights-kld-b060b1fd.json`, KLD agent `20261129T220301.105158Z-weights-kld-916fca97.json`.
- **Phase indexes**: `.runs/phase0-nvfp4-469ed5d.md`, `.runs/phase1-nvfp4-469ed5d.md`, `.runs/phase2-nvfp4-prefill.md`, `.runs/phase3-nvfp4-block64.md`, `.runs/phase4-index.json`, `.runs/phase5a-index.json`, `.runs/phase5b-index.json`.
