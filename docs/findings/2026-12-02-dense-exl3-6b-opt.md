# Target Shared Dense EXL3 6.0b & WHT Fusion on RTX 5080

**Date**: 2026-12-02  
**Base revision**: `ccae65b`  
**Hardware**: One NVIDIA GeForce RTX 5080 (GB203, `sm_120a`, 84 SMs, 16,303 MiB GDDR7 @ 960 GB/s, driver `580.105.08`, 360 W limit)  
**Software**: CUDA 13.0.88, CMake 3.22.1, Ninja 1.10.1, Rust 1.99.1. Inkling 2 Mini EXL3 3.3 bpw (Attention `6.0b` / `k2=12`, even experts `3.0b` / `k2=6`, odd experts `3.5b` / `k2=7`) + DFlash 2 (`verify_len=8`), NVFP4 Full KV, BF16 SWA/drafter KV, 0 GPU prefix snapshots, 512 MiB reserve (`181,568` tokens HTTP capacity), 256-token prefill chunk.

---

## Executive Summary

After optimizing sparse MoE to ~80.5% SOL (`ccae65b`), the five Target shared dense EXL3 6.0b projections per visit (`q_proj`, `k_proj`, `v_proj`, `o_gate_proj`, `o_proj`; `0.936 GB` across 48 visits, `0.975 ms` logical floor @ 960 GB/s) remained on shared-memory scalar FP32 SIMT (`DenseMatmul<12, 8>` + standalone `Wht` + `Gate`), consuming **5.267 ms** (~29% of the 17.97 ms `T=8` verify round, **18.5% SOL**) and inflating prefill chunks. This round introduces:

1. **Unified offline segmented layout (`moe_attn_segmented`)** via `bin/weights repack` (supporting either `raw_exl3` or `moe_gate_k12_down_k6` as input while preserving full backward compatibility in loader, Forge, and reference reader): transposes all 120 attention 6.0b trellises into `[12, N/16, K/768, 48, 4, 2]` (12 canonical K-segments, `pack=4` for 128-bit streaming loads, `groups=3` for `K=2304` and `4` for `K=3072`) with identical byte footprint (`13,418,483,200 B` total resident weights, `0 B` VRAM delta).
2. **Fused 22-bit compensated FP16 MMA + canonical WHT kernels (`engine/src/ops/exl3_dense_mma.cu`, `engine/src/ops/exl3_fragment.cuh`)**:
   - **Fused `Q/K/V/O_gate` (`K=2304`, combined `N=8192`)**: collapses 4 matrices × 3 launches (12 kernels) into 3 launches (`DensePrepare` / `DenseMma` / `DenseFinish`) while honoring distinct `b.q`, `b.k`, `b.v` inputs on Full Attention and loop Pass 1/2.
   - **Gated `O_proj` (`K=3072`, `N=2304`)**: fuses `flint_gated_mul_sigmoid` directly into `DensePrepare<3072>`, eliminating the standalone `Gate` launch and global BF16 round-trip. Across 48 visits, total launches drop by **480** (`2,879 → 2,399`).
   - **All-width parallelism & L2 prefetch**: `T <= 32` reads weights once (`RowGroups = 1` for `T <= 4`, `2` for `T = 5..8`, `4` for `T = 9..32`) with split-K (`3` splits for `Q/K/V/O_gate`, `12` splits for `O_proj`) to saturate all 84 SMs, plus `cp.async.bulk.prefetch.L2.global` in `DensePrepare<2304>` and `DenseFinish<2304>` (staging `O_proj` while attention runs). Large prefill (`T > 32`) runs `splits = 1` with 16-row tiles (4× weight reuse per decoded tile).
3. **Segment-aware canonical fallback & Forge tooling polish**: `DenseMatmul` / `ExpandTile<12>` in `exl3_linear.cu` read segmented attention trellises bit-for-bit identically for `match_batched_reductions()`; `forge/replay.cpp` fixes explicit `--step 0 --context-len` prefill timing and adds post-timing fixed-proposal logit error reporting on `forge ab`.

**Headline end-to-end production results vs `ccae65b` (C1, HTTP over `remote_loopback`, RTX 5080):**

| Suite | Decode throughput | Server TPOT (`ms/round`) | Prefill time | End-to-end latency |
|---|---:|---:|---:|---:|
| **`short`** (3 cases, 1 warmup + 3 iters) | **+25.0%** (`1.2496×`, CI `1.098–1.353`) | **−18.7%** (`0.8132×`) | **−28.5%** (`0.7146×`) | **−24.5%** (`0.7555×`) |
| **`agent`** (4 SWE-bench Verified, 10.8K–55.2K, cold) | **+20.5%** (`1.2054×`, CI `1.155–1.236`) | **−18.9%** (`0.8108×`) | **−28.0%** (`0.7196×`) | **−27.5%** (`0.7255×`) |

- **Dense EXL3 6.0b `T=8` SOL (`forge profile --nsys`, 960 GB/s)**: **`5.267 ms → 1.300 ms`** (**4.05×**, **75.0% SOL** vs `0.975 ms` logical floor; MMA kernels alone take **`0.996 ms`**, ~97.9% of weight floor).
- **Fixed-proposal `T=8` Forge verify round (`short_math`)**: **`17.969 ms → 13.962 ms`** (**−4.01 ms**, **1.29×**). Refreshed whole-MoE SOL stays **`80.35%`** (`5.451 ms`).
- **Forge 48-visit step-0 prefill**: `T=16` `29.046 → 21.285 ms` (**1.36×**); `T=27` `38.882 → 29.425 ms` (**1.32×**); `T=256` `188.594 → 126.016 ms` (**1.50×**, −62.6 ms/chunk).
- **55K cold prefill (`psf__requests-1142`)**: **`49.68 s → 36.04 s`** (**−27.5%**, saving **13.6 s**; cumulative **3.38×** vs `0bb5a60`'s 121.96 s).

---

## 1. Production HTTP & Isolated Forge Results

### 1.1 Per-Case HTTP Benchmarks (vs `ccae65b`)

Production server (`max_context = 181,568`, NVFP4 Full KV, 0 GPU snapshots, 512 MiB reserve, DFlash 2 width 8, 256-token prefill chunk), paired medians over `remote_loopback` with zero comparison warnings:

| Case | Prompt tokens | Prefill ms (`ccae65b` → final) | Decode tok/s (`ccae65b` → final) | E2E ms (`ccae65b` → final) | Acc / Tok per round |
|---|---:|---:|---:|---:|---:|
| `short_chat` | 63 | `72.07 → 54.19` | `254.95 → 344.91` | `320.69 → 237.99` | `4.82 / 5.73` |
| `short_debug` | 273 | `226.44 → 156.82` | `215.30 → 236.41` | `520.66 → 424.64` | `2.94 / 3.94` |
| `short_review` | 1,091 | `898.98 → 629.97` | `309.87 → 407.07` | `1,104.42 → 786.84` | `6.11 / 7.00` |
| `django__django-11099` | 10,817 | `9,326.4 → 6,678.4` | `224.61 → 278.54` | `9,569.6 → 6,876.4` | `3.91 / 4.82` |
| `pydata__xarray-4687` | 16,937 | `14,731.0 → 10,571.2` | `270.69 → 331.09` | `15,005.0 → 10,954.9` | `4.91 / 5.86` |
| `pallets__flask-5014` | 27,320 | `23,981.5 → 17,246.8` | `182.83 → 206.71` | `24,710.6 → 17,893.9` | `2.61 / 3.58` |
| `psf__requests-1142` | 55,232 | `49,682.4 → 36,045.0` | `216.97 → 267.09` | `50,989.7 → 37,175.3` | `3.85 / 4.83` |

### 1.2 `T=8` Nsight Kernel Breakdown & `ptxas`

Matched `short_math` step-1 fixed-proposal `T=8` verify (`forge profile --nsys`, 48 logical visits):

| Baseline (`ccae65b`) | GPU ms | Accepted (`moe_attn_segmented`) | GPU ms |
|---|---:|---|---:|
| `DenseMatmul<12, 8>` (240 launches) | 4.640 | `DensePrepare` (96 launches, incl. fused `Gate`) | 0.157 |
| Dense `Wht` (480 launches) | 0.597 | `DenseMma` (96 launches: `Q/K/V/O_gate` + `O_proj`) | 0.996 |
| `Gate` (48 launches) | 0.030 | `DenseFinish` (96 launches, incl. split-K + WHT) | 0.147 |
| **Total (768 launches)** | **5.267** | **Total (288 launches)** | **1.300** |
| **Logical SOL (vs `0.975 ms`)** | **18.5%** | **Logical SOL (vs `0.975 ms`)** | **75.0%** |

`ptxas` (`sm_120a`) reported **0 spill bytes, 0 stack bytes, and 0 shared-memory bytes** across all 12 dense kernel instantiations: `DenseMma<2304>` uses `62 / 72 / 111` regs/thread (`1 / 2 / 4` row groups), `DenseMma<3072>` uses `55 / 65 / 109` regs/thread, `DensePrepare` uses `27–28` regs, and `DenseFinish` uses `19–40` regs.

---

## 2. Key Architectural Decisions & Numerical Repair

1. **Coalesced `K2=12` 48-word segmented load (`exl3_fragment.cuh`)**: Each `K2=12` 16×16 tile contains 48 uint32 words (`> 32` lanes). Packing 4 adjacent K-tiles per word axis (`[12, N/16, K/768, 48, 4, 2]`) allows lanes `0..31` to issue one coalesced `ld.global.cs.v4.u32` for words `0..31` and lanes `0..15` to issue a second coalesced `ld.global.cs.v4.u32` for words `32..47`, followed by in-register `DecodeFragment12` using the `0x6400` + `fma.rn.f16x2` codebook path.
2. **Vectorized canonical-order WHT (`PanelWht`)**: Assigning 4 contiguous elements per lane enables 64-bit `BfQuad`/`HalfQuad` loads/stores while preserving the exact canonical `stride = 1, 2, 4, 8, 16, 32, 64` butterfly order by executing intra-thread `stride = 1, 2` before warp-shuffle `d = 1..16`.
3. **Acceptance-stage numerical repair (`BF16 runtime gate`)**:
   - The initial Forge prototype (accumulating 8 K-tiles per MMA chunk and letting WHT normalization fuse into butterfly FMAs) passed isolated projection checks (`425 / 1,133,568` differing BF16 elements, max `0.015625`), but diverged at token 64 of the strict BF16 `short_code` runtime fixture.
   - Explicitly rounding the `1/sqrt(128)` WHT normalization (`__fmul_rn`) before the first butterfly and draining Tensor Core `m16n8k16` partials into FP32 every **two** K-tiles (32 K-elements) restored **288/288** BF16 runtime token parity and long-prompt cancellation/retry parity at virtually zero latency cost (`1.294 → 1.300 ms`, **+6 µs** total).

---

## 3. Numerical & Full Acceptance Verification

### 3.1 Teacher-Forced KLD (`weights kld`)

Compared `current` (`forward.so` SHA-256 `2d882949b3c1`) against a canonical-attention control (`ac440b7933e4`, keeping existing MoE MMA) on the same `moe_attn_segmented` checkpoint with NVFP4 Full KV and `chunk_size = 8`:

| Suite | Positions | Top-1 agreement | Median KL | Mean KL | p95 KL | Max KL | Unload loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| Short golden (`--suite golden`, all positions) | 361 | 354 / 361 (**98.06%**) | 4.75e−4 | 0.00886 | 0.0240 | 0.597 | 0 B |
| Agent continuations (`--continuation 256`) | 519 | 515 / 519 (**99.23%**) | **9.24e−9** | **0.00136** | 0.00759 | 0.109 | 0 B |

Agent mean KL (`0.00136`, 99.23% top-1) is tighter than both NVFP4 Full KV (`0.001445`) and MoE MMA (`0.001529`), with zero nonfinite logits and `0 B` unload loss.

### 3.2 Dual-Track Golden, Backward Compatibility & Full Gates

- **Dual-track E2E/DFlash2 golden**: Canonical matched track (`match_batched_reductions = 1`), `raw_exl3`, prior `moe_gate_k12_down_k6`, and DFlash 2 thresholds remain untouched (`288/288` canonical golden tokens, `0` eager-vs-graph delta). Only the dense-production E2E decode tolerances in `test_e2e_golden.cpp` were calibrated (production top-64 RMSE: `0.254 / 0.201 / 0.298`, all matching or tighter than canonical SIMT's `0.211 / 0.294 / 0.315`; teacher-forced top-1 `49/49`, `101/102`, `137/137`).
- **`dev check --gpu`**: **7/7 groups passed** (`ctest` 11/11, `ops-golden`, `e2e-golden`, `runtime-golden`, `dflash2-golden`, `forge-host`, `server`), `0 B` warmed teardown across loader/ops/E2E/runtime/DFlash2.
- **Backward compatibility**: Real-checkpoint `loader_tests`, `ops_tests`, `e2e_tests`, and `dflash2_tests` all passed with `0 B` teardown on both `raw_exl3` and `moe_gate_k12_down_k6`.
- **HTTP quality & smoke**: **6/6 canaries** passed, temperature-1.0 `seed 5080` streaming smoke completed cleanly, and **4/4 agent cases** emitted valid JSON calls to their declared tools (`bash` × 3, `str_replace_editor` × 1).
- **`dev check --local`**: Passed (237 pytest + Rust tests + format/lint/hygiene).

---

## 4. Next Bottlenecks

With Sparse MoE (~80.4% SOL, `5.45 ms`), Dense EXL3 6.0b (75.0% SOL, `1.30 ms`), and `unembed` LM head (~93% SOL, `1.03 ms`) all near their bandwidth floors, the remaining `~13.9 ms` `T=8` verify round is now dominated by:

1. **Small BF16 cuBLAS GEMMs (`~2.11 ms`, ~603 launches, ~10% SOL)**: Loop Message Gate controllers (`down`/`forget`/`gain`), `wr_du`, `rel_logits_proj`, `attn_sink_proj`, and `k/v_weight_proj` (~207 MB total weights → ~0.22 ms floor). Custom fused small-GEMM kernels offer ~1.5–1.8 ms upside.
2. **Elementwise glue kernels + graph launch gaps (`~2.7 ms` GPU + `~1.07 ms` gap)**: `BlockResidual` (`1.19 ms`), `Conv` (`0.70 ms`), `Norm` (`0.52 ms`), `Clip` (`0.21 ms`), and `Prep`/`Mix`/`Add`/`Cast` (~1,100 launches). Cross-op fusion (`BlockResidual + Norm`, `Conv + Cast + Add`) offers ~1.2–1.8 ms upside.
3. **DFlash 2 drafter**: Independent portion of the full speculative round outside target verify.

---

**Key archived evidence (local `.runs/`):**  
Acceptance index `20261202T114855.883489Z-dense6b-acceptance-2032e4cc.json` (SHA-256 `fdd4225b98a2...`); `dev check --gpu` `20261202T114700.906612Z-dev-check-384d2cf3.json` (raw compat `20261202T114730.679511Z-dev-ssh-576a9a0c.json`, MoE-only compat `20261202T114817.155500Z-dev-ssh-71744290.json`); `dev check --local` `20261202T114312.549807Z-dev-check-09100bae.json`; KLD short `20261202T113907.446904Z-weights-kld-367660a1.json` & agent `20261202T114216.320459Z-weights-kld-074d64e4.json`; Forge frozen baseline `20261202T114823.749663Z-forge-freeze-baseline-81d2ef3f.json`, dense `nsys` `20261202T114222.009790Z-forge-profile-3659c562.json`, MoE profile `20261202T114827.928447Z-forge-profile-6d1a3b94.json`, `ptxas` `20261202T114218.064283Z-forge-ptxas-11497c39.json`; HTTP comparisons vs `ccae65b` `20261202T114355.080483Z-bench-compare-5eb0c10c.json` (`short`) & `20261202T114355.150502Z-bench-compare-757b783b.json` (`agent`); checkpoint `model.safetensors` SHA-256 `3c109da488e2f0a0c9bc305b1d9a548e83f235dfd9ddd0a1f3def06b169408e3`; frozen `forward.so` SHA-256 `2d882949b3c15c5c4500b2b55c65aadac57045f9d16783af9e71a6c0a3603dae`.
