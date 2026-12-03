# Prefill Optimization Round on RTX 5080 (Zero Decode Regression)

**Date**: 2026-12-04  
**Base revision**: `53b9d723`  
**Hardware**: One NVIDIA GeForce RTX 5080 (GB203, `sm_120a`, 84 SMs, 16,303 MiB GDDR7 @ 960 GB/s, driver `580.105.08`, 360 W limit)  
**Software**: CUDA 13.0.88, CMake 3.22.1, Ninja 1.10.1, Rust 1.99.1. Persistent block-128 FP8 drafter and shared unembed (`moe_attn_segmented` EXL3 3.3 bpw backbone), NVFP4 Target Full KV, BF16 SWA and drafter KV, DFlash 2 width 8, CUDA Graphs, zero GPU prefix snapshots, 512 MiB VRAM reserve (`max_context = 268,032`), default `prefill_chunk_size = 1024`.

---

## Executive Summary

After decode optimization reached ~12.4 ms/round (~404 tok/s pooled on `agent48`), cold prefill accounted for **96.2% of total wall time** (`883.62 s` of `918.78 s`, ~`1,500 tok/s`). This round accelerates prefill by **3.59×** across the full 48-case `coding_agent_48` suite (**5,374 tok/s** pooled; **6,594 tok/s** isolated `T=1024` in Forge) while keeping **every `T <= 32` decode/C2 kernel path untouched** (**0.00%** fixed-proposal `T=8` verify delta with bit-identical verify logits, and **−2.4%** paired HTTP `server_tpot_ms` on `agent48`):

1. **Whole-batch prefill BF16 projections & `MixNorm` fusion (`T > 16`)**: Removed `RunParityRowMatmul`'s `m=8` slicing loop from fast-mode `RunMessageGate` and attention BF16 projections (eliminating `~49,600` tiny cuBLAS/split-K launches and `~121 ms` of CPU launch gap at `T=1024`), reused residual inverse-RMS in `PrepWithInv`, and fused `Mix + Norm` into a single exact-tree register pass (`MixNorm`, eliminating 1.81 GB of FP32 DRAM traffic).
2. **BF16 Tensor Core `SwaPrefillMma` (`T > 8`, `splits = 1`)**: Replaced scalar FP32 SIMT `Flash<Mode::Target>` + 16-split `Combine` across all 40 SWA visits with a 4-warp, 64-GQA-row, double-buffered `cp.async` BF16 MMA kernel using two-term BF16 probability accumulation (`~70.9 → 9.95 ms` at `T=1024, pos=0`, isolated RMSE `3.04e-6` across a full ring wrap). Raised fast-mode attention `chunk_limit` to `1024` with scratch-based auto-stepping.
3. **Prefill-only (`T > 32`) L2-cached overlapping EXL3 decode + 1-pass `f16`-accum MMA (`DenseMmaPrefill`, `GroupedMoePrefill`)**:
   - First built strictly equivalent-precision 22-bit compensated FP32-accum prefill kernels (`prefill-dense`: `69.51 → 54.96 ms`, 92.8 TFLOPS; `prefill-moe`: `159.80 → 126.91 ms`, 98.7 TFLOPS with 24-row expert tiles and 4/8/16-row tail specializations), proving both projections were saturated on 2-pass compensated `f32.f16.f16.f32`.
   - Then evaluated prefill-only (`T > 32`) 1-pass (8 rows/MMA) `mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16` with 4-tile FP32 drains and bounded activation clamping (`prefill-1pass-f16`): cut Dense to **`27.09 ms`** and MoE to **`77.01 ms`** at `T=1024` while achieving **tighter** long-context KLD (`mean KL = 0.001105`, **99.63% top-1** across 545 agent continuation positions) than both `prefill-eq` and previously accepted NVFP4 KV / MoE / Dense MMA rounds.
4. **Vectorized `BlockResidualPrefill` & `FusedSublayerSconvPrefill`**: Single-pass `State4` loading and register-only exact-tree `InvRms` cut `BlockResidualApply<true>` from `11.02 → 7.27 ms` (`T=1024`, bit-exact); 64-thread `B4`/`float4` 16-row sublayer SConv cut `FusedSublayerSconv` from `2.26 → 1.43 ms` (bit-exact).
5. **Runtime `prefill_chunk_size = 1024` & 2-slot async prefill pipeline**: Raised default `prefill_chunk_size` from `256 → 1024` (cutting long-context Full Attention KV reads 4× and boosting MoE expert batching while keeping `max_context = 268,032` in 16 GiB VRAM) and overlapped non-final prefill chunks via double-buffered `ids_` + `InklingRunner::RunAsync`. Also fixed 16-byte hidden alignment for `flint_unembed_fp8` in `InklingRunner`.

---

## 1. Headline Production HTTP Results (`agent48`, `agent`, `short`, `canary`)

### 1.1 Matched 48-Case `coding_agent_48` Comparison (`@agent48-fp8-b128` → `@prefill-opt-agent48`)

48 stratified SWE-bench Verified coding-agent snapshots (`1,325,569` prompt tokens, cold nonce per request, `reasoning_effort="max"`, `max_tokens=8192`, greedy, C1 over `remote_loopback`). Paired case-median bootstrap (`2,000` resamples, seed `42`, archive `20261203T181759.855483Z-bench-compare-0b6feb3c.json`):

| Metric | Pairs | Candidate / Baseline | Speedup (Base / Cand) | 95% CI (Cand / Base) |
|---|---:|---:|---:|---:|
| **`prefill_ms`** | 48 | **0.2787** | **3.59×** | `[0.2756, 0.2818]` |
| **`client_ttft_ms`** | 48 | **0.2821** | **3.54×** | `[0.2783, 0.2861]` |
| **`client_e2e_ms`** | 48 | **0.3101** | **3.23×** | `[0.2947, 0.3333]` |
| **`server_tpot_ms`** | 48 | **0.9763** | **1.024×** *(zero regression)* | `[0.9705, 0.9818]` |
| **`server_decode_tok_s`** | 48 | **1.0119** | **1.012×** *(cand/base)* | `[0.9740, 1.0486]` |

Pooled totals & quartile breakdown (`@agent48-fp8-b128` → `@prefill-opt-agent48`):

| Group | Cases | Prompt tokens | Prefill s (Base → Cand) | Prefill tok/s (Base → Cand) | Prefill Speedup | Pooled TPOT ms (Base → Cand) | Pooled Decode tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| **All (`agent48`)** | 48 | 1,325,569 | **883.62 → 246.65** | **1,500 → 5,374** | **3.58×** | 12.47 → **12.20** | **459.17** |
| **Q1** (3.4K–15.1K) | 12 | 123,071 | 71.61 → **20.97** | 1,719 → **5,869** | **3.41×** | 11.90 → **11.78** | 430.09 |
| **Q2** (16.0K–25.0K) | 12 | 248,576 | 163.99 → **43.84** | 1,516 → **5,670** | **3.74×** | 12.34 → **12.28** | 495.59 |
| **Q3** (24.5K–36.1K) | 12 | 352,471 | 235.56 → **64.04** | 1,496 → **5,504** | **3.68×** | 12.51 → **12.05** | 433.26 |
| **Q4** (37.7K–77.9K) | 12 | 601,451 | 412.46 → **117.80** | 1,458 → **5,106** | **3.50×** | 12.85 → **12.51** | 420.16 |

- Total `agent48` wall time fell from **918.8 s (15m 19s)** to **~289 s (4m 49s)**, saving **637 seconds** of prefill. The longest 77,908-token prompt (`sphinx-doc__sphinx-7590`) fell from **`54.81 s` → `16.41 s`** (`4,749 tok/s`, **3.34×**).
- 47/48 cases terminated with `finish_reason = tool_calls`; 1 heavy reasoning case (`pytest-dev__pytest-10081`, previously 3,318 tokens) hit `max_tokens = 8192` (`finish_reason = length`) under greedy branching.

### 1.2 4-Case `agent`, `short`, `canary`, and Temperature-1.0 Smoke

- **Canary (`@prefill-opt-canary`)**: **6/6 PASS** (`10.57–11.22 ms/round`, `384.6–498.3 tok/s`).
- **`short` (`@prefill-opt-short`, 1 warmup + 3 rounds)**:
  - `short_chat` (63 tok): `31.21 ms` prefill, `10.91 ms` TPOT, **`483.7 tok/s`**
  - `short_debug` (273 tok): `59.15 ms` prefill, `11.18 ms` TPOT, **`402.7 tok/s`**
  - `short_review` (1,091 tok): `195.14 ms` prefill (**`5,591 tok/s`**), `11.44 ms` TPOT, `278.6 tok/s`
- **`agent` (`@prefill-opt-agent`, 3 rounds × 4 cases = 12/12 `tool_calls`, pooled prefill `5,411 tok/s`)**:
  - `django__django-11099` (10,817 tok): **`1,814.9 ms`** (`5,960 tok/s`), `11.71 ms` TPOT, `411.4 tok/s`
  - `pydata__xarray-4687` (16,937 tok): **`2,906.1 ms`** (`5,828 tok/s`), `12.06 ms` TPOT, `507.5 tok/s`
  - `pallets__flask-5014` (27,320 tok): **`4,852.6 ms`** (`5,630 tok/s`), `11.76 ms` TPOT, `308.2 tok/s`
  - `psf__requests-1142` (55,232 tok): **`10,812.4 ms`** (`5,108 tok/s`), `12.47 ms` TPOT, `396.6 tok/s`
- **Temperature-1.0 streaming smoke (`seed = 5080`)**: 3/3 clean (`11.60–12.09 ms` TPOT, `388.1–434.2 tok/s`).

---

## 2. Step-by-Step Forge Ablation Progression (`pos = 0`)

All candidates were evaluated on the resident RTX 5080 `forge-host` (`260,032` KV capacity, `450 MiB` scratch, FP8 block-128 weights, zero VRAM loss):

| Candidate | Changes | `T=256` ms (tok/s) | `T=512` ms (tok/s) | `T=1024` ms (tok/s) | `T=1024` Speedup | `T=8` Decode A/B |
|---|---|---:|---:|---:|---:|---|
| `prefill-base` | Baseline (`53b9d723`) | 135.63 (1,887) | 262.04 (1,954) | 543.13 (1,885) | 1.00× | baseline |
| `prefill-p0` | Whole-batch `RunMessageGate` + `SwaPrefillMma` (`splits=1`) + `chunk_limit=1024` | 81.92 (3,125) | — | 286.81 (3,570) | 1.89× | 0.00% (`9.407` vs `9.407`) |
| `prefill-dense` | + L2-cached overlapping `DenseMmaPrefill` (22-bit compensated, bit-exact vs P0) | 80.53 (3,179) | 141.34 (3,622) | 273.89 (3,739) | 1.98× | 0.00% (`9.428` vs `9.429`) |
| `prefill-moe` | + 24-row `GroupedMoePrefill` + 4/8/16 tails (22-bit compensated, bit-exact vs P0) | 71.57 (3,577) | 124.37 (4,117) | 238.80 (4,288) | 2.27× | 0.00% (`9.407` vs `9.407`) |
| `prefill-eq` | + `BlockResidualPrefill` + `FusedSublayerSconvPrefill` + `MixNorm` (bit-exact vs P0) | 69.29 (3,695) | 121.57 (4,212) | 233.37 (4,388) | 2.33× | 0.00% (`9.426` vs `9.423`) |
| `prefill-1pass-f32` | + 1-pass (8 rows/MMA) FP16 `f32`-accum MoE & Dense (`T > 32`) | 52.43 (4,883) | 87.43 (5,856) | 165.27 (6,196) | 3.29× | 0.00% (bit-exact) |
| **`prefill-1pass-f16`** *(winner)* | + 1-pass `f16`-accum MMA with 4-tile FP32 drain & bounded clamp (`T > 32`) | **49.14 (5,210)** | **82.40 (6,214)** | **155.29 (6,594)** | **3.50×** | **0.00%** (`9.856` vs `9.856`, both orders) |

### `T = 1024` Nsight Systems Kernel Evolution

| Component | `prefill-base` | `prefill-p0` | `prefill-eq` | **`prefill-1pass-f16`** |
|---|---:|---:|---:|---:|
| Kernel instances | 53,213 | 2,029 | 1,933 | **1,933** |
| CPU launch gap | 124.47 ms | 3.24 ms | 3.06 ms | **4.30 ms** |
| `RunMessageGate` cuBLAS GEMMs | ~79.54 ms | ~2.36 ms | ~2.36 ms | **~2.36 ms** |
| Target SWA (40 visits) | ~70.90 ms | 9.92 ms | 9.98 ms | **9.95 ms** |
| Sparse MoE projections (`2304` + `1152`) | 158.93 ms | 159.42 ms | 127.24 ms | **77.01 ms** (`49.79 + 27.22`) |
| Dense EXL3 6.0b projections (`2304` + `3072`) | 63.78 ms | 69.51 ms | 54.97 ms | **27.09 ms** (`19.61 + 7.48`) |
| `BlockResidual` + `SConv` + `Mix` + `Norm` | ~15.4 ms | ~15.4 ms | ~10.07 ms | **~10.07 ms** |
| **Total GPU kernel time** | **418.04 ms** | **282.85 ms** | **230.22 ms** | **150.73 ms** (97.2% active) |

`forge ptxas` reported **0 spill loads and 0 spill stores** across all 65 kernels in the modified CUDA files.

---

## 3. Numerical Accuracy, KLD & Full Acceptance Gates

### 3.1 Full 256-Token Long-Context Agent Continuation KLD (`prefill-base` → `prefill-1pass-f16`)

Evaluated via `./bin/weights kld --suite agent --continuation 256 --cand prefill-1pass-f16 --ref prefill-base` (`20261203T175544.017593Z-weights-kld-a7d49019.json`, `0 B` unload loss, `0` nonfinite logits):

| Agent case | Positions | Mean KL | p95 KL | Max KL | Top-1 agreement |
|---|---:|---:|---:|---:|---:|
| `django__django-11099` (10.8K) | 55 | 0.001394 | 0.005765 | 0.040864 | **55 / 55 (100.00%)** |
| `pydata__xarray-4687` (16.9K) | 121 | 0.001562 | 0.011512 | 0.028962 | **120 / 121 (99.17%)** |
| `pallets__flask-5014` (27.3K) | 113 | 0.001082 | 0.007174 | 0.022892 | **113 / 113 (100.00%)** |
| `psf__requests-1142` (55.2K) | 256 | 0.000837 | 0.006030 | 0.022920 | **255 / 256 (99.61%)** |
| **All four cases** | **545** | **0.001105** | **0.006675** | **0.040864** | **543 / 545 (99.63%)** |

On `--suite golden` (all 288 positions), `prefill-1pass-f16` measured `mean KL = 0.00210` and **`287 / 288` (99.65%)** top-1 agreement (matching `prefill-eq`). On `--continuation 64` across all 4 agent cases, `prefill-1pass-f16` (`mean KL = 0.00189`, `246/247`) outperformed both `prefill-1pass-f32` (`0.00222`, `245/247`) and `prefill-eq` (`0.00244` on Django vs `0.00139`).

### 3.2 Full Verification Gates

- **`dev check --local`**: Passed (246 pytest + 31 Rust tests + `clang-format` / `cargo fmt` / `ruff format` / `clippy` / `ruff check` / hygiene).
- **`dev check --gpu`**: All 7 groups passed:
  - `ctest` (12/12 passed), `ops-golden` (`0 B` leak; decode `T <= 32` bounds unchanged, `T > 32` prefill bounds added), `runtime-golden` (`BF16 greedy = 288/288`, `matched reductions AR vs DFlash 2 = 288/288`, `0 B` teardown, `prefill_chunk_size = 1024`), `forge-host`, `server` (`18` templates + `8` tokenizer cases).
  - `e2e-golden` on `flint-moe-attn-seg` (`288/288` canonical matched + `288/288` production greedy/teacher-forced, `0` graph-vs-eager delta, `0 B` teardown) and `dflash2-golden` on `flint-moe-attn-seg` + BF16 drafter (`49/49`, `prefill_taps relative_l2 = 0.0410`, wrapped rollback `0/3/8` exact, `0 B` teardown).

---

## 4. Rejected Dead Ends

| Explored idea | Measured result (`T=1024`) | Why rejected |
|---|---|---|
| FP8 E4M3 MoE prefill (`m16n8k32`) | **139.56 ms** (`−15.7 ms` vs `prefill-1pass-f16`) | Unacceptable accuracy loss: Django continuation `mean KL > 0.80`, top-1 `81.82%` across both activation scaling schemes |
| Cooperative SMEM-tiled 22-bit compensated Dense prefill | 278.88 ms (`+5.0 ms` vs register L2-cached `DenseMmaPrefill`) | Shared-memory staging barriers outweighed weight-decode reuse on 6.0b tiles |
| 2-term dequant-to-FP16 + cuBLAS Dense (`p2a-seq-1`) | 268.50 ms (`−5.4 ms` vs compensated `DenseMmaPrefill`) | Higher relative RMS error vs FP64 (`2.59–3.61e-6` vs `0.87–1.16e-7`), and later eclipsed by 1-pass `f16`-accum `DenseMmaPrefill` (`27.09 ms`) |
| Single-term BF16 probability in `SwaPrefillMma` (`prefill-p0-bf16-pv`) | `8.62 ms` SWA (`−1.30 ms` vs two-term `9.92 ms`) | 24–28× larger isolated SWA RMSE (`3.58e-4` vs `1.29e-5` at pos=0; `7.27e-5` vs `3.04e-6` wrapped) for only `1.3 ms` |
| Borderline QK score recomputation in `SwaPrefillMma` | `291.36 ms` (`+4.5 ms` vs `prefill-p0`) | No meaningful hidden RMSE improvement (`0.00336276` vs `0.00336270`) |

---

## 5. Run Ledger (`.runs/`)

| Artifact | Archive ID |
|---|---|
| Full 256-token 4-case agent KLD (`prefill-base` → `prefill-1pass-f16`) | `20261203T175544.017593Z-weights-kld-a7d49019.json` |
| Paired `T=8` decode A/B (`prefill-eq` ↔ `prefill-1pass-f16`, both orders) | `20261203T174716.296020Z-forge-ab-e20fd954.json`, `20261203T174719.562266Z-forge-ab-801aadad.json` |
| Winner `T=1024` Nsight Systems profile (`prefill-1pass-f16`) | `20261203T174107.699411Z-forge-profile-62e6c7a0.json` |
| GPU acceptance (`ctest`, `runtime-golden`, `forge-host`, `server`, `ops-golden`) | `20261203T180944.511464Z-dev-check-205f6abb.json`, `20261203T181109.588854Z-dev-check-ca066e8e.json` |
| HTTP `canary` (`@prefill-opt-canary`, 6/6 PASS) | `20261203T181116.246127Z-bench-run-9749e242.json` |
| HTTP `short` (`@prefill-opt-short`) | `20261203T181120.279079Z-bench-run-e6d9c130.json` |
| HTTP `agent` (`@prefill-opt-agent`, `--include-outputs`) | `20261203T181248.930142Z-bench-run-877ce6a9.json` |
| Full 48-case `agent48` (`@prefill-opt-agent48`) | `20261203T181759.693279Z-bench-run-4e98dbef.json` |
| Paired 48-case comparison (`@agent48-fp8-b128` → `@prefill-opt-agent48`) | `20261203T181759.855483Z-bench-compare-0b6feb3c.json` |
