# Small-BF16 GEMM & Long-Tail Operator Fusion on RTX 5080

**Date**: 2026-12-02  
**Base revision**: `b8cd527`  
**Hardware**: One NVIDIA GeForce RTX 5080 (GB203, `sm_120a`, 84 SMs, 16,303 MiB GDDR7 @ 960 GB/s, driver `580.105.08`, 360 W limit)  
**Software**: CUDA 13.0.88, CMake 3.22.1, Ninja 1.10.1, Rust 1.99.1. Inkling 2 Mini EXL3 3.3 bpw (`moe_attn_segmented`, 0 B VRAM delta) + DFlash 2 (`verify_len=8`), NVFP4 Full KV, BF16 SWA/drafter KV, 0 GPU prefix snapshots, 512 MiB reserve (`181,568` tokens HTTP capacity), 256-token prefill chunk.

---

## Executive Summary

After Sparse MoE (`80.3%` SOL), Target Shared Dense EXL3 6.0b (`75.0%` SOL), and `unembed` (`~93%` SOL) approached their bandwidth floors (`b8cd527`), the remaining `13.64 ms` `T=8` Target Verify round (`2,399` kernel launches) was dominated by two long-tail clusters:

1. **Small-M BF16 cuBLAS GEMMs (`~2.11 ms` GPU, `~600` launches, `~10%` SOL)**: Loop Message Gate controllers (`down`/`forget`/`gain`), `wr_du`, `rel_logits_proj`, `attn_sink_proj`, Full `k/v_weight_proj`, and `splitKreduce` (`~207 MB` weights total).
2. **Elementwise / glue kernels + CUDA Graph gaps (`~2.7 ms` GPU + scheduling gap)**: `BlockResidual` (`1.19 ms`, launching only 8 CTAs at `T=8`), `Conv` (`0.70 ms`, launching only 4–9 CTAs), standalone `Norm` (`0.52 ms`), `Clip` (`0.21 ms`), and `Prep`/`Mix`/`Cast`/`Add`/`Merge`.

This round introduces three header-isolated production fusion passes gated on `!g.match_batched_reductions()` (preserving the canonical golden path untouched and adding `0 B` VRAM):

1. **Custom `sm_120a` small-BF16 GEMM & controller fusions (`engine/src/ops/small_bf16.cu`, active for `T <= 16`)**:
   - **Batched `flint_message_gate_fused`**: replaces per-sublayer `Prep + down + splitKreduce + forget + gain + Mix + Norm` (21 attn / 7 mlp launches → **3 launches** per sublayer: `MsgGateDownSplit`, `MsgGateUpMix`, `MsgGateApplyNorm`), consuming `inv_rms` directly from `BlockResidual`.
   - **Fused `flint_attn_rel_sink_fused`**: collapses `wr_du + attn_sink_proj + splitKreduce + rel_norm_clip + rel_logits_proj` (5–6 launches → **2 launches** per visit: `WrDuSinkSplit` + `RelClipLogits` with transposed `ldmatrix.m8n8.x2.trans`).
   - **Fused `flint_kv_weight_proj_fused`**: single `KvWeightProjSplit` launch computing Full K/V dynamic conv projections and feeding split-K partials directly into `FusedQkvPrep`.
2. **Channel-parallel `BlockResidual` + fused `RMSNorm` (`engine/src/ops/loop_res.cu`)**: `flint_block_residual_fast` splits `T <= 16` score/norm statistics across channels (8 splits for `T=4..16`, 16 for `T=1..3`), reads cross-pass dual-pointer queries directly (eliminating 24 `Merge` launches), and fuses `RMSNorm` directly into `BlockResidualApply` on all 48 non-message sites while emitting `inv_rms_out` on all 72 message sites.
3. **Fused `Q/K/V` post-projection & sublayer `SConv + Residual` (`engine/src/ops/sconv.cu`)**:
   - `flint_fused_qkv_prep` collapses `q_norm_clip + k_sconv + v_sconv + k_l2_clip + v_unweighted_rmsnorm` into **1 launch** per visit (with 1 warp per KV head and direct split-K delta reduction on Full layers).
   - `flint_fused_sublayer_sconv` fuses `attn_sconv + Cast + Add/Copy` and `mlp_sconv + Add` with 32-thread CTAs across time tiles, eliminating all standalone `Cast`, `Add`, and boundary `memcpy` nodes.

**Headline end-to-end production results vs `b8cd527` (C1, HTTP over `remote_loopback`, RTX 5080):**

| Suite | Decode throughput | Server TPOT (`ms/round`) | Prefill time | End-to-end latency |
|---|---:|---:|---:|---:|
| **`short`** (3 cases, 1 warmup + 3 iters) | **+21.2%** (`1.2116×`, CI `1.201–1.218`) | **−17.3%** (`0.8269×`, CI `0.824–0.832`) | **−4.8%** (`0.9516×`) | **−11.7%** (`0.8831×`) |
| **`agent`** (4 SWE-bench Verified, 10.8K–55.2K, cold) | **+24.7%** (`1.2465×`, CI `1.147–1.408`) | **−16.6%** (`0.8345×`, CI `0.832–0.837`) | **−5.6%** (`0.9435×`) | **−6.2%** (`0.9379×`) |

- **Pooled short full-round SOL** (vs `8.815 ms` short-context DFlash 2 floor): **`52.9% → 64.2%`** (`short_chat` **`64.6%`**, `short_debug` **`64.2%`**, `short_review` **`61.7%`**; TPOT **`16.54 → 13.65 ms/round`**).
- **Forge fixed-proposal `T=8` Target Verify (`short_math`)**: **`13.637 ms → 10.686 ms`** (**−2.95 ms**, **1.276×**); total launches **`2,399 → 1,431`** (**−968**, **−40.3%**); whole-MoE SOL preserved at **`80.33%`** (`5.453 ms`).
- **Forge `T=1` target-only AR decode & `T=256` prefill**: `T=1` **`8.589 → 7.407 ms`** (**1.160×**, **bit-exact**); `T=256` **`127.86 → 118.63 ms`** (**1.078×**, **bit-exact**).

---

## 1. Production HTTP & Isolated Forge Results

### 1.1 Per-Case HTTP Benchmarks (vs `b8cd527`)

Production server (`max_context = 181,568`, NVFP4 Full KV, 0 GPU snapshots, 512 MiB reserve, DFlash 2 width 8, 256-token prefill chunk), paired medians over `remote_loopback` with **zero comparison warnings**:

| Case | Prompt tokens | Prefill ms (`b8cd527` → accepted) | Server TPOT ms/rnd (`b8cd527` → accepted) | Decode tok/s (`b8cd527` → accepted) | E2E ms (`b8cd527` → accepted) | Acc / Tok per round |
|---|---:|---:|---:|---:|---:|---:|
| `short_chat` | 63 | `54.19 → 53.02` | `16.54 → 13.65` | `344.91 → 420.12` | `237.99 → 204.45` | `4.82 / 5.73` |
| `short_debug` | 273 | `156.82 → 146.65` | `16.66 → 13.73` | `236.41 → 287.30` | `424.64 → 367.24` | `2.94 / 3.94` |
| `short_review` | 1,091 | `629.97 → 593.20` | `17.17 → 14.28` | `407.07 → 489.06` | `786.84 → 729.44` | `6.11 / 7.00` |
| `django__django-11099` | 10,817 | `6,678.4 → 6,293.3` | `17.30 → 14.38` | `278.54 → 335.16` | `6,876.4 → 6,458.9` | `3.91 / 4.82` |
| `pydata__xarray-4687` | 16,937 | `10,571.2 → 9,966.6` | `17.69 → 14.80` | `331.09 → 395.88` | `10,954.9 → 10,289.3` | `4.91 / 5.86` |
| `pallets__flask-5014` | 27,320 | `17,246.8 → 16,276.2` | `17.33 → 14.45` | `206.71 → 307.21` | `17,893.9 → 16,659.6` | `2.61→3.48 / 3.58→4.44` |
| `psf__requests-1142` | 55,232 | `36,045.0 → 34,069.9` | `18.10 → 15.15` | `267.09 → 301.52` | `37,175.3 → 35,022.3` | `3.85→3.58 / 4.83→4.57` |

*(Agent output lengths were `54 → 54`, `124 → 124`, `130 → 112`, and `291 → 275` tokens in workload order; `server_tpot_ms` improved uniformly by **−16.3% to −16.9%** across all four long-context cases.)*

### 1.2 `T=8` Nsight Kernel Breakdown & `ptxas`

Matched `short_math` step-1 fixed-proposal `T=8` verify (`forge profile --nsys`, 48 logical visits):

| Target Verify cluster | Baseline (`b8cd527`) | Accepted (`wave2-small-bf16-fusion-accepted-build`) |
|---|---:|---:|
| Small BF16 cuBLAS GEMMs + `splitKreduce` + `Prep`/`Mix`/post-gate `Norm`/`rel_clip` | ~2.71 ms (~928 launches) | **`0.815 ms`** (**248 launches**: `MsgGateUpMix` `0.186`, `MsgGateDownSplit` `0.180`, `WrDuSinkSplit` `0.161`, `MsgGateApplyNorm` `0.148`, `RelClipLogits` `0.123`, `KvWeightProjSplit` `0.017`) |
| `BlockResidual` + `Merge` + non-message `Norm` | `1.48 ms` (208 launches) | **`0.834 ms`** (`BlockResidualStats` `0.236` + `BlockResidualApply` `0.598`, 240 launches; 0 standalone `Merge` / non-msg `Norm`) |
| `Conv` + `q/k_clip` + `v_norm` + `Cast` + `Add` | `1.02 ms` (480 launches) | **`0.558 ms`** (`FusedSublayerSconv` `0.362` [96×] + `FusedQkvPrep` `0.195` [48×]; 0 standalone `Cast`/`Add`/`Clip`) |
| **Total GPU kernels (all captured launches)** | **`13.223 ms` (`2,399` launches)** | **`10.554 ms` (`1,431` launches, −968)** |

All remaining Target Verify small-BF16 cuBLAS calls are eliminated; the only remaining 11 CUTLASS BF16 GEMMs (`0.198 ms`) belong to post-verify DFlash 2 context KV rebuild (`1 fc + 5×2 K/V`).

`ptxas` (`sm_120a`) reported **0 B spill loads and 0 B spill stores** across all modified CUDA units:
- `small_bf16.cu` (all 6 kernels): **`40–52` regs/thread**, **0 B stack**, **0 B spill**.
- `sconv.cu` (`FusedSublayerSconv` `40` regs, `FusedQkvPrep` `64` regs): **0 B stack**, **0 B spill**.
- `loop_res.cu` (`BlockResidualStats` `43` regs / `0 B` stack; `BlockResidualApply<false/true>` `40` regs / `120 B` stack, `0 B` spill).

---

## 2. Key Architectural Decisions, Repairs & Rejected Dead Ends

1. **Rejected dead end — Gram-matrix derived output RMS in `BlockResidual`**:
   - The initial Wave 1 prototype computed the symmetric Gram matrix $G_{a,b} = \langle x_a, x_b \rangle$ in `BlockResidualStats` and derived `inv_rms(out) = rsqrt(w^T G w / C + eps)` to stream output channels in 1 pass (`BlockResidualApply` took `0.298 ms` at `T=8`, pushing the un-repaired prototype to `10.27 ms`).
   - However, because `w^T G w` bypasses the FP32 rounding of the actual mixture `y = sum_b w_b x_b` and differs from `flint::row::InvRms`'s 4-lane tree order, `T=256` prefill drifted (logit RMSE `0.61`) and prefix-replay rollback diverged in `runtime-golden`.
   - **Accepted repair**: keep channel-split score/norm statistics for `T <= 16` (`8` splits for `T=4..16`, `16` for `T=1..3` preserving the original warp tree), and have each `BlockResidualApply` CTA (`grid = (queries, tokens)`) stage the FP32 mixture in SMEM and invoke `flint::row::InvRms` directly (and similarly in `MsgGateApplyNorm`). Cost: **+0.42 ms** at `T=8` (`10.27 → 10.69 ms`), restoring **bit-exact `T=1` and `T=256` prefill** (logits, carry, conv state, KV) and exact `0/3/8`-token SWA/SConv rollback.
2. **Matching cuBLAS split rounding & singleton GEMV order (`small_bf16.cu`)**:
   - Batched `WrDuSinkSplit` (`9` splits of 256 K-channels) and `MsgGateDownSplit` (`15` splits of 320 K-channels) round split partials through BF16 before FP32 reduction, matching cuBLAS's split-K epilogue; `T=1` uses the native SIMT GEMV accumulation order inside the fused kernels. This preserved **288/288** strict BF16 greedy and canonical matched-reduction parity without relaxing any existing golden threshold.
3. **Unaligned external BF16 ABI buffer guard (`inkling2_forward.cpp`)**:
   - Vectorized `LoadB4` requires 8-byte alignment; when an external C ABI caller passes a `d_hidden_out` pointer with only 2-byte BF16 alignment, `RunInkling` routes through an aligned scratch plane and copies out at completion (`0` overhead for aligned callers).

---

## 3. Numerical & Full Acceptance Verification

### 3.1 Teacher-Forced KLD (`weights kld`)

Compared accepted `current` (`ffb00d3dd908`) against outgoing `b8cd527` (`2d882949b3c1`) on `moe_attn_segmented` with NVFP4 Full KV and `chunk_size = 8`:

| Suite | Positions | Top-1 agreement | Median KL | Mean KL | p95 KL | Max KL | Unload loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| Short golden (`--suite golden`, all positions) | 361 | 354 / 361 (**98.06%**) | 3.09e−4 | 0.00655 | 0.0249 | 0.224 | 0 B |
| Agent continuations (`--continuation 256`) | 563 | 560 / 563 (**99.47%**) | **3.41e−9** | **0.000181** | 0.000846 | 0.0171 | 0 B |

Agent mean KL (`0.000181`, **99.47%** top-1) is nearly an order of magnitude tighter than prior rounds, with zero nonfinite logits and `0 B` unload loss.

### 3.2 Full GPU Gates, Unit Tests & HTTP Quality

- **New synthetic operator tests (`engine/tests/test_ops_golden.cpp`)**: Added direct GPU comparisons for all six fused operators at `T=1, 8, 16` (plus `T=32` for residual/conv), covering dual cross-pass queries, fused norm vs `inv_rms_out`, shared/distinct gate inputs, static/dynamic KV conv, split-K deltas, log scaling, boundary carries, traces, and committed state (`0 B` warmed teardown).
- **`dev check --gpu`**: **7/7 groups passed** (`ctest` 11/11, `ops-golden`, `e2e-golden`, `runtime-golden`, `dflash2-golden`, `forge-host`, `server`), `0 B` warmed teardown across all groups, **288/288** strict BF16 greedy and canonical matched-reduction parity, exact `0/3/8`-token SWA/SConv rollback, and zero changes to existing golden tolerances.
- **HTTP quality & smoke**: **6/6 canaries** passed, temperature-1.0 `seed 5080` streaming smoke passed (3/3), and **4/4 agent cases** emitted valid JSON calls to declared tools (`bash` × 3, `str_replace_editor` × 1).
- **`dev check --local`**: Passed (pytest + Rust tests + format/lint/hygiene).

---

## 4. Remaining Bottlenecks & Path to ≥ 70% Full-Round SOL

With Target Verify down to **`10.69 ms`** (`65.4%` SOL vs its `6.99 ms` floor) and pooled short HTTP full-round TPOT at **`13.73 ms`** (**`64.2%` SOL** vs the `8.815 ms` full-round floor), reaching **≥ 70% full-round SOL (`≤ 12.59 ms/round`, ~1.14 ms to go)** now centers on:

1. **DFlash 2 drafter + commit/context KV rebuild (`~2.9–3.0 ms` outside Target Verify)**: 5-layer BF16 drafter forward, shared vocab candidate selector, and the 11 context-KV rebuild GEMMs (`0.20 ms`) still run unfused cuBLAS + standalone glue ops.
2. **Remaining Target Verify long tail**: `BlockResidualApply` (`0.60 ms`, currently 1 CTA per `(query, token)` to preserve exact `InvRms` tree order) and `FusedSublayerSconv` (`0.36 ms`, strided state/trace layout).

---

**Key archived evidence (local `.runs/`):**  
Complete acceptance index `20261202T132359.846494Z-wave12-acceptance.md` & GPU transcript `20261202T132359.846494Z-wave12-acceptance.gpu.log`; `dev check --gpu` `20261202T131649.052798Z-dev-check-c9d09429.json`; `dev check --local` `20261202T132337.619035Z-dev-check-e8cd3a3f.json`; KLD golden `20261202T131658.082975Z-weights-kld-d8fe3b10.json` & agent `20261202T131937.760835Z-weights-kld-96507811.json`; HTTP comparisons vs `b8cd527` `20261202T131951.994430Z-bench-compare-9048e393.json` (`short`) & `20261202T132101.415931Z-bench-compare-54118929.json` (`agent`), canary `20261202T131945.537857Z-bench-run-65d23a4b.json`, smoke `20261202T132103.975291Z-bench-run-a6a897db.json`; Forge `T=8` A/B `20261202T132112.078638Z-forge-ab-8c345a75.json` / reverse `20261202T132113.903164Z-forge-ab-9777bd29.json`, `T=1` `20261202T132115.410297Z-forge-ab-9bb7bae7.json`, `T=256` `20261202T132123.530706Z-forge-ab-c8b6fe06.json`, `nsys` `20261202T132127.756242Z-forge-profile-d84be689.json`, MoE `20261202T132131.852574Z-forge-profile-cf7b45de.json`, `ptxas` `20261202T132134.794594Z-forge-ptxas-5e016184.json`, frozen baseline `20261202T132235.059210Z-forge-freeze-baseline-627dcf68.json` (SHA-256 `ffb00d3dd908e39de4959d024e972bcb2bc85239585782c3d24e37d04ad12828`; outgoing `b8cd527-pre-wave12` SHA-256 `2d882949b3c15c5c4500b2b55c65aadac57045f9d16783af9e71a6c0a3603dae`).
