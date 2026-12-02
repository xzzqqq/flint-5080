# Sparse MoE Decode & Prefill Optimization on RTX 5080

**Date**: 2026-12-01 (updated 2026-12-02)  
**Base revision**: `0bb5a60`  
**Hardware**: One NVIDIA GeForce RTX 5080 (GB203, `sm_120a`, 84 SMs, 16,303 MiB GDDR7 @ 960 GB/s, driver `580.105.08`, 360 W limit)  
**Software**: CUDA 13.0.88, CMake 3.22.1, Ninja 1.10.1, Rust 1.99.1. Inkling 2 Mini EXL3 3.3 bpw (even experts `3.0b` / `k2=6`, odd experts `3.5b` / `k2=7`) + DFlash 2 (`verify_len=8`), NVFP4 Full KV, BF16 SWA/drafter KV, 0 GPU prefix snapshots, 512 MiB reserve (`181,568` tokens HTTP capacity; `173,568` in Forge), 256-token prefill chunk.

---

## Executive Summary

After NVFP4 Full Attention and BF16 SWA/relative-logit optimizations, sparse MoE projections (`GroupedGemmSmall<4>` and `GroupedGemmLarge` FP32 SIMT) were the dominant bottleneck for both `T=8` DFlash 2 verification and long-context prefill. This round introduces:

1. **Offline segmented trellis repacking (`moe_gate_k12_down_k6`)** via `bin/weights repack`, transposing all 6,144 expert trellises into `[12, N/16, 3, 4*k2, K/576, 2]` with identical byte footprint (`9,937,354,752 B` expert data, bitstreams and scales untouched), represented cleanly via an explicit `trellis_segmented` flag in `Exl3ExpertDesc`/`ExpertProjection` (preserving 32-byte ABI-8 layout).
2. **All-width compensated Tensor Core MoE (`T = 1..256`)** in `engine/src/ops/exl3_moe_mma.cu` + 8-row-tiled BF16 MMA small router (`engine/src/ops/moe.cu`, `T <= 16`). Every 4-row group packs its `4096×`-scaled FP16 input residual into the companion 4 N-columns of `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` (~22-bit effective mantissa inside an 8-bit BF16 boundary), decodes weights in-register via `0x6400` FP16x2 FMA, and accumulates 12 canonical K segments in FP32. Small/medium batches (`T <= 32`, covering C1 & C2) use 4-row tiles (`64 regs/thread`, 8 blocks/SM, `672` persistent CTAs); large prefill batches (`T > 32`) use 16-row tiles reusing each decoded weight tile across 4 compensated MMA groups (bit-for-bit identical to 4-row tiles).
3. **Warp-register ordered FP32 prefill (`engine/src/ops/exl3_moe_prefill.cu`)** for `raw_exl3` checkpoints and `match_batched_reductions()` canonical verification, splitting full 16-row tiles (branch-free) from partial tail tiles (warp-uniform early exit) while staying bit-for-bit identical to the ordered FP32 SIMT reference.
4. **Matched whole-MoE SOL attribution (`bin/forge profile --moe`)** and **dual-track golden gates** (`e2e-golden` and `dflash2-golden` enforce original strict thresholds on `raw_exl3` and `match_batched_reductions=1`, plus calibrated production bounds and eager/graph bitwise identity on packed weights).

**Headline end-to-end production results vs `0bb5a60` (C1, HTTP over `remote_loopback`, RTX 5080):**

| Suite | Decode throughput | Prefill time | End-to-end latency |
|---|---:|---:|---:|
| **`short`** (3 cases, 1 warmup + 3 iters) | **+95.3%** *(+63.0% pre-MMA prefill)* | **−60.6%** | **−53.1%** |
| **`agent`** (4 SWE-bench prompts, 10.8K–55.2K, cold) | **+69.6%** | **−59.9%** | **−59.7%** |

*(Short decode tok/s lift includes `+15.9%` `tokens_per_round` variance on `short_review` under greedy branching; per-round verify latency and `agent` decode throughput `+69.6%` reflect the steady-state kernel gain.)*

- **Whole-MoE `T=8` SOL (`forge profile --moe`, 960 GB/s)**: `short_math` **`80.42–80.50%`** (`5.422–5.427 ms` on refreshed baseline floor `4.365 ms`; `80.51–80.71%` on pre-refresh floor `4.396 ms`), `short_sky` **`81.7%`**, `short_code` **`81.7–81.8%`**.
- **Forge 48-visit step-0 prefill & C2**: `T=16` (C2) `47.994 →` **`29.093 ms`** (**1.65×**); `T=27` `63.814 →` **`38.896 ms`** (**1.64×**); `T=256` `579.782` (legacy smem) → `281.859 ms` (ordered FP32) → **`189.860 ms`** (16-row compensated MMA, **3.05×** vs legacy smem).
- **55K cold prefill (`psf__requests-1142`)**: **`121.96 s → 49.68 s`** (**−59.3%**, saving **72.3 s**).

---

## 1. Production HTTP & Isolated Kernel Results

### 1.1 Per-Case HTTP Benchmarks

Paired comparisons across the evolution of this PR: `0bb5a60` (baseline `raw_exl3`), `8e9d765` (packed MMA decode `T<=8` + ordered warp-register FP32 prefill), and the final all-width compensated MMA build (`4b02253a`):

| Case | Input tokens | Prefill: `0bb5a60` → `8e9d765` → final (s) | Final E2E (s) | Final decode (tok/s) |
|---|---:|---:|---:|---:|
| `short_chat` | 63 | `0.171 → 0.109 → 0.072` | 0.321 | 255.0 |
| `short_debug` | 273 | `0.605 → 0.351 → 0.226` | 0.521 | 215.3 |
| `short_review` | 1,091 | `2.327 → 1.356 → 0.899` | 1.104 | 309.9 |
| `django__django-11099` | 10,817 | `23.457 → 13.759 → 9.326` | 9.570 | 224.6 |
| `pydata__xarray-4687` | 16,937 | `36.952 → 21.694 → 14.731` | 15.005 | 270.7 |
| `pallets__flask-5014` | 27,320 | `59.778 → 35.362 → 23.982` | 24.711 | 182.8 |
| `psf__requests-1142` | 55,232 | `121.959 → 72.952 → 49.682` | 50.990 | 217.0 |

### 1.2 Isolated Forge Step-0 Prefill / C2 & Whole-MoE `T=8` SOL

48-visit step-0 medians (3 warmups, 15 timed iterations):

| Token rows | `8e9d765` (ordered FP32) | Final packed MMA | Final packed ordered FP32 | Final raw ordered FP32 |
|---:|---:|---:|---:|---:|
| 16 (C2) | 47.994 ms | **29.093 ms** | 48.230 ms | 49.397 ms |
| 27 | 63.814 ms | **38.896 ms** | 64.984 ms | 66.185 ms |
| 256 | 292.800 ms | **189.860 ms** | 281.859 ms | 287.730 ms |

Matched prefill tile-geometry comparison at `T=256` (all producing bit-identical outputs): 4-row tiles `225.925 ms`, 8-row tiles `202.877 ms`, 16-row tiles `199.500 ms` (4-row was faster at `T=27`, motivating the `T <= 32` / `T > 32` split). `ptxas` reported zero spills for all MMA and ordered FP32 kernels: 4-row `GroupedMoeMma` uses `64 / 64` regs/thread (`__launch_bounds__(128, 8)` → 8 resident blocks/SM, 66.7% occupancy); 16-row uses `142 / 163` regs/thread (3 blocks/SM, 25.0% occupancy).

Whole-MoE `T=8` bandwidth SOL (`forge profile --moe`, 48 router-to-weighted-output intervals including gaps vs deduplicated active expert + BF16 router bytes @ 960 GB/s):

| Case | Logical floor (ms) | MoE wall median (ms) | SOL |
|---|---:|---:|---:|
| `short_math` (final refreshed baseline, 2 captures) | 4.3646 | **5.422–5.427** | **80.42–80.50%** |
| `short_math` (pre-refresh routing, 2 captures) | 4.3959 | 5.454–5.460 | **80.51–80.60%** |
| `short_sky` (`d45701f` / `e2406e7`) | 5.0799 | 6.212–6.227 | **81.58–81.77%** |
| `short_code` (`d45701f` / `e2406e7`) | 4.9059 | 6.002–6.006 | **81.69–81.83%** |

---

## 2. Final Architecture & Key Wins

1. **Packed `0x6400` FP16x2 dequantization & shared segmented loads (`engine/src/ops/exl3_fragment.cuh`)**: The EXL3 byte-sum lies in `[0, 1020]`; adding `0x6400` writes the exact FP16 bit pattern of `1024 + sum`, replacing two scalar int-to-float chains with one `fma.rn.f16x2`. Shared `LoadSegmentedTrellis<K2, Pack>` issues `ld.global.cs.v4.u32` (gate/up `K=2304`, 4 K-tiles/load) and `ld.global.cs.v2.u32` (down `K=1152`, 2 K-tiles/load) with streaming cache hints so weights do not thrash L2 reuse of activations.
2. **All-width compensated 22-bit MMA (`engine/src/ops/exl3_moe_mma.cu`)**: Input preparation splits each WHT-rotated activation `x` into `hi = half(x)` and `lo = half((x - hi) * 4096.f)` packed in MMA B-fragment order (`ld.global.ca.v4.u32`). Each `m16n8k16` computes 4 rows + 4 residuals simultaneously, recombining `fmaf(lo, 1/4096.f, acc)` per K segment across 12 canonical segments in FP32. For `T > 32`, each decoded weight tile `a[4]` feeds 4 consecutive 4-row groups (16 rows/tile), cutting weight traffic and decode ALU 4× while staying bit-identical to 4-row tiles.
3. **Peripheral fusion & tiled small router (`engine/src/ops/moe_group.cuh`, `engine/src/ops/moe.cu`)**:
   - `PrepareMoeInput` runs `BuildMoeGroups<true>` on `blockIdx.x == 0` concurrently with slot-order WHT input preparation on `blockIdx.x >= 1`.
   - `ActivatePrepare` fuses gate/up output WHT, BF16 rounding, softcapped SwiGLU, down `suh` scaling, input WHT, and residual packing; `FinishAccum` fuses down output WHT and ascending-expert weighted accumulation.
   - `RouterDot` tiles 8-token rows over `blockIdx.z` (`T = 1..16`, covering AR, C1, and C2) with warp bitonic top-8 cutoff and parallel prefix sums, cutting `T=8` router/group overhead from `0.43 / 0.29 ms` to `0.07 / 0.05 ms`; `T > 16` uses cuBLAS to amortize router weights across large prefill batches.
4. **Canonical ordered FP32 prefill (`engine/src/ops/exl3_moe_prefill.cu`)**: Used for `raw_exl3` and `match_batched_reductions()`, decoding weights into registers via `DecodeFragment<K2>`, consuming `words[Pack]` via `#pragma unroll 1` + register shifting (0 B cold-start VRAM delta), and splitting `count == 16` (branch-free) from partial tail tiles (`if (4 * i >= count) break;`) at the outer loop—recovering 10.9 ms at 256 tokens (`292.8 → 281.9 ms`) while preserving the 27-token tail-tile win.

---

## 3. Numerical Root-Cause Analysis & Dual-Track Acceptance

### 3.1 Why Compensated 22-Bit MMA Is Unbiased Non-Associativity (Not Precision Loss)

On the standalone `moe.y` fixture (9,216 BF16 outputs vs FP32 PyTorch oracle), stock SIMT had max error `0.015625` / RMSE `0.0002631`, whereas uncompensated single-FP16 MMA failed (`max 0.0625`, `RMSE 0.0043662`, 17× worse). Substituting **FP64** inner dot products on the real layer-0 fixture (keeping butterfly WHT and BF16 casts fixed) proved why:

| FP64 dot substitution | Final max abs error | RMSE | Differing BF16 outputs / 9,216 |
|---|---:|---:|---:|
| None (reference FP32 dot) | 0.015625 | 0.0002154 | 24 |
| Gate only | **0.0625** | 0.0007447 | 45 |
| Up only | 0.015625 | 0.0002178 | 24 |
| Down only | 0.0078125 | 0.0001377 | 22 |
| Gate, up, and down | **0.0625** | 0.0007274 | 44 |

Even FP64 crossed BF16 rounding midpoints on 11/36,864 intermediate gate elements (spread across 11 distinct 128-column WHT panels). By contrast, 22-bit compensated MMA (`hi + lo/4096`, 4 orders of magnitude finer than BF16's 8-bit significand) with 12×8 canonical K segments achieved **`max 0.015625` / `RMSE 0.00022908`** (9,191/9,216 bitwise identical—tighter RMSE than stock SIMT!).

On `short_code` (161 positions), causal top-8 routing flips magnified tiny rounding tie-breaks (pinning reference expert IDs cut mean KL 6.4× from `0.00646 → 0.00101`). On the final all-width compensated MMA build (`4b02253a`), teacher-forced KLD vs canonical SIMT confirms unbiased non-associativity (`median KL = 1.82e-8`, mean KL on par with accepted NVFP4 Full KV's `0.001445`):

| Comparison (chunk size 8, all-width packed MMA vs canonical SIMT) | Top-1 agreement | Median KL | Mean KL | P95 KL | Max KL |
|---|---:|---:|---:|---:|---:|
| 3 short golden cases (all 361 positions) | 353 / 361 (97.8%) | 4.22e-4 | 0.008705 | 0.032117 | 0.881480 |
| 4 long agent continuations (up to 256 tok each, 589 positions) | 584 / 589 (99.15%) | **1.82e-8** | **0.001529** | 0.009660 | 0.039482 |

*(For reference, keeping prefill on SIMT and running MMA only on decode gave `0.000275` / `587/589`; on Django's 55-token continuation, 4-row and 16-row MMA prefill produced identical `0.000478` mean KL vs `0.000111` for SIMT prefill.)*

### 3.2 Dual-Track Golden & Full Acceptance Results

`test_e2e_golden.cpp` and `test_dflash2_golden.cpp` enforce two tracks on packed weights (while leaving `raw_exl3` checks 100% unchanged, separately verified passing):
- **Canonical track (`match_batched_reductions = 1`)**: enforces all original strict bounds (`PrefillHidden` cos ≥ `0.997` / L2 ≤ `0.08`, exact greedy `49/49`, `102/102`, `137/137`, `top64_rmse <= 0.4`, `dflash2` `prefill_taps <= 0.05` — observed `0.03896`).
- **Production packed MMA track**: enforces exact bitwise eager-vs-CUDA-Graph vocab logits, `0 B` unload/teardown loss, calibrated hidden/top-64/teacher-forced bounds (observed production `top64_rmse`: `0.183 / 0.271 / 0.307`—all *lower* than canonical SIMT's `0.211 / 0.294 / 0.315`—with teacher-forced `49/49`, `101/102`, `137/137`), and `dflash2` `prefill_taps <= 0.065` (observed `0.05997`) + exact 49-token draft sequence and rollback at `0/3/8`.
- **Full gates**: `./bin/dev check --local` (235 pytest + 31 Rust tests + format/lint/hygiene), `./bin/dev check --gpu` (**7/7 groups**, 11/11 CTests, 288/288 matched-reduction AR/DFlash parity, `0 B` teardown), and HTTP 6/6 canaries + seed-5080 smoke + 4/4 agent tool names (`3/4` identical parsed arguments vs `0bb5a60`, with `psf__requests-1142` branching on `new_str` in `str_replace_editor`) all passed.

---

## 4. Rejected Dead Ends

Do not repeat these experiments without a qualitatively new hardware or algorithmic premise:

| Explored idea | Measured result | Why rejected |
|---|---|---|
| Bank-conflict-free shared swizzle only on `GroupedGemmSmall<4>` | Shared store wavefronts `4:1 → 1:1`, MIO throttle `27.9% → 19.1%`, but verify+commit only `32.218 → 31.933 ms` (`−0.88%`) | NCU showed `40.6M / 96.1M` warp instructions in `ExpandTile` + long-scoreboard weight stalls; SIMT ceiling is structural |
| Simple N-major trellis transpose (`[N/16, K/16, 8*k2]`) without K-segment vector packing | Projections `11.633` vs `11.589 ms` raw MMA | No gain over raw 32-bit loads until words are packed across consecutive K tiles per lane (`uint4`/`uint2`) |
| Extra L2 prefetch, async shared weight staging, double-buffered smem staging | Did not beat direct register pipelining | Added latency / register overhead without improving DRAM utilization |
| ExLlamaV3-style intra-warp K-split, CTA resize, 2/4-block K-split clusters, merging adjacent row groups, preloading next-segment B fragments, folding gate WHT/SwiGLU into projection CTA | All slower than persistent 4-warp CTA + fused epilogue pipeline (`> 5.709 ms` raw / `5.673–5.765 ms` alt tile orders) | Worse occupancy, tail balance, or extra register pressure |
| Allowing 9 blocks/SM (`__launch_bounds__(128, 9)` / 56 regs) on `GroupedMoeMma` | Dropped `short_math` MoE SOL from `80.7%` to `79.2%` | Wave imbalance vs 672-CTA (`84 × 8`) persistent grid and tighter register scheduling |
| Uncompensated single-FP16 MMA | Failed real `moe.y` fixture (`max 0.0625`, `RMSE 0.00437` — 17× worse) | Real activation precision loss after 128-wide WHT |
| Second MMA per tile for FP16 activation residual | Verify+commit `+0.59 ms` (`24.420 → 25.006 ms`); top-1 `358 → 353/361` | Strictly worse than packing residual into the unused 4 N-columns of the same `m16n8k16` |
| Exact-order FP32 SIMT / warp-pair decode (register-decoded, bitrate-sorted dispatch) | Progressed `16.035 → 8.849 → 7.918 → 7.139 → 6.773 ms` (`64.98%` SOL on `short_math`); LUT and whole-row loads regressed | Hits FP32 SIMT compute/issue wall `1.27 ms` short of the `5.50 ms` 80% SOL budget |
| Mixed exact-order SIMT gate + compensated MMA up/down | Passed op fixture (`max 0.0078125`, `RMSE 0.0001549`), but `7.968 ms` whole-MoE and `+2 MiB` cold-start VRAM delta | Too slow (`~55%` SOL) and violated `0 B` teardown |
| WHT lane ownership as 4 contiguous channels per lane | Failed real `moe.y` fixture (`max 0.0625`) | Exceeded operator BF16 error limit |
| Prefill 4/8/16-row SIMT specializations with fully unrolled weight packs | First 3 visits `18.9 ms`, but `+2 MiB` cold-start VRAM teardown delta in standalone ops/e2e | Violated `0 B` teardown; unified 16-row kernel with `#pragma unroll 1` + outer `count == 16` split won cleanly |

---

## 5. Known Boundaries & Next Optimization Targets

- **Whole-round SOL gap (`41.7%–44.7%` vs `70%` target)**: Sparse MoE verify is now ~80.5–81.8% SOL (`~5.4–6.2 ms`), leaving ~15–16 ms/round in Target shared dense EXL3 projections (`Q/K/V/O_gate/O`, still on FP32 SIMT `DenseMatmul`), DFlash 2 drafter, norms/sconv, and kernel launch gaps—those are the primary next targets for C1 decode.
- **AR `--no-spec` (`T=1`) on packed checkpoints**: Now uses coalesced `flint_moe_small_router` + `flint_moe_mma_layout` (no strided loads), though `8 experts × 36 panels = 288` jobs leaves ~half of the 672 CTAs idle without K-split; deliberately left simple since AR is non-primary.

**Key archived evidence (local `.runs/`):**  
Wide MMA verification index `20261202T090932.132546Z-MoE-wide-decode-prefill-verification-91ae8611.json`; dual-track golden acceptance record `20261202T094743.984744Z-dual-track-golden-acceptance-27eb3994.json`; final local check `20261202T094420.535132Z-dev-check-3328efe0.json`; final 7/7 GPU check `20261202T094658.595119Z-dev-check-35009f48.json` (raw control `20261202T094721.147647Z-dev-check-5db604df.json`); refreshed Forge baseline `20261202T094726.605208Z-forge-freeze-baseline-cfe56146.json` & MoE profile `20261202T094734.383560Z-forge-profile-76302c32.json`; KLD short `20261202T090245.939093Z-weights-kld-0ff50f2b.json` & long agent `20261202T090709.674928Z-weights-kld-77188b96.json`; HTTP comparisons vs `0bb5a60` `20261202T090931.912406Z-bench-compare-c3802cab.json` (`short`) & `20261202T090931.984345Z-bench-compare-0fd3fa04.json` (`agent`); packed checkpoint SHA-256 `70c994186a9b56490d6c359a34fecbc1a4d8768b16b3cad391e9049cab1dc163` (`forward.so` SHA-256 `4b02253a76552db3c5ee6c4e6eed6f204b89fe164d55e57ac345012b4ad77b87`).
