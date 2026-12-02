# Sparse MoE Decode & Prefill Optimization on RTX 5080

**Date**: 2026-12-01  
**Base revision**: `0bb5a60`  
**Hardware**: One NVIDIA GeForce RTX 5080 (GB203, `sm_120a`, 84 SMs, 16,303 MiB GDDR7 @ 960 GB/s, driver `580.105.08`, 360 W limit)  
**Software**: CUDA 13.0.88, CMake 3.22.1, Ninja 1.10.1, Rust 1.99.1. Inkling 2 Mini EXL3 3.3 bpw (even experts `3.0b` / `k2=6`, odd experts `3.5b` / `k2=7`) + DFlash 2 (`verify_len=8`), NVFP4 Full KV, BF16 SWA/drafter KV, 0 GPU prefix snapshots, 512 MiB reserve (`181,568` tokens HTTP capacity; `173,568` in Forge), 256-token prefill chunk.

---

## Executive Summary

After NVFP4 Full Attention and BF16 SWA/relative-logit optimizations, sparse MoE projections (`GroupedGemmSmall<4>` and `GroupedGemmLarge` FP32 SIMT) were the dominant remaining bottleneck for both `T=8` DFlash 2 verification and long-context prefill. This round introduces:

1. **Offline segmented trellis repacking (`moe_gate_k12_down_k6`)** via `bin/weights repack`, transposing all 6,144 expert trellises into `[12, N/16, 3, 4*k2, K/576, 2]` with identical byte footprint (`9,937,354,752 B` expert data, bitstreams and scales untouched).
2. **Compensated Tensor Core small-batch decode (`t <= 8`)** in `engine/src/ops/exl3_moe_mma.cu` + small BF16 MMA router (`engine/src/ops/moe.cu`), packing up to 4 grouped token rows and their `4096×`-scaled FP16 input residuals into the 8 N-columns of `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`, decoding weights in-register with `0x6400` FP16x2 FMA, and accumulating 12 canonical K segments in FP32.
3. **Warp-register FP32 prefill (`t > 8`)** in `engine/src/ops/exl3_moe_prefill.cu` for both raw and packed checkpoints, replacing shared-memory `GroupedGemmLarge` while preserving bit-for-bit accumulation and rounding order.
4. **Matched whole-MoE SOL attribution (`bin/forge profile --moe`)**, summing all 48 router-start-to-weighted-output wall intervals (including inter-kernel gaps) against exact within-visit deduplicated expert + router bytes captured on a separate replay of the same loaded DSO.

**Headline end-to-end production results vs `0bb5a60` (C1, HTTP over `remote_loopback`, RTX 5080):**

| Suite | Decode throughput | Prefill time | TTFT | End-to-end latency |
|---|---:|---:|---:|---:|
| **`short`** (3 cases, 1 warmup + 3 iters) | **+63.0%** | **−40.1%** | **−40.3%** | **−40.0%** |
| **`agent`** (4 SWE-bench prompts, 10.8K–55.2K, cold) | **+69.6%** | **−40.9%** | **−40.9%** | **−40.9%** |

- **Whole-MoE `T=8` SOL (`forge profile --moe`, 960 GB/s)**: `short_math` **`80.66–80.71%`** (`5.446–5.450 ms` vs `4.396 ms` floor after `__launch_bounds__(128, 8)` locked 64 regs/thread and exact 8 blocks/SM across 84 SMs; pre-cleanup `80.10–80.14%`), `short_sky` **`81.7%`**, `short_code` **`81.7–81.8%`**.
- **256-token prefill (Forge, 48 visits)**: `579.782 → 351.340 ms` (initial warp-register kernel) → **`293.982 ms`** (`1.97×` total; `short_math` 27-token `81.511 → 63.968 ms`) after sharing `ld.global.cs` segmented loads and partial-tile row-group early exit.
- **Whole-round DFlash 2 SOL**: `20.44–22.03 ms/rnd` (`−40.9%` short / `−40.8%` agent TPOT), reaching **`41.7%–44.7%`** whole-round SOL across the 7 HTTP workloads.

---

## 1. Production HTTP & Isolated Kernel Results

### 1.1 Per-Case HTTP Benchmarks (Final Combined Build)

Paired geomeans compare the final implementation (`moe_gate_k12_down_k6` decode + warp-register prefill with shared `ld.global.cs` segmented loads) against `0bb5a60` (`raw_exl3`), the decode-only commit (`d45701f`), and the initial prefill commit (`e2406e7`):

| Case | Input tokens | Decode (tok/s) | Prefill: `0bb5a60` → `e2406e7` → final (s) | Final E2E (s) | Whole-round SOL est. |
|---|---:|---:|---:|---:|---:|
| `short_chat` | 63 | 277.4 | `0.171 → 0.138 → 0.109` | 0.338 | 43.5% |
| `short_debug` | 273 | 201.7 | `0.605 → 0.427 → 0.351` | 0.665 | 43.0% |
| `short_review` | 1,091 | 176.7 | `2.327 → 1.619 → 1.356` | 1.714 | 42.7% |
| `django__django-11099` | 10,817 | 225.0 | `23.457 → 16.366 → 13.759` | 14.002 | 41.7% |
| `pydata__xarray-4687` | 16,937 | 268.9 | `36.952 → 25.649 → 21.694` | 22.165 | 44.1% |
| `pallets__flask-5014` | 27,320 | 167.7 | `59.778 → 41.533 → 35.362` | 36.179 | 43.2% |
| `psf__requests-1142` | 55,232 | 237.4 | `121.959 → 85.432 → 72.952` | 74.198 | 44.7% |

Relative to the initial prefill commit (`e2406e7`), unifying segmented loads onto `ld.global.cs` plus partial-tile early exit cut prefill by an additional **−18.4%** (`short`) / **−15.2%** (`agent`) and E2E by **−10.2%** / **−15.0%**.

### 1.2 Whole-MoE `T=8` Bandwidth SOL (`forge profile --moe`)

Measured at C1, step 1, `T=8` frozen baseline proposal, CUDA Graphs enabled, KV capacity `173,568`. Numerator counts each active expert once per logical visit (`3,002,112 B` even, `3,499,776 B` odd) plus `48 × 128 × 2,304 × 2 B` BF16 router weights; denominator sums all 48 router-start-to-weighted-output intervals including gaps:

| Case | Unique even / odd instances | Logical floor @ 960 GB/s (ms) | MoE wall median (ms) | SOL |
|---|---:|---:|---:|---:|
| `short_math` (final, 2 captures) | 649 / 641 | 4.3959 | **5.446–5.450** | **80.66–80.71%** |
| `short_sky` (`e2406e7` / `d45701f`) | 722 / 766 | 5.0799 | 6.212–6.227 | **81.58–81.77%** |
| `short_code` (`e2406e7` / `d45701f`) | 720 / 720 | 4.9059 | 6.002–6.006 | **81.69–81.83%** |

---

## 2. Final Architecture & Key Wins

1. **Packed `0x6400` FP16x2 dequantization (`engine/src/ops/exl3_fragment.cuh`)**: The EXL3 byte-sum lies in `[0, 1020]`; adding `0x6400` writes the exact FP16 bit pattern of `1024 + sum`, replacing two scalar int-to-float chains with one `fma.rn.f16x2` on exact FP16 scale/bias constants.
2. **Compensated 4-row + 4-residual MMA (`engine/src/ops/exl3_moe_mma.cu`)**: For `t <= 8`, each expert group caps at 4 token rows. Input preparation splits each WHT-rotated activation `x` into `hi = half(x)` and `lo = half((x - hi) * 4096.f)` packed directly into MMA B-fragment order (`ld.global.ca.v4.u32`). A single `m16n8k16` instruction multiplies all 4 rows and their 4 residuals against the same decoded weight tile, then recombines `fmaf(lo, 1/4096.f, hi)` per K segment in FP32.
3. **Segmented K-vectorized layout (`moe_gate_k12_down_k6`)**: Repacking expert trellises into `[12, N/16, 3, 4*k2, K/576, 2]` lets each active lane issue contiguous `ld.global.cs.v4.u32` (4 K-tiles at once for `K=2304` gate/up) and `ld.global.cs.v2.u32` (2 K-tiles for `K=1152` down) while preserving the 12 canonical K segments and software-pipelining the next segment into registers. Switching from raw 32-bit loads to segmented vector loads + fused grouping cut `short_math` MoE wall from `5.704` to `5.487 ms` (`gate_up`: `3.417 → 3.292 ms`, group+prep: `0.154 → 0.079 ms`).
4. **Zero-gap peripheral fusion & small BF16 router**:
   - `PrepareMoeInput` runs `BuildMoeGroups` on `blockIdx.x == 0` concurrently with slot-order input WHT preparation on `blockIdx.x >= 1`, saving a launch and barrier; `GroupedMoeMma<2304>` indexes inputs through the grouped-row-to-slot map.
   - `ActivatePrepare` fuses gate/up output WHT, BF16 rounding, softcapped SwiGLU, down `suh` scaling, input WHT, and residual B-fragment packing into one kernel; `FinishAccum` fuses down output WHT, ascending-expert-order routing weight reduction, and BF16 output write.
   - `RouterDot` + `Route<true>` (`engine/src/ops/moe.cu`) uses 9-split BF16 MMA + warp bitonic top-8 cutoff + parallel prefix sums, cutting router/grouping overhead from `0.43 / 0.29 ms` to `0.07 / 0.05 ms`.
5. **Warp-register FP32 prefill (`engine/src/ops/exl3_moe_prefill.cu`)**: For `t > 8` on both raw and packed checkpoints, each warp owns one 16-column N tile, decodes weights into registers via `DecodeFragment<K2>`, distributes decoded FP16 pairs via warp shuffle, and accumulates 4 splits × ordered FP32 FMAs across 16 rows with zero shared memory. Consuming `words[Pack]` via `#pragma unroll 1` + register shifting avoids local-memory spills and cold-start VRAM growth.

---

## 3. Numerical Root-Cause Analysis & Verification

### 3.1 Why Uncompensated FP16 MMA Failed the Operator Gate

The standalone `moe.y` fixture compares 9,216 BF16 outputs against an FP32 PyTorch oracle. Stock SIMT produced max error `0.015625` / RMSE `0.0002631`, whereas single-FP16 MMA produced max error `0.0625` / RMSE `0.0043662`. Controlled ablations on the real layer-0 fixture (fixing top-8 IDs, weights, butterfly WHT, and all intermediate BF16 casts, changing only inner dot precision to **FP64**) revealed why:

| FP64 dot substitution | Final max abs error | RMSE | Differing BF16 outputs / 9,216 |
|---|---:|---:|---:|
| None (reference FP32 dot) | 0.015625 | 0.0002154 | 24 |
| Gate only | **0.0625** | 0.0007447 | 45 |
| Up only | 0.015625 | 0.0002178 | 24 |
| Down only | 0.0078125 | 0.0001377 | 22 |
| Gate, up, and down | **0.0625** | 0.0007274 | 44 |

- **Takeaway 1 (BF16 rounding midpoints)**: Higher precision alone does *not* reproduce the reference's BF16 rounding decisions—even FP64 gate dots crossed rounding midpoints on 11/36,864 intermediate elements spread across 11 distinct 128-column WHT panels. Preserving the 12-segment × 8-tile canonical FP32 accumulation structure with `4096×` residual compensation was required to recover the operator gate (`max 0.015625`, `RMSE 0.00022908`, 9,191/9,216 bitwise identical).
- **Takeaway 2 (Routing sensitivity vs long-context quality)**: On `short_code` (161 positions), causal routing flips magnified small numeric deltas—under uncompensated MMA, 159/161 positions changed expert sets at least once, and pinning reference expert IDs cut mean KL 6.4× (`0.00646 → 0.00101`) and max KL 4.8× (`0.0644 → 0.0133`). On the final compensated MMA build, teacher-forced KLD against canonical SIMT is very small on real long-context continuations:

| Comparison (chunk size 8, packed vs canonical SIMT) | Top-1 agreement | Mean KL | P95 KL | Max KL |
|---|---:|---:|---:|---:|
| 3 short golden cases (all 361 positions) | 353 / 361 | 0.008705 | 0.032118 | 0.881480 |
| 4 long agent continuations (up to 256 tok each, 589 positions) | 587 / 589 | 0.000275 | 0.001116 | 0.025729 |

### 3.2 Full Acceptance Gates

- **Prefill bit-parity**: `flint_exl3_moe_prefill` matched the ordered FP32 reference **bit for bit** across both layouts, both bitrates (`k2=6/7`), both K dimensions (`1152/2304`), all row-tail sizes `1–16`, and full 48-visit Forge replays at `T = 9, 17, 33, 127, 255, 256, 257, 512`. Max logit diff on 361 decode positions vs decode-only commit: `0`.
- **Functional & HTTP gates**: All 7 `dev check --gpu` groups passed (11/11 CTests, `ops`/`e2e`/`runtime`/`dflash2` goldens, 288/288 matched-reduction AR vs DFlash 2 parity, exact rollback at accepted 0/3/8, `0 B` VRAM teardown delta, Forge host, server smoke). All 6 HTTP canaries, seed-5080 temperature-1.0 smoke, 4/4 agent `tool_calls` names and parsed arguments (vs `0bb5a60`), and 13/13 HTTP responses (vs decode-only) matched.

---

## 4. Rejected Dead Ends

Do not repeat these experiments without a qualitatively new hardware or algorithmic premise:

| Explored idea | Measured result | Why rejected |
|---|---|---|
| Bank-conflict-free shared swizzle only on `GroupedGemmSmall<4>` | Shared store wavefronts `4:1 → 1:1`, MIO throttle `27.9% → 19.1%`, but verify+commit only `32.218 → 31.933 ms` (`−0.88%`) | NCU showed `40.6M / 96.1M` warp instructions in `ExpandTile` + long-scoreboard weight stalls; SIMT ceiling is structural |
| Simple N-major trellis transpose (`[N/16, K/16, 8*k2]`) without K-segment vector packing | Projections `11.633` vs `11.589 ms` raw MMA | No gain over raw 32-bit loads until words are packed across consecutive K tiles per lane (`uint4`/`uint2`) |
| Extra L2 prefetch, async shared weight staging, double-buffered smem staging | Did not beat direct register pipelining | Added latency / register overhead without improving DRAM utilization |
| ExLlamaV3-style intra-warp K-split, CTA resize, 2/4-block K-split clusters, merging adjacent row groups, preloading next-segment B fragments, folding gate WHT/SwiGLU into projection CTA | All slower than persistent 4-warp CTA + fused epilogue pipeline (`> 5.709 ms` raw / `5.673–5.765 ms` alt tile orders) | Worse occupancy, tail balance, or extra register pressure |
| Second MMA per tile for FP16 activation residual | Verify+commit `+0.59 ms` (`24.420 → 25.006 ms`); top-1 `358 → 353/361` | Strictly worse than packing residual into the unused 4 N-columns of the same `m16n8k16` |
| Exact-order FP32 SIMT / warp-pair decode (register-decoded, bitrate-sorted dispatch) | Progressed `16.035 → 8.849 → 7.918 → 7.139 → 6.773 ms` (`64.98%` SOL on `short_math`); LUT and whole-row loads regressed | Hits FP32 SIMT compute/issue wall `1.27 ms` short of the `5.50 ms` 80% SOL budget |
| Mixed exact-order SIMT gate + compensated MMA up/down | Passed op fixture (`max 0.0078125`, `RMSE 0.0001549`), but `7.968 ms` whole-MoE and `+2 MiB` cold-start VRAM delta | Too slow (`~55%` SOL) and violated `0 B` teardown; co-issuing SIMT+MMA warps in one CTA pool did not help |
| WHT lane ownership as 4 contiguous channels per lane | Failed real `moe.y` fixture (`max 0.0625`) | Exceeded operator BF16 error limit |
| Prefill 4/8/16-row specializations with fully unrolled weight packs | First 3 visits `18.9 ms`, but `+2 MiB` cold-start VRAM teardown delta in standalone ops/e2e | Violated `0 B` teardown check; unified 16-row kernel with `#pragma unroll 1` + register shift won cleanly |

---

## 5. Known Boundaries & Next Optimization Targets

- **Whole-round SOL gap (`41.7%–44.7%` vs `70%` target)**: Sparse MoE verify is now ~80% SOL (`~5.5–6.2 ms`), leaving ~15–16 ms/round in shared EXL3 projections, DFlash 2 drafter, norms/convs, and kernel launch gaps—those are the next high-leverage targets.
- **AR `--no-spec` (`T=1`) on packed checkpoints**: `IndexedGemv` still walks segmented trellises with strided 32-bit loads (`word_stride = K / 576`); vectorizing `IndexedGemv` or routing `T=1` on packed weights through the MMA path is a clean follow-up.
- **C2 batched verify (`t = 9..16`)**: Currently `t > 8` falls through from compensated MMA to FP32 SIMT `flint_exl3_moe_prefill`; lifting the `rows <= 64` cap on `exl3_moe_mma.cu` (and generalizing the small router) is straightforward when targeting C2.

- **Prefill streaming loads & partial-tile trade-off**: Sharing `ld.global.cs` segmented loads in `exl3_fragment.cuh` cut 256-token prefill from `348.5 → 285.5 ms` (`294.0 ms` with the partial-tile `if (4 * i >= count) break;` check, which traded `+8.4 ms` at 256 tokens for `−8.9 ms` at 27 tokens: `72.9 → 64.0 ms`). Specializing the break only for small batches or guarding by tile fullness is an easy follow-up if squeezing long-prompt prefill further.

**Key archived evidence (local `.runs/`):**  
Decode acceptance index `20261201T061104.616119Z-MoE-packed-production-acceptance-evidence-e839d545.json`; prefill qualification `20261201T073450.015031Z-MoE-register-prefill-production-qualification-1b3d7c79.json`; final post-refactor Forge MoE profile `20261202T073424.721149Z-forge-profile-584c4c86.json`; final local check `20261202T073637.596244Z-dev-check-60e78b0b.json` & GPU check `20261202T073819.308998Z-dev-check-5a4a2763.json`; final HTTP `canary` `20261202T073828.350181Z-bench-run-2044d24c.json`, `short` `20261202T073840.329772Z-bench-run-4610e1fb.json`, `agent` `20261202T074107.787042Z-bench-run-813b02b1.json`, seed-5080 smoke `20261202T074118.389858Z-bench-run-2c079ed8.json`; packed checkpoint SHA-256 `70c994186a9b56490d6c359a34fecbc1a4d8768b16b3cad391e9049cab1dc163` (raw `f38e6e79e0a7074171d9b6ed5800c9f021c90b632ede4f9a950dba0563b5ed28`).
