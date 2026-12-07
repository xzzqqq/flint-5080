# Decode Speculation, C2 Batching, NVFP4 Attention & Dynamic-Scaled FP8 MoE Prefill

- **Date:** 2026-12-07
- **Branch / commits:** `codex/decode-prefill-opt` (`1ba4f58..HEAD`)
- **Hardware / config:** Single RTX 5080 16 GB (`sm_120a`, 84 SMs, 960 GB/s), CUDA 13.0, Inkling 2 Mini EXL3 (`3.3 bpw`, `moe_attn_segmented`) + DFlash 2 (`flint-fp8-b128`), NVFP4 Full KV, `prefill_chunk_size = 2048`, `spec_verify_len = 8`, `max_concurrent = 2`, 4 GiB pinned host prefix cache.

## Executive Summary

Across ten verified optimization tracks on `codex/decode-prefill-opt` (plus a full Astra code-review hardening pass), we achieved **both** major decode and prefill speedups on a single RTX 5080 16 GB:
- **C1 Decode (`vs main`)**: round latency **−5.6% to −6.2%**, speculative decode throughput **+9.62%** on `agent48` (pooled **488.51 tok/s**, median **490.01 tok/s**, `48/48 tool_calls`), **+12.88%** on `agent`, **+26.25%** on `short`; `T=1` AR decode **1.27×** (`7.58 → 5.98 ms`); long-context NVFP4 attention **−0.032 ms @ 64K / −0.070 ms @ 128K** (bit-exact, `< 12.0 ms` at 128K).
- **C1 Prefill (`vs main`)**: overflow-proof block-wise dynamic-scaled FP8 MoE prefill (`v ∈ [2, 46)`, `m16n8k32.f16.e4m3.e4m3.f16`) improves `agent48` paired `prefill_ms` by **1.1162× (`−10.41%`, 11,055 tok/s pooled, 119.91 s)** and `agent` by **1.1145× (11,131 tok/s pooled)**, cutting `agent48` end-to-end client latency by **−12.65%** (`1.145×`), while **beating `main`'s FP16 prefill in continuation KL vs exact FP32 MoE (`0.001326 < 0.001392`, p95 `0.00775 < 0.00874`, 99.65% Top-1)**.
- **C2 Concurrency**: batched `T=16` drafter (**−0.384 ms/round**) + 16-row FP8 target unembed (**−0.646 ms/round**) save **−1.03 ms/C2 round** (**512.89 tok/s** aggregate C2 throughput, `186/186` parity).
- **VRAM & Quality**: load-time streamed NF4 quantization reclaims **336 MB VRAM**, keeping **`max_context = 241,216`** fully resident in 16 GB VRAM (zero CPU offload), with **6/6 GPU acceptance gates** and **6/6 canary** passing.

### Final Paired HTTP Benchmark vs `main` (`@kld-decode-*` → `@opt-final-*`)

| Suite | Cases / Runs | `prefill_ms` (cand/base) | `client_ttft_ms` | `server_tpot_ms` | `server_decode_tok_s` (95% CI) | `client_e2e_ms` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`agent48`** (`48/48 tool_calls`) | 48 / 48 | **`0.8959`** (**1.1162×**) `[0.8944, 0.8974]` | **`0.8908`** (**1.1226×**) | **`0.9382`** (`−6.18%`) | **`1.0962`** (**+9.62%**) `[1.0737, 1.1201]` | **`0.8735`** (**−12.65%**) |
| **`agent`** (`12/12 tool_calls`) | 4 / 12 | **`0.8973`** (**1.1145×**) `[0.8951, 0.9013]` | **`0.9003`** (**1.1108×**) | **`0.9392`** (`−6.08%`) | **`1.1288`** (**+12.88%**) `[1.0755, 1.1837]` | **`0.9056`** (**−9.44%**) |
| **`short`** (`9/9 length`) | 3 / 9 | **`0.9238`** (**1.0824×**) `[0.9194, 0.9293]` | **`0.9283`** (**1.0773×**) | **`0.9436`** (`−5.64%`) | **`1.2625`** (**+26.25%**) `[0.9779, 1.6339]` | **`0.8476`** (**−15.24%**) |

- `agent48` **client-side** (matching `README.md`): prefill **11,228 tok/s** median / **10,854 tok/s** pooled, decode **520.0 tok/s** median / **502.9 tok/s** pooled (Q4 38K–78K **529.7 tok/s** pooled / **511.1** median), summed E2E **146.83 s** (vs `172.85 s` on `main`, **−15.1%**).
- `agent48` **server telemetry**: prefill **11,055 tok/s** pooled / **11,547 tok/s** median (`1,325,569` prompt tokens in **119.91 s**); decode **488.51 tok/s** pooled / **490.01 tok/s** median (peak **678.6 tok/s**, Q4 **519.0 tok/s** pooled), median TPOT **10.69 ms** (`48/48 tool_calls`, `max_context = 241,216`).
- `agent` pooled prefill: **11,131 tok/s** (`330,918` prompt tokens in **29.73 s**); pooled decode: **485.64 tok/s** (`12/12 tool_calls`).
- `canary`: **6/6 PASS** (`math_reasoning`, `code_bugfix`, `tool_call_single`, `tool_call_multi`, `stop_sequence`, `utf8_stream_parity`).

---

## Verified Tracks

### 1. Best-First Tree Speculation (`T=8`) for C1 & C2 DFlash 2 (`1dc829a`)
- Replaced DFlash 2's 7-step linear greedy `Walk` in `engine/src/ops/dflash2.cu` with a Best-First tree builder (`kTreeInvTemp = 1/1.2f`) over the existing `7×16×16` transition score graph, preserving verify width `T=8`.
- Added `SpecTreeMeta` and `SpecAcceptPath` (`engine/src/ops/spec_tree.h`) and wired tree masks, depths, ancestor chains, and commit-tree rollback across SWA (`attn_swa.cu`), NVFP4 Full Attention (`attn_nvfp4_decode.cu`), relative logits (`small_bf16.cu`), EXL3 dense/MoE (`exl3_dense_mma.cu`, `exl3_moe_mma.cu`), SConv (`sconv.cu`), `spec_verify.cu` (`GreedyTree`), `spec_rollback.cu`, `spec_round.cpp`, `inkling2_forward.*`, `dflash2_forward.*`, `submodules.*`, and `c2_runner.cpp`.
- **Measured gain vs `main`:** `agent48` paired decode **+4.47%** (median `436.0 → 475.8 tok/s`), `agent` **+9.43%**, zero target KLD.
- **Verification:** `native C2 DFlash parity = 186/186`, `matched reductions AR vs DFlash 2 = 288/288`.

### 2. `T=1` Autoregressive Decode 1.27× Speedup (`f1ed16c`, `b957d65`)
- Enabled `SwaDecodeMma` for `p.tokens >= 1`, single-pass `BlockResidualDecode` for `T=1`, and vectorized/multi-split `small_bf16.cu` ops (`WrDuSinkSplit`, `MsgGateDownSplit`, `KvWeightProjSplit`) while keeping FP32 split accumulation at `T=1` and the exact `RouterGemv`.
- **Measured gain (`forge run --no-spec`, 4K ctx):** `7.580 ms (39.9% SOL) → 5.975 ms (50.6% SOL)` (**1.27×**), `KL = 6.79e-15`, `top-1 = 100%`, `288/288` BF16 greedy & teacher-forced parity (`short_math` dense `top64_rmse = 0.2619`, `short_sky = 0.2830`, `short_code = 0.2805`).

### 3. 2-Bit Lloyd-Max Coarse-to-Fine Drafter Unembed + Exact FP8 Rerank (`995ba5e`)
- Added `engine/src/ops/unembed_q2.{cu,h}`: builds a 122.4 MB MMA-swizzled 2-bit zero-mean Gaussian Lloyd-Max (`{-1.5078, -0.4531, +0.4531, +1.5078}` with BF16 per-128 RMS scales) index on GPU during `WeightsArena::Load` (~6 ms, zero disk checkpoint change, zero target KLD).
- **Key algorithmic fix:** Striding 16-row vocabulary tiles across `gridDim.x = 782` CTAs (`tile = (sub * 8 + warp) * gridDim.x + blockIdx.x`, `kTopPerCta = 4`) eliminates CTA cluster collisions on frequent ASCII/BPE token IDs (`0..12500`). Stage 2 (`CoarseSelectTop128` → `Fp8RerankScore128` → `Fp8RerankTop16`) evaluates exact FP8 dot products on top-256 candidates.
- **Kernel breakdown (`nsys`):** `UnembedQ2CoarseTopK = 0.146 ms` (86.8% of 960 GB/s SOL), `CoarseSelectTop128 = 0.013 ms`, `Fp8RerankScore128 = 0.006 ms`, `Fp8RerankTop16 = 0.002 ms` → **`0.168 ms` vs `0.600 ms` (3.6× faster, −0.38 ms/round)**.
- **Paired `agent48` (`@lab-t4-q2s-agent48` vs `@lab-t2-tree8-t12-agent48`):** `tokens_per_round = 0.9994` `[0.9970, 1.0010]` (exact acceptance parity), `server_tpot_ms = 0.9686` (`−3.14%`), `server_decode_tok_s = 1.0318` (**+3.18%**; cumulative **+7.80%** over `main`).

### 4. `NF4-g16` ALS Quantized DFlash 2 Drafter Linears (`f56de2a`)
- Added `engine/src/ops/dflash2_q4_mma.cu` / `dflash2_q4_ops.h` and `BuildQ4FromFp8` in `unembed_q2.cu`: quantizes all 5 drafter layers' `RunBlock` projections (`q, k, v, o, gate, up, down`) on GPU at load time into **16-level Gaussian Lloyd-Max (`NF4`)** with **per-16 BF16 scales** fitted via 3-init × 2-step closed-form Alternating Least Squares (ALS).
- Unpacks nibbles in registers via zero-smem warp-shuffle LUT (`__shfl_sync`) with a single `uint4` load fetching all 4 sub-block scales per 64-K block, while keeping `fc`, `StoreContextKv`, and `EnqueueSmallStore` in exact FP8 so drafter context KV has zero cumulative quantization error.
- **Why NF4-g16 ALS succeeded where INT4-sym-g64 failed:** On heavy-tailed transformer weights (`Student-t(df=6)`), `NF4-g16 ALS` achieves **22.34 dB SNR** vs **17.21 dB** for `INT4-sym-g64 (max/7)` (>3.2× lower MSE).
- **Measured (`forge ab` @4K & `agent48`):**
  - `forge ab` vs FP8 drafter (`lab-t4-q2unembed-v2`): **`−0.175 ms/round`** (`11.089 → 10.914 ms`), draft probability **`cosine_sim = 0.9985`**, `mean_abs_err = 0.0022`, `sampled_draft_ids_match = true`.
  - `agent48` (`@lab-t4-nf4g16-agent48` vs `@lab-t4-q2s-agent48`): `server_tpot_ms = 0.9819` (`−1.81%`), `tokens_per_round = 0.9946` `[0.9726, 1.0184]`, `server_decode_tok_s = 1.0129` (**+1.29%**, cumulative **+9.19%** vs `main` before Track 5).

### 5. Direct-Register Small-BF16 Relative Logits & Message Gate (`3ad75bb`, `ca45bd6`)
- Replaced `RelClipLogits` (which re-reduced `9 × 384` `rel` splits 16× per token and reloaded `rel_logits_proj` 8× across tokens) with `RelReduceClip` (`6 × T` CTAs, full 64-thread warps, exact 9-split BF16 parity) + `RelProjectBias` (64 CTAs loading each `16×16` weight tile once across all tokens).
- Replaced smem-staged `Panel::Load`/`ldmatrix` in `WrDuSinkSplitFast`, `MsgGateDownSplitFast` (`18` even splits for `t ∈ {4, 8}`, exact `15`-split path preserved for `T=1` & `t ∈ {12, 13, 16}` to keep `288/288` BF16 golden parity), and `MsgGateUpMix` with direct register `ld.global.cs.v4.u32` MMA, plus 72-CTA 1-wave `MsgGateApplyNormSplit`.
- **Measured (`nsys` @4K & `agent48`):** `WrDuSinkSplit 0.453 → 0.373 ms`, `RelClipLogits 0.245 → 0.140 ms` (+ `RelReduceClip`), `MsgGateDownSplit 0.166 → 0.138 ms`, `MsgGateUpMix 0.159 → 0.143 ms`; `agent48` `server_tpot_ms` dropped an additional **−0.64%** (`0.9936` `[0.9904, 0.9959]`, pooled `10.78 → 10.68 ms`), **100% bit-exact** on `ops-golden` (`relative logits 393216/393216`, `sliding_attention.prefill.y` `rmse = 0.000666956`).

### 6. C2 Batched `T=16` DFlash 2 Drafter (`d14b404`)
- Added `DFlash2Runner::EnqueueBlockPair`, `ProjectQ4C2` (`flint_dflash2_{qkv,gate_up,conv_post}_q4_c2`), and `UnembedQ2CoarseTopKC2` (`flint_dflash2_unembed_q2_rerank_c2`), wired into `C2BatchRunner::Impl::SpecBody`.
- Loads and dequantizes all 5 layers of `NF4-g16` weights and the 122.4 MB `UnembedQ2` table **once** per C2 round and multiplies both sequence slots (`2 × 8` tokens) in registers.
- **Matched C2 HTTP concurrency benchmark** (2 concurrent 256-token `temperature=0` requests, 5 runs, `c2_rounds = 70 / 159` identical token output):
  - Serial C2 drafter: `req0 = 1168.52 ms`, `wall = 1348.95 ms`, `agg_tok_s = 379.55 tok/s`
  - **Batched `T=16` C2 drafter:** `req0 = 1141.67 ms`, `wall = 1322.12 ms`, `agg_tok_s = 387.26 tok/s`
  - **Isolated C2 gain:** **−0.384 ms/round** across 70 C2 rounds (**1.66× faster C2 drafting**, **+2.03%** aggregate C2 throughput, **`native C2 DFlash parity = 186/186`**).

### 7. Streamed Load-Time NF4 Quantization — 336 MB VRAM Reclaim (`91e249b`)
- Streamed the 25 `{q, o, gate, up, down}_proj` FP8 drafter matrices through a temporary ~16 MiB GPU staging buffer during `WeightsArena::Load` directly into `NF4-g16` slots instead of retaining both FP8 (336 MB) and NF4 (223 MB) copies in VRAM (`fc_fp8`, `k_proj_fp8`, `v_proj_fp8`, and `unembed_fp8` remain resident for exact KV stores and FP8 reranking).
- **VRAM accounting:** `weights_B` dropped `12,949,589,248 → 12,605,924,608` (**−343.7 MB**), restoring **`max_context = 241,216`** (vs `203,904` before reclaim and `241,408` on `1ba4f58` `main`), `0 B` VRAM leak verified across repeated loads in `loader_tests`.

### 8. Batched 16-Row FP8 Target Unembed for C2 (`20807e0`)
- Previously, `Unembed<128>` in `engine/src/ops/unembed_fp8.cu` processed 8 rows per CTA (`grid.y = (rows + 7) / 8`). At C2 `T=16` (`c2_runner.cpp`), `grid.y = 2` read the entire 475.35 MB FP8 LM head and scales from DRAM **twice** per C2 round.
- Added `StepPair` / `PanelPair` in `engine/src/ops/fp8_w8a16.cuh` and a `Groups = 2` specialization (`Unembed<Block, 2>`, **60 regs, 0 B smem, 0 B spills**, 100% occupancy) for `rows > 8` (`grid.y = (rows + 15) / 16`), streaming and dequantizing each FP8 weight tile once across both 8-row halves while keeping `rows <= 8` (`Unembed<Block, 1>`, 50 regs) untouched.
- **Matched C2 HTTP concurrency benchmark** (2 concurrent 256-token `temperature=0` requests, 5 runs, `c2_rounds = 60 / 124`, identical output):
  - `Unembed<128, 1>` (`grid.y = 2`): `req0 = 996.00 ms`, `req1 = 1036.50 ms`, `wall = 1037.02 ms`, `agg = 493.72 tok/s`
  - **`Unembed<128, 2>` (`grid.y = 1`):** `req0 = 957.36 ms`, `req1 = 997.75 ms`, `wall = 998.26 ms`, **`agg = 512.89 tok/s`**
  - **Isolated C2 gain:** **−38.76 ms** across 60 C2 rounds (**−0.646 ms/round**, **+3.88%** aggregate C2 throughput, **100% bit-exact** across `{1, 7, 8, 17, 32}` in `unembed_fp8_tests` and `native C2 DFlash parity = 186/186`).

### 9. Vectorized Long-Context NVFP4 Full-Attention Decode (`d248935`)
- Added branchless `CopyAsyncFull` (`StageTile<128, true>`) for full 64-token tiles, paired `ScaleTwo` (`cvt.rn.f16x2.e4m3x2` + `__byte_perm`) to halve `sk`/`sv` shared loads and scale conversions, and 16-byte `uint4` `KeyFragmentPair` loads in `attn_nvfp4_common.cuh` + `attn_nvfp4_decode.cu` with unified `__maxnreg__(128)` (**0 B spills** on both `<false>` and `<true>`).
- **Paired `forge ab` (`lab-t10-base` vs `lab-t10-nvfp4`, 5 rounds each, 100% bit-exact `max_abs_err = 0`, `rmse = 0`):**
  - **4K ctx:** `10.5487 → 10.5479 ms` (`−0.001 ms`, neutral)
  - **64K ctx:** `11.2074 → 11.1755 ms` (**−0.032 ms**, 5/5 rounds faster; `Nvfp4DecodeMma<1>` `0.827 → 0.795 ms`, **−3.9%**)
  - **128K ctx:** `12.0634 → 11.9934 ms` (**−0.070 ms**, 5/5 rounds faster, crossing `< 12.0 ms/round` at 128K context)

### 10. Overflow-Proof Block-Wise Dynamic-Scaled FP8 MoE Prefill
- Implemented `sm_120a` `mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16` (450 TFLOPS) for `GroupedMoePrefill` (`exl3_moe_mma.cu`) on visits `v ∈ [2, 46)` (`t > 32`, `fast` path), keeping visits `0..1` and `46..47`, all Dense projections, and all `T <= 32` decode paths in exact FP16:
  - **EXL3 weight decode**: scales weights 2× (`0x22ee, 0xcd31` → `[-6.91, +6.90]`, quantized E4M3 max `7.0`) inside the existing `fma.rn.f16x2` instruction, then packs 4 E4M3 weights per lane with zero warp shuffles.
  - **Per-192-segment dynamic scale (`Gate/Up`, `K=2304`)**: `PrepareFragmentsFp8Seg` computes `PanelWht(128)` into 8B-aligned `Quad<__half>` smem (`18 KiB`, `__syncwarp()`), then reduces exact per-192-segment `amax` with `kGateUpFp8Peak = 48.f` (`192 × 7.0 × 48.0 = 64,512 < 65,504` strict FP16 non-overflow bound; 3,072× normal E4M3 dynamic range), storing FP32 scales in the unused half of `rotated` (**0 B extra VRAM**).
  - **Per-128-panel dynamic scale (`Down`, `K=1152`)**: scales each 128-element Hadamard panel with `kDownFp8Peak = 64.f` (`128 × 7.0 × 64.0 = 57,344 < 65,504` strict FP16 non-overflow bound) and wraps `DownPass` in `__noinline__` (**0 B spills** across all 19 kernels).
- **Measured speed & KLD (`570` agent continuation positions, `4` cases including 55K `psf__requests-1142`):**
  - Isolated `T=2048, pos=0` Forge prefill: `168.34 → 149.21 ms` (**1.128×**; `GroupedMoePrefill<2304>` `59.14 → 43.30 ms`, `GroupedMoePrefill<1152>` `30.90 → 26.18 ms`, 0 B spills, 0 B VRAM loss).
  - Teacher-forced 256-token continuation KL vs exact FP32 MoE (`ref-moe-fp32acc`): **0.001326** (p95 **0.00775**, Top-1 **99.65%**, `django = 0.000608`, `requests 55K = 0.000816`) — **strictly lower than `main`'s clamped FP16 prefill (`0.001392`, p95 `0.00874`, Top-1 `99.65%`)**.
  - Production HTTP `agent48` (`@opt-final-agent48` vs `@lab-final-agent48`): **`prefill_ms = 0.8959` (1.1162×, 11,055 tok/s pooled)**, **`client_ttft_ms = 0.8991` (1.1122×)**, **`server_tpot_ms = 0.9972`** (zero decode regression), `48/48 tool_calls`.
  - **Why Dense FP8 and INT8 MoE were rejected:** Dense FP8 (`QKV+O_gate+O_proj` or `Q+O_gate+O_proj`) had ~4× worse KL-per-ms (`0.00244 / 0.00193` vs `main` for only `−7.2 / −4.9 ms`). Per-128-panel INT8 `s8×s8→s32` MoE suffered `int32` chunk register pressure (`164.83 ms`, only `1.02×`).

---

## Rejected Dead Ends (Do Not Repeat)

1. **Track 1 — Naive FP8 Prefill MMA (`lab-t1-*`, 10 variants):** Achieved `1.15–1.20×` prefill speedup but caused `mean_kl = 0.0020` on agent continuations due to activation outliers lacking per-tile/per-row dynamic scaling. Rejected to preserve target model quality.
2. **Track 4B-v1 — Uniform `INT4-sym-g64 (max/7)` Drafter (`lab-t4-q4draft-v1`):** Cut 5-layer drafter linear time `0.511 → 0.279 ms` (`−2.17%` `agent48` TPOT), but uniform 15-level `max/7` over 64-weight blocks (`17.21 dB` SNR on heavy tails) plus quantizing `fc`/`StoreContextKv` dropped `agent48` `tokens_per_round` by **−2.60%** (`0.9740`, CI `[0.9570, 0.9888]`), yielding net `0.9956×` tok/s vs FP8 drafter. Superseded by `NF4-g16 ALS` + FP8 KV stores.
3. **Track 5 — `kRelFastSplits = 3` in `WrDuSinkSplitFast`:** Although `26 × 3 = 78` CTAs fits in 1 wave on 84 SMs, `6` K-chunks/warp required 96+ registers and spilled, regressing `forge ab` by **+0.138 ms** (`10.289 → 10.427 ms`) vs `kRelFastSplits = 9` (`2` K-chunks/warp, 0 spills).
4. **Track 5 — `BatchedDownSplits = 6` or `12` on `t = 12, 16` & `sky`:** Caused 1-ULP near-tie flips in `runtime-golden` (`sky` and `code` BF16 greedy). Using `BatchedDownSplits = 18` (9 splits on `x` + 9 on `msg`, matching cuBLAS 256-channel splits) for `t ∈ {4, 8}` and preserving exact 15-split `Project` elsewhere restored **`288/288` BF16 greedy**.
5. **Track 5 — Single-prompt `forge ab` MoE expert-count confounding:** Switching `RelReduceClip` from BF16-rounded split sum to FP32 split sum showed an apparent `−0.243 ms` win on the single 4K replay prompt solely because a 1-ULP shift flipped 2 near-tie MoE router selections (`GroupedMoeMma` dropped `3.647 → 3.486 ms` while `small_bf16` kernels were identical). Always verify small-kernel deltas with `nsys` per-kernel timing, not only single-prompt wall time.
6. **Track 8 — Flatter Tree Temperature + Depth Decay (`kTreeInvTemp = 1/1.5f`, `kTreeDepthDecay = 0.90f`):** Tested on full `agent48` (`@lab-t8-tree15-agent48` vs `@lab-t6-agent48`): `tokens_per_round = 1.0004` `[0.9840, 1.0203]` (no acceptance gain) and caused 1 prompt (`pytest-10081`) to hit `finish=length` (`47/48` vs `48/48` `tool_calls`). Reverted cleanly to `1/1.2f`.
7. **Track 9 — `GroupedMoeMma` `tile_rows = 8` / `RowGroups = 2` (C1 `T=8` & C2 `T=16`):** Tested both single-kernel (`if (rows <= 4) Project<1> else Project<2>`, `__launch_bounds__(128, 4)`) and split-dispatch (`GroupedMoeMma<K, 2>` for `rows > 4` + full 8-blk/SM `GroupedMoeMma<K, 1>` for `rows <= 4`) in `exl3_moe_mma.cu`. At C1 `T=8`, single-kernel regressed **+0.118 ms** (`10.509 → 10.627 ms`, halving occupancy 8→4 blk/SM) and split-dispatch regressed **+0.737 ms** (`10.536 → 11.273 ms`, wave-tail barrier across 96 launches). At C2 `T=16` (`c2_rounds = 70/159`), single-kernel saved only `−0.04 ms/round` (`1322.1 → 1319.2 ms`), while 3-blk/SM regressed `+10.3 ms` (`1332.4 ms`) and `PrepareFragments<K, true>` regressed `+6.8 ms` (`1328.9 ms`). Confirmed `tile_rows = 4` with full 8-block/SM `GroupedMoeMma<K, 1>` remains Pareto-optimal for both `T=8` and `T=16`. Reverted cleanly.

---

## Final Acceptance Verification

- **Astra (`gpt-6.2-astra`) code review hardening:** Resolved all 12 findings (5 Critical, 5 Moderate, 2 Minor) prior to final acceptance — strict FP16 non-overflow bounds (`w×2`, peaks `48/64`), `PrepareFragmentsFp8Seg` `Quad<__half>` alignment + `__syncwarp()` + safe scale guards, per-round/per-slot `used_tree` tracking in async C1/C2 and sync C1 tree rollback (`CommitVerify`), Forge ABI bump `10 → 11` (verified v10 module rejection) + C11-clean `forward_abi.h` (`cc -std=c11 -fsyntax-only`), SWA tree padded-key shift guard, Q2/Q4 wrapper bounds checks + `vid < fp8.n` guard + `nxt{}` init, honest pre-EOS parity reporting in `test_runtime_gpu.cpp`, and `WeightsArena::Load` expert-table stream sync.
- `./bin/dev check --local`: **ALL PASSED** (`pytest` 247/247, `cargo` 50/50, `format`, `lint`, `hygiene`).
- `./bin/dev check --gpu --only ctest,ops-golden,e2e-golden,runtime-golden,forge-host,server`: **ALL 6/6 PASSED** (`ctest` 12/12 including ABI v11 `forge_tests`, `ops-golden`, `e2e-golden` `288/288`, `runtime-golden` `288/288` + `0` tolerated tie flips + `native C2 DFlash parity = 186/186`, `forge-host` `0 B` leak, `server` chat golden + smoke).
- `./bin/bench run --suite canary,short,agent,agent48`: **6/6 canary PASS**, **48/48 `tool_calls`**, **11,055 tok/s** pooled prefill, **488.51 tok/s** pooled decode, **`max_context = 241,216`**.
