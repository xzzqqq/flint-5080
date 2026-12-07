# Forge Creative Lab: Tree-DFlash2, T=1 AR MMA, UnembedQ2, NF4-g16 Drafter, Small-BF16 & C2 Batched Drafting

- **Date:** 2026-12-07
- **Branch / commits:** `codex/forge-creative-lab` (`1ba4f58..d248935`)
- **Hardware / config:** Single RTX 5080 16 GB (`sm_120a`, 84 SMs, 960 GB/s), CUDA 13.0, Inkling 2 Mini EXL3 (`3.3 bpw`, `moe_attn_segmented`) + DFlash 2 (`flint-fp8-b128`), NVFP4 Full KV, `prefill_chunk_size = 2048`, `spec_verify_len = 8`, `max_concurrent = 2`, 4 GiB pinned host prefix cache.

## Executive Summary

Across nine verified optimization tracks on `codex/forge-creative-lab`, we reduced C1 decode round latency by **−5.9% to −6.9%**, improved C1 speculative decode throughput by **+7.61%** on `agent48` (**+10.58%** on `agent`, **+28.64%** on `short`), accelerated `T=1` autoregressive decode by **1.27×** (`7.58 → 5.98 ms`), accelerated long-context NVFP4 full attention by **−0.032 ms @ 64K / −0.070 ms @ 128K** (bit-exact, breaking `< 12.0 ms` at 128K), cut C2 per-round latency by **−1.03 ms/round** combined (**−0.384 ms/round** from batched `T=16` drafting + **−0.646 ms/round** from 16-row FP8 unembed, **+3.88%** C2 aggregate tok/s to **512.89 tok/s**), and reclaimed **336 MB** of VRAM via load-time streaming NF4 quantization—keeping **`max_context = 241,216`** fully resident in 16 GB VRAM (essentially identical to `main`'s `241,408`) with **zero target KLD** and **6/6 GPU acceptance gates green**.

### Final Paired HTTP Benchmark vs `main` (`@kld-decode-*` → `@lab-final-*`, commit `b957d65`)

| Suite | Cases / Runs | `server_tpot_ms` (cand/base) | `server_decode_tok_s` (95% CI) | `tokens_per_round` | `client_e2e_ms` | `prefill_ms` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`agent48`** (`48/48 tool_calls`) | 48 / 48 | **`0.9408`** (`−5.92%`, `1.0630×`) `[0.9374, 0.9440]` | **`1.0761`** (`+7.61%`) `[1.0511, 1.0984]` | `1.0124` `[0.9880, 1.0331]` | **`0.9623`** (`−3.77%`) | `1.0000` |
| **`agent`** (`12/12 tool_calls`) | 4 / 12 | **`0.9397`** (`−6.03%`, `1.0642×`) `[0.9331, 0.9464]` | **`1.1058`** (`+10.58%`) `[1.0282, 1.1705]` | `1.0367` `[0.9564, 1.1019]` | `1.0055` | `1.0058` |
| **`short`** (`9/9 length`) | 3 / 9 | **`0.9306`** (`−6.94%`, `1.0746×`) `[0.9125, 0.9423]` | **`1.2864`** (`+28.64%`) `[1.0613, 1.7070]` | `1.1968` `[1.0000, 1.6000]` | **`0.8510`** (`−14.90%`) | `0.9576` |

- `agent48` pooled decode: **473.00 tok/s**, median **482.99 tok/s**, median TPOT **10.71 ms**, pooled TPOT **10.68 ms** (`48/48 tool_calls`, `max_context = 241,216`).
- `short` pooled decode: **500.97 tok/s**, median **534.42 tok/s**, median TPOT **9.81 ms** (`short_review` **632.5 tok/s**).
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

## Final Acceptance Verification (`d248935`)

- `./bin/dev check --gpu --only ctest,ops-golden,e2e-golden,runtime-golden,forge-host,server`: **ALL 6/6 PASSED** (`ctest` 12/12, `ops-golden`, `e2e-golden` `288/288`, `runtime-golden` `288/288` + `native C2 DFlash parity = 186/186`, `forge-host` `0 B` leak, `server` chat golden + smoke).
- `loader_tests` on real `flint-fp8-b128` + DFlash 2 weights: **PASSED** (`0 B` leak on repeated load, `weights_B = 12,605,924,608`).
- `./bin/bench run --suite canary,short,agent,agent48`: **6/6 canary PASS**, **48/48 `tool_calls`**, **`max_context = 241,216`**.
