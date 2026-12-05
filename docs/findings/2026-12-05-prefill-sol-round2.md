# Prefill SOL Round 2 on the RTX 5080

Production `w5-final-cand` prefills the 48 coding-agent prompts (`1,325,569` tokens) in **133.11 s** (**9,958.3 tok/s** pooled, **10,360.9 tok/s** median), down from **149.97 s** (**8,838.7 tok/s**) on `@prefill-sol-agent48-boundary` (**1.1267× / +12.67%** pooled; paired geomean speedup **1.1145×**, 95% CI `[1.1036×, 1.1282×]`, saving **16.86 s**). The four-case `agent` suite reached **10,033.7 tok/s** pooled (**1.1302× / +13.02%**). Long-context NVFP4 Full Attention rose from **93 → 153 useful TFLOPS** (**1.635×** at 32K/64K), and isolated `T=2048, pos=0` Forge prefill fell from **184.70 → 172.52 ms** (**−12.18 ms**, **170.28 ms** Nsight wall). Teacher-forced 256-token continuation KL against `prefill-sol-base` improved from **0.001696** to **0.001452** (below the 0.0015 gate, **99.818%** Top-1), `T <= 32` decode/verify stayed bit-exact with zero regression, and all 7/7 GPU acceptance groups passed with **0 B** spills and **0 B** VRAM loss.

## Production HTTP measurements

One NVIDIA GeForce RTX 5080 (GB203, `sm_120a`, 84 SMs, 960 GB/s GDDR7, driver `580.105.08`, CUDA `13.0.88`), remote loopback, EXL3 3.3 bpw (`moe_attn_segmented`), block-128 FP8 unembed and DFlash 2 drafter, NVFP4 Full KV, BF16 SWA, CUDA Graphs, verify width 8, default 2,048-token prefill chunks, zero GPU snapshots, and 512 MiB reserve (`max_context = 265,536`). All comparisons against `@prefill-sol-*` ran with zero `bench compare` warnings.

| Suite | Requests | Prompt tokens | Prefill s | Prefill tok/s | Rate vs prior | TPOT ms/round | Decode tok/s | Finish |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| agent48 | 48 | 1,325,569 | 133.113 | 9,958.3 | 1.127× | 11.408 | 438.35 | 48 tool_calls |
| agent | 12 | 330,918 | 32.981 | 10,033.7 | 1.130× | 11.557 | 421.22 | 12 tool_calls |
| short | 9 | 4,281 | 0.548 | 7,814.3 | 1.011× | 10.637 | 423.04 | 9 length |

`agent48` used one cold round and zero warmups (16,882 post-first tokens in 3,376 speculative rounds, 5.00 tok/round, summed client E2E 172.74 s, suite wall 174.19 s). `agent` and `short` used one warmup and three measured rounds. All 6/6 HTTP canaries passed (`@prefill-r2-canary`).

### Four-case `agent` medians (`@prefill-sol-agent` → `@prefill-r2-agent`)

| Case | Prompt tokens | Prefill ms | Prefill tok/s | Speedup | TPOT ms/round | Decode tok/s | Finish |
|---|---:|---:|---:|---:|---:|---:|---|
| django__django-11099 | 10,817 | 1,071.6 → 990.4 | 10,922 | 1.082× | 11.090 | 398.27 | 3 tool_calls |
| pydata__xarray-4687 | 16,937 | 1,722.5 → 1,574.7 | 10,756 | 1.094× | 11.546 | 512.73 | 3 tool_calls |
| pallets__flask-5014 | 27,320 | 2,925.3 → 2,629.3 | 10,390 | 1.113× | 11.103 | 416.54 | 3 tool_calls |
| psf__requests-1142 | 55,232 | 6,706.7 → 5,800.2 | 9,522 | 1.156× | 11.853 | 398.96 | 3 tool_calls |

### `agent48` by workload quartile (`@prefill-sol-agent48-boundary` → `@prefill-r2-agent48`)

| Quartile | Cases | Prompt tokens | Prefill s | Prefill tok/s | Speedup | TPOT ms/round | Decode tok/s |
|---|---:|---:|---|---|---:|---|---|
| Q1 | 12 | 123,071 | 12.42 → 11.41 | 9,907 → 10,791 | 1.089× | 11.31 → 11.21 | 429.2 → 453.3 |
| Q2 | 12 | 248,576 | 25.93 → 23.64 | 9,570 → 10,513 | 1.097× | 11.33 → 11.32 | 394.6 → 382.0 |
| Q3 | 12 | 352,471 | 38.55 → 34.54 | 9,155 → 10,206 | 1.116× | 11.52 → 11.52 | 480.3 → 473.9 |
| Q4 | 12 | 601,451 | 73.07 → 63.53 | 8,231 → 9,468 | 1.150× | 11.78 → 11.83 | 427.6 → 450.4 |

The longest prompt (`sphinx-doc__sphinx-7590`, 77,908 tokens) dropped from **10,485.8 ms** to **8,872.4 ms** (**1.182×**, **8,781 tok/s**).

### Paired case-median bootstrap comparisons

Geometric means of candidate/baseline ratios with paired bootstrap 95% intervals (2,000 resamples, seed 42). For latencies, values below 1.0 are faster.

| Metric | `agent48` (48 pairs) | `agent` (4 pairs) | `short` (3 pairs) |
|---|---|---|---|
| `prefill_ms` | **0.8973** `[0.8863, 0.9061]` (**1.1145×**) | **0.9002** `[0.8769, 0.9192]` (**1.1108×**) | 0.9981 `[0.9743, 1.0115]` |
| `client_ttft_ms` | **0.8994** `[0.8879, 0.9086]` (**1.1119×**) | **0.9030** `[0.8795, 0.9222]` (**1.1074×**) | 0.9973 `[0.9762, 1.0089]` |
| `client_e2e_ms` | — | **0.9019** `[0.8732, 0.9315]` (**1.1088×**) | 1.0197 `[0.9948, 1.0606]` |
| `server_tpot_ms` | **1.0013** `[0.9978, 1.0043]` | **0.9983** `[0.9956, 1.0001]` | **1.0005** `[0.9981, 1.0022]` |
| `server_decode_tok_s` | — | 1.0324 `[0.9334, 1.2146]` | 0.9742 `[0.9290, 0.9978]` |

### Short prompts and temperature-1.0 streaming smoke

| Run | Case | Prompt tokens | Median prefill ms | TPOT ms/round | Decode tok/s | Finish |
|---|---|---:|---:|---:|---:|---|
| short | short_chat | 63 | 29.50 | 10.48 | 545.7 | length |
| short | short_debug | 273 | 45.91 | 10.70 | 389.8 | length |
| short | short_review | 1,091 | 107.14 | 10.70 | 368.1 | length |
| temperature | short_chat | 63 | 30.44 | 11.29 | 348.9 | length |
| temperature | short_debug | 273 | 46.64 | 10.95 | 522.9 | length |
| temperature | short_review | 1,091 | 107.82 | 11.12 | 333.4 | length |

Temperature smoke used `temperature=1.0, seed=5080, warmup=0, rounds=1, --no-archive`.

## Forge progression and kernel breakdown

All Forge waves were screened with paired `forge ab` at `T=2048, pos=0` on the resident FP8/NVFP4 model (`kv_seq_len=252,864`, 450 MiB scratch). Each wave preserved 0 B VRAM loss and 0 B `ptxas` spills.

| Wave | Candidate | Key changes | Paired Δ vs parent (`T=2048`) | Nsight wall (`pos=0`) | Parity vs parent |
|---|---|---|---:|---:|---|
| 0 | `round2-base` | Baseline (`aef39f6`) | — | 181.38 ms | reference |
| 1B | `w1-moe-best` | Multi-block `GroupPrefill` (`1.22→0.23 ms`), heavy/3.5b-first tile order, zero-spill split-pass Gate/Up → Down fragment fusion (eliminates `PrepareFragments<1152>` and frees ~35 MiB MoE scratch) | −1.108 ms | 179.9 ms | bit-exact |
| 2 | `w2-attn-best` | `Nvfp4PrefillMmaWide`: 4-warp/64Q × 32K cooperative FP16 SMEM dequant + `ldmatrix.x4` + register Q + `ex2.approx` (`93→153 TFLOPS` at 32K/64K, **1.635×**); `SwaPrefillMma`: 64-key single-stage cooperative BF16→FP16 V conversion (`9.49→8.50 ms`) | −1.990 ms | 177.42 ms | NVFP4 RMSE `1.86e-5` |
| 3 | `w3-dense-best` | `DensePrepareShared` (single input load for matching Q/K/V/gate inputs) + aligned 64-bit `uint2` fragment stores | −0.546 ms | 176.9 ms | bit-exact |
| 4A | `w4a-loop-best` | Custom FP32-acc BF16 MMA `PrefillCtlUpMix` + `PrefillScaleNorm` (eliminating 3.62 GB FP32 forget/gain DRAM round-trip); vectorized/cached `ResidualRows` + 2-state register-specialized `ResidualRowsCross` | −2.209 ms | 175.94 ms | bit-exact |
| 4B | `w4b-aux-best` | 64×64 coalesced `PrefillCtlUpMix` (reusing weights across 4 strips, SMEM `z` & transpose); fused `DenseFinishConvPrefill` and 64-row `FinishAccumConvPrefill` (`1,541→1,445` launches) | −1.730 ms | 174.82 ms | bit-exact |
| 5 | `w5-final-cand` | Dense scaled segment drains (½ scale at K=2304, ¼ at K=3072, **−2.813 ms**); `sm_120a` hardware `tanh.approx.f32` / `ex2.approx.ftz.f32` in MoE SwiGLU, `PrefillCtlUpMix`, and `DensePrepare<3072>` (**−1.494 ms**); `__stcs` streaming `uint2` stores in `PrepareFragments<2304>` | −4.318 ms | **170.28 ms** | logits RMSE `0.557` vs W4B (`0.877` vs `round2-base`) |

Direct paired `forge ab` of `round2-base` vs `w5-final-cand` at `T=2048, pos=0`: **184.700 → 172.517 ms** (**−12.183 ms**, **1.071×**).

### Isolated long-context `Nvfp4PrefillMmaWide` (`T=2048`, 7-sample cold-cache medians)

| Position | MMA kernel ms (`w1` → `w2/final`) | Useful TFLOPS (`w1` → `w2/final`) | Full API incl. combine ms | BF16 output RMSE vs W1 |
|---:|---:|---:|---:|---:|
| 32,768 | 9.125 → **5.580** (**1.635×**) | 93.20 → **152.40** | 9.213 → **5.692** | `2.213e-5` |
| 65,536 | 17.890 → **10.951** (**1.634×**) | 93.63 → **152.96** | 18.001 → **11.051** | `1.861e-5` |

### Final Nsight Systems & `ptxas` summary (`w5-final-cand`, `T=2048, pos=0`)

1,445 kernel launches, **169.297 ms** GPU kernel time, **170.277 ms** graph wall (99.4% active). Every kernel across all four modified CUDA translation units reported **0 B spill loads and 0 B spill stores**.

| Kernel | Calls | Total ms | Regs/thread | Static SMEM B/CTA |
|---|---:|---:|---:|---:|
| `GroupedMoePrefill<2304>` (fused Gate/Up → Down frags) | 48 | 60.485 | 128 | 29,464 |
| `GroupedMoePrefill<1152>` (Down) | 48 | 31.418 | 128 | 4,360 |
| `DenseMmaPrefill<2304, true>` (QKVg) | 48 | 23.276 | 128 | 4,096 |
| `DenseMmaPrefill<3072, false>` (O) | 48 | 8.757 | 156 | 0 |
| `SwaPrefillMma<true, true, false>` | 40 | 8.630 | 255 | 41,984 |
| `PrefillCtlUpMix` | 96 | 5.184 | 48 | 10,240 |
| `PrepareFragments<2304, false>` | 48 | 4.763 | 20 | 0 |
| `FinishAccumConvPrefill` + `DenseFinishConvPrefill` | 96 | 5.585 | 40 / 36 | 17,152 / 4,864 |
| `Nvfp4PrefillMmaWide<true>` (`pos=0`) | 8 | 2.065 | 168 | 30,720 |
| Multi-block grouping (hist / prefix / scatter) | 144 | 0.227 | 10 / 39 / 22 | 512 / 1,040 / 512 |

### Rejected dead ends (do not repeat)

- **MoE `cp.async` SMEM B-staging alongside Gate/Up SMEM (`49 KB` SMEM)**: halved occupancy and spilled (`692/752 B` loads), losing to direct `__ldca` (`180.05 ms` vs zero-spill split-pass).
- **MoE direct paired `uint4` B loads (`206.8 ms`) & trellis staging (`217.3 ms`)**: regressed vs original `uint2` `__ldca`.
- **MoE `prev` trellis word via warp shuffle (`−0.76 ms`) & `next_cur` weight prefetch (`−2.01 ms` / 8 B spill)**: regressed due to live register pressure at the 128-reg/2-CTA boundary.
- **MoE `kJobStripe=16` (`−0.10 ms`) & 65% SMEM carveout (`−0.09 ms`)**: slightly slower than stripe 32 / default carveout.
- **NVFP4 8-warp/128Q & SMEM Q & 1/2-split at 64K**: 4-warp/64Q + register Q + 4 splits beat all alternatives (`11.44` vs `11.65` / `12.28 ms` at 64K); 144-reg NVFP4 regressed to `16.22 ms`.
- **SWA FP16-acc QK**: saved only `0.116 ms` in isolated SWA while whole-graph A/B was flat (`+0.024 ms`), not worth the precision change.
- **Dense fused O-projection epilogue (`+0.38 ms`)**: expanding 128→256 threads dropped occupancy on `O_proj` (`K=3072`).
- **Dense cached weight loads `__ldg`/`__ldca` (`+0.18`/`+0.09 ms`), panel-first grid (`+6.43 ms`), 48-load+shuffle (`+4.06 ms`), 96/128-row tiles (`+5.05`/`+9.50 ms`, spilled), 2 N-tiles/warp (`+0.55 ms`)**: all slower than row-first 64-row `__ldcs`.
- **Custom BF16 MMA for wide prefill `router+top8` (`−0.19 ms`) and `wr_du+attn_sink` (`−8.96 ms`)**: slower than cuBLAS at `T=2048`.
- **128-column `PrefillCtlUpMix` (`−0.29 ms`) & BF16-output cuBLAS forget/gain (`+1.41 ms` vs `+1.69 ms` FP32 MMA)**: 64×64 FP32 MMA beat both in speed and precision.

## Numerical accuracy, decode lock, and acceptance gates

### Fixed-proposal decode & `T <= 32` boundary lock (`round2-base` vs `w5-final-cand`)

| Prompt | Reference ms | Candidate ms | Change | Logits RMSE | State RMSE |
|---|---:|---:|---:|---:|---:|
| `short_math` (`T=27` prefill) | 21.890 | 21.896 | +0.03% | 0 | 0 |
| `short_math` (`T=8` verify) | 8.972 | 8.974 | +0.02% | 0 | 0 |
| 4,096 tokens (`T=8` verify) | 10.038 | 10.048 | +0.10% | 0 | 0 |

`T=32` boundary control also matched Wave 4B bit-for-bit (`0` logits and state error).

### Teacher-forced 256-token continuation KLD (`ref = prefill-sol-base`)

| Candidate | Case | Positions | Mean KL | p95 KL | Max KL | Top-1 | Nonfinite |
|---|---|---:|---:|---:|---:|---:|---:|
| `p5-best` (prior `main`) | Pooled | 549 | 0.0016963 | 0.010917 | 0.091769 | 99.818% | 0 |
| `w4b-aux-best` | Pooled | 549 | 0.0013379 | 0.006982 | 0.057407 | 99.818% | 0 |
| `w3-dense-segment-alt` | Pooled | 549 | 0.0011657 | 0.007831 | 0.033268 | 99.636% | 0 |
| **`w5-final-cand`** | Django | 55 | 0.0013056 | 0.004532 | 0.049553 | 100.000% | 0 |
| **`w5-final-cand`** | xarray | 125 | 0.0021904 | 0.011413 | 0.054424 | 100.000% | 0 |
| **`w5-final-cand`** | Flask | 113 | 0.0017912 | 0.009661 | 0.039269 | 99.115% | 0 |
| **`w5-final-cand`** | Requests | 256 | 0.0009742 | 0.004960 | 0.048119 | 100.000% | 0 |
| **`w5-final-cand`** | **Pooled** | **549** | **0.0014525** | **0.006700** | **0.054424** | **99.818%** | **0** |

Shrinking the NVFP4 Full Attention inner tile from 64 to 32 keys reduced FP16 PV accumulation error enough to pull pooled continuation KL below the 0.0015 threshold while delivering +12.7% faster `agent48` prefill.

### Acceptance gates (`dev check --local` + `dev check --gpu`)

- **Local (5/5 passed)**: `pytest` (247 passed), `cargo test` (31 passed), `clang-format`/`cargo fmt`/`ruff format`, `cargo clippy`/`ruff check`, hygiene.
- **GPU (7/7 passed, BF16 segmented target + BF16 drafter matched to golden fixtures)**: `ctest` (12/12 including `nvfp4_kv_tests`), `ops-golden` (0 B leak), `e2e-golden` (49/49, 102/102, 137/137 matched & dense tracks, 0 graph-vs-eager delta, 0 B teardown), `runtime-golden` (288/288 BF16 greedy & AR/DFlash 2 parity, 0 B teardown), `dflash2-golden` (49/49, exact rollback, 0 B teardown), `forge-host` (0 B loss), `server` (18 templates, 8 tokenizer cases).

## Archive ledger (`.runs/`)

- Wave 0 baseline save: `20261204T181710.756485Z-forge-run-92212edf.json`
- Wave 1B winner A/B, save, profile, ptxas: `20261204T190748.041870Z-forge-ab-676877ad.json`, `20261204T190817.086941Z-forge-run-feac62f2.json`, `20261204T190823.064042Z-forge-profile-b4f8e2d1.json`, `20261204T190716.498529Z-forge-ptxas-ff81fed5.json`
- Wave 2 winner A/B, profile, ptxas, long-context: `20261204T192535.424748Z-forge-ab-1314de94.json`, `20261204T192540.575073Z-forge-profile-cea79570.json`, `20261204T192544.866160Z-forge-ptxas-87c87f72.json`, `20261205-wave2-long-context.json`
- Wave 3 winner A/B, profile, segment-alt: `20261204T193609.905867Z-forge-ab-8eeee837.json`, `20261204T193615.448680Z-forge-profile-b8ddb036.json`, `20261204T193127.965462Z-forge-ab-0d795173.json`
- Wave 4A winner A/B, profile, ptxas: `20261204T195012.387041Z-forge-ab-ce771225.json`, `20261204T195018.392351Z-forge-profile-99bf22ef.json`, `20261204T195021.818627Z-forge-ptxas-c1ca8eba.json`
- Wave 4B winner A/B, profile, ptxas: `20261204T200111.525081Z-forge-ab-73186fcf.json`, `20261204T200130.534433Z-forge-profile-06d93534.json`, `20261204T200051.968161Z-forge-ptxas-744b19fd.json`
- Wave 5 final A/B (vs W4B, vs `round2-base`), save, profile: `20261204T201437.678468Z-forge-ab-ee2f4b56.json`, `20261204T201450.012138Z-forge-ab-84f8120c.json`, `20261204T201425.585665Z-forge-run-517c32af.json`, `20261204T201456.691466Z-forge-profile-a87e0714.json`
- Continuation KLD (`w4b-aux-best`, `w3-dense-segment-alt`, `w5-final-cand`): `20261204T200450.552114Z-weights-kld-9d411df3.json`, `20261204T200609.293618Z-weights-kld-b2580df5.json`, `20261204T201651.109012Z-weights-kld-8380dc8d.json`
- Fixed-proposal decode lock (`short_math` prefill/verify, 4K verify): `20261204T201724.519825Z-forge-ab-46fbb6eb.json`, `20261204T201736.417396Z-forge-ab-c5eb179b.json`, `20261204T201726.228429Z-forge-ab-c99013e9.json`
- Local & GPU acceptance: `20261204T201833.712240Z-dev-check-0677bacb.json`, `20261204T201856.566094Z-dev-build-7b7a4914.json`, `20261204T202939.494460Z-dev-check-2633b642.json`
- Production HTTP benchmarks (`@prefill-r2-*`) and compares: `20261204T203022.898110Z-dev-serve-8f0ef5bb.json`, `20261204T203025.660123Z-bench-run-6f2d3233.json`, `20261204T203029.153004Z-bench-run-d71c7dec.json`, `20261204T203130.792809Z-bench-run-af4bac8c.json`, `20261204T203438.387425Z-bench-run-6232ce9e.json`, `20261204T203454.329243Z-bench-compare-f9b8e70a.json`, `20261204T203454.400442Z-bench-compare-0fb29d02.json`, `20261204T203454.468106Z-bench-compare-0a8a080f.json`, `20261204T203455.486592Z-dev-serve-fab5428b.json`, `20261204T203458.610404Z-dev-status-f995557a.json`
