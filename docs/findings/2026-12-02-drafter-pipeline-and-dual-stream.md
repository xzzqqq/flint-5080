# SConv Time-Major, DFlash 2 MMA Fusion, In-Graph Commit, Async Pipelining & Dual-Stream Overlap on RTX 5080

**Date**: 2026-12-02  
**Base revision**: `87732de` (PR #5)  
**Hardware**: One NVIDIA GeForce RTX 5080 (GB203, `sm_120a`, 84 SMs, 16,303 MiB GDDR7 @ 960 GB/s, driver `580.105.08`, 360 W limit)  
**Software**: CUDA 13.0.88, CMake 3.22.1, Ninja 1.10.1, Rust 1.99.1. Inkling 2 Mini EXL3 3.3 bpw (`moe_attn_segmented`, 0 B weight delta) + DFlash 2 (`verify_len=8`), NVFP4 Full KV, BF16 SWA/drafter KV, 0 GPU prefix snapshots, 512 MiB reserve (`181,568` tokens HTTP capacity), 256-token prefill chunk.

---

## Executive Summary

Building on `87732de` (`64.2%` pooled short full-round SOL, `13.73 ms/round`), this round targets the remaining Target Verify glue tail, the DFlash 2 drafter + context-KV rebuild (`2.49 ms` / 157 launches), host-device round boundaries, and CUDA Graph serial critical-path gaps:

1. **Wave 1 — Target Verify tail (`loop_res.cu`, `sconv.cu`, `spec_rollback.cu`)**:
   - **Exact-tree channel-parallel `BlockResidualApply` (`2 <= T <= 16`)**: partitions the reference 512-thread `flint::row::InvRms` binary tree across 8 single-warp CTAs (`BlockResidualApplySplit`, each computing 4 of the 32 final tree roots), finalizing message-site `inv_rms_out` deterministically in the last-arriving CTA and normalizing fused-norm sites in parallel via `BlockResidualNorm`. Preserves **bit-exact** `T=1`, `T=8`, and `T=256` logits.
   - **Time-major SConv layout (`[3, C]` state / `[3 + T, C]` trace)**: switches per-plane `kv_conv_state`, `sublayer_conv_state`, `kv_trace`, and `sub_trace` from channel-major to time-major (`0 B` VRAM delta) with coalesced/vectorized `float4` accesses across `sconv.cu` and `spec_rollback.cu`. Cuts `FusedSublayerSconv` from `362.7 → 135.4 µs` (**2.68×**), `FusedQkvPrep` from `193.8 → 149.1 µs`, and `Commit` from `17.1 → 6.8 µs`.
2. **Wave 2 — DFlash 2 MMA fusion, in-graph device commit & 1-round async pipelining (`dflash2_mma.cu`, `attention.cu`, `dflash2_forward.cpp`, `spec_round.cpp`, `spec_verify.cu`, `engine_runtime.cpp`)**:
   - **Custom `sm_120a` BF16 MMA & glue fusion for DFlash 2 (`dflash2_mma.cu`)**: cuts 5-layer drafter launches **`135 → 65`** (`2.268 → 2.061 ms` GPU) by fusing `kernel_proj + GroupedConv(side=0)`, `Q/K/V + RoPE + WriteKv`, `gate + up + SiLU`, and `o/down_proj + GroupedConv(side=1) + Add + partial_ss + ApplyNorm`; collapses `StoreContextKv` (`1 <= T <= 8`) from **22 → 3 launches** (`0.218 → 0.118 ms` GPU) with a single 80-CTA fused 5-layer `K/V + k_norm + RoPE + WriteKv` kernel; tunes 2K-window drafter `SwaDecodeMma<true>` to 32 splits + vectorized partial stores (`80.7 → 66.2 µs` at 4K context).
   - **Device-driven `Commit` + `StoreContextKv` inside the CUDA Graph**: executes `flint_swa_kv_restore_device`, `flint_sconv_commit_trace_device`, and masked `EnqueueStoreContextDevice` directly inside `SpeculativeRunner`'s single CUDA Graph using device-side `*d_accepted_draft` and `*d_error_code`, eliminating all 25 eager post-graph launches and the second host-device sync on normal rounds (outside-graph `commit_and_store_ms` drops **`0.140 ms → 0.3 µs`**), with exact host truncation rollback on EOS/stop/`max_tokens`.
   - **1-round async cross-round pipelining**: adds `flint_spec_advance_input` (device-side next-round `anchor`/`pos`/`seed` update with EOS/stop/context-limit veto) and double-buffered pinned outputs/events in `SpeculativeRunner` + `ModelExecutor::Decode`, overlapping Host token parsing, prefix-cache updates, and SSE callbacks with the next GPU Graph (**−0.143 ms/round** at 150 µs callback delay; `0.001 ms` overhead at 0 µs).
3. **Wave 3 — CUDA Graph dual-stream fork/join overlap (`dual_stream.h`, `inkling2_forward.cpp`, `submodules.cpp`)**:
   - Uses a runner-owned non-blocking auxiliary stream + RAII `DualStream::Branch` fork/join guard with strictly disjoint scratch slices.
   - Systematic per-group Forge A/B + `nsys` ablation retained **Group A** (`WrDuSinkSplit + RelClipLogits` ∥ `DenseQkvg + FusedQkvPrep`, 48/48 visits, **−0.184 ms**) and **Group B** (`BlockResidual(attn)` ∥ `BlockResidual(messages)`, 24/24 visits, **−0.110 ms**) for a combined **−0.299 ms** (`short_math`) / **−0.298 ms** (4K) / **−0.515 ms** (`T=1` AR) with bit-exact outputs, and rejected **Group C** (`Drafter unembed ∥ projection`, neutral/noisy).

**Headline end-to-end production results vs `87732de` (C1, HTTP over `remote_loopback`, RTX 5080, zero comparison warnings):**

| Suite | Decode throughput | Server TPOT (`ms/round`) | Prefill time | End-to-end latency |
|---|---:|---:|---:|---:|
| **`short`** (3 cases, 1 warmup + 3 iters) | **+8.92%** (`1.0892×`, CI `1.087–1.091`) | **−8.22%** (`0.9178×`, CI `0.916–0.919`) | **−0.33%** (`0.9967×`) | **−4.45%** (`0.9555×`) |
| **`agent`** (4 SWE-bench Verified, 10.8K–55.2K, cold) | **+3.60%** (`1.0360×`, CI `1.009–1.059`) | **−3.47%** (`0.9653×`, CI `0.945–0.991`) | **−0.18%** (`0.9982×`) | **−0.26%** (`0.9974×`) |

- **Pooled short full-round SOL** (vs `8.815 ms` short-context DFlash 2 floor): **`64.22% → 69.87%`** (`13.727 → 12.615 ms/round`, **−1.112 ms/round**); `short_chat` reaches **`70.55%`** (`12.494 ms/round`, **`458.4 tok/s`**), `short_review` reaches **`532.9 tok/s`**.
- **55.2K cold `psf__requests-1142`**: TPOT **`15.145 → 14.203 ms/round`** (**−0.942 ms/round**), decode **`301.5 → 321.5 tok/s`**.
- **Numerical parity**: **0.0 KL** and **361/361 Top-1** on golden; **0.0 KL / 0.0 max logit diff** and **563/563 Top-1** on matched-width agent continuations; **byte-identical** reasoning, content, and JSON tool-call payloads across all 4 agent cases; **7/7 GPU gates passed** with `0 B` warmed teardown and `0 B` `ptxas` spill across all 77 kernel records.

---

## 1. Production HTTP & Isolated Forge Results

### 1.1 Per-Case HTTP Benchmarks (vs `87732de`)

Production server (`max_context = 181,568`, startup free VRAM `513,671,168 B` / `489.9 MiB`, NVFP4 Full KV, 0 GPU snapshots, 512 MiB reserve, DFlash 2 width 8, 256-token prefill chunk), paired medians over `remote_loopback` with **zero comparison warnings**:

| Case | Prompt tokens | Prefill ms (`87732de` → accepted) | Server TPOT ms/rnd (`87732de` → accepted) | Decode tok/s (`87732de` → accepted) | E2E ms (`87732de` → accepted) | Acc / Tok per round |
|---|---:|---:|---:|---:|---:|---:|
| `short_chat` | 63 | `53.02 → 52.66` | `13.647 → 12.494` | `420.12 → 458.39` | `204.45 → 191.79` | `4.818 / 5.727` |
| `short_debug` | 273 | `146.65 → 146.43` | `13.727 → 12.615` | `287.30 → 312.26` | `367.24 → 349.61` | `2.938 / 3.938` |
| `short_review` | 1,091 | `593.20 → 592.24` | `14.279 → 13.121` | `489.06 → 532.89` | `729.44 → 712.45` | `6.111 / 7.000` |
| `django__django-11099` | 10,817 | `6,293.3 → 6,278.7` | `14.376 → 14.413` | `335.16 → 334.30` | `6,458.9 → 6,444.7` | `3.909 / 4.818` |
| `pydata__xarray-4687` | 16,937 | `9,966.6 → 9,945.1` | `14.795 → 14.279` | `395.88 → 410.18` | `10,289.3 → 10,256.5` | `4.905 / 5.857` |
| `pallets__flask-5014` | 27,320 | `16,276.2 → 16,246.0` | `14.453 → 13.828` | `307.21 → 321.09` | `16,659.6 → 16,615.0` | `3.480 / 4.440` |
| `psf__requests-1142` | 55,232 | `34,069.9 → 34,035.3` | `15.145 → 14.203` | `301.52 → 321.53` | `35,022.3 → 34,933.7` | `3.583 / 4.567` |

*(Accepted drafts/round and tokens/round were 1.0000× identical across all 7 cases. On the shortest agent decode `django__django-11099`—only 11 decode rounds—the single pipelined round still in flight when EOS landed amortized across 11 rounds and offset the per-round gain; longer decodes `xarray`/`flask`/`requests` saw −0.52 to −0.94 ms/round net TPOT gains.)*

### 1.2 Wave-by-Wave Forge & Multi-Round Breakdown

| Stage | Workload / comparison | Reference → Candidate | Delta | Key observation |
|---|---|---:|---:|---|
| **Wave 1.2** | `short_math` fixed-proposal `T=8` E2E (`wave1-1 → wave1-2-sconv-tm`) | `10.597 → 10.321 ms` | **−0.276 ms** | `FusedSublayerSconv` `362.7 → 135.4 µs`, `FusedQkvPrep` `193.8 → 149.1 µs`, `Commit` `17.1 → 6.8 µs` |
| **Wave 2.1** | `short_math` / `4096` merged E2E (`wave1-2 → wave2-1-drafter`) | `12.609 → 12.198 ms` / `13.941 → 13.505 ms` | **−0.411 / −0.435 ms** | Drafter `135 → 65` launches (`2.268 → 2.061 ms`), `StoreContextKv` `22 → 3` launches (`0.218 → 0.118 ms`), 4K `SwaDecodeMma<true>` `80.7 → 66.2 µs` |
| **Wave 2.2** | `short_math` / `4096` merged E2E (`wave2-1 → wave2-2-device-commit`) | `12.239 → 12.226 ms` / `13.562 → 13.549 ms` | **−0.012 / −0.013 ms** | Outside-graph `commit_and_store_ms` `0.140 ms → 0.3 µs`; eliminates 2nd stream sync |
| **Wave 2.3** | Multi-round decode (15 pairs, 45 rounds, 0 µs / 150 µs callback) | `12.184 → 12.185` / `12.347 → 12.204 ms/rnd` | `+0.001` / **−0.143 ms/rnd** | Hides ~95% of inter-round Host/SSE callback bubble |
| **Wave 3** | `short_math` / `4096` merged E2E (`wave2-3 → wave3-final`, 120 samples) | `12.727 → 12.427 ms` / `14.055 → 13.758 ms` | **−0.299 / −0.298 ms** | Group A `−0.184 ms` + Group B `−0.110 ms` (reversed `−0.310 ms`); `T=1` AR `−0.515 ms` |

### 1.3 Final Forge Diagnostics & `ptxas`

- **Whole-MoE SOL (`forge profile --moe`, `short_math` step 1, 48 visits, 4,205,525,760 B, `4.381 ms` floor)**: **`79.02–79.04%`** vs **`78.95–79.00%`** on `87732de` under matched thermal conditions (`0 B` warmed unload loss).
- **Final Nsight Systems captures (`current`)**: merged round **`1,527` kernel launches** (`12.545 ms` summed kernel, `12.896 ms` wall, `0 B` unload); fixed proposal **`1,460` launches** (`10.486 ms` summed kernel, `10.818 ms` wall, `0 B` unload).
- **`ptxas` (`sm_120a`)**: **0 B spill loads and 0 B spill stores** across all **77 kernel records** in all 8 modified CUDA translation units (`loop_res.cu`, `small_bf16.cu`, `sconv.cu`, `spec_rollback.cu`, `spec_verify.cu`, `dflash2_mma.cu`, `dflash2.cu`, `attention.cu`).

---

## 2. Key Repairs & Rejected Dead Ends

1. **Exact-tree RMS repair for Wave 1.1 (`loop_res.cu`, `small_bf16.cu`)**:
   - The initial Wave 1.1 prototype reduced 9 contiguous 256-channel slices in `BlockResidualApply` and 36 64-channel slices in `MsgGateApplyNorm`. Although deterministic and ~0.37 ms faster in Forge, changing the FP32 reduction order relative to `flint::row::InvRms`'s 512-thread tree drifted on the strict BF16 `sky` greedy fixture (`351/361` golden Top-1).
   - **Accepted repair**: `BlockResidualApplySplit` partitions the exact 512-thread binary tree across 8 single-warp CTAs (`col = 4 * s + lane % 4`), each emitting 4 of the exact 32 final tree roots for `SplitInvRms`; `MsgGateApplyNorm` retains `87732de`'s exact row reduction. Result: **361/361** golden Top-1 (**0.0 KL**), **288/288** strict BF16 greedy, and **563/563** matched-width agent Top-1 (**0.0 max logit diff**).
2. **Rejected dead end — Wave 3 Group C (`Drafter unembed ∥ Drafter projection`)**:
   - Tested a dedicated 0-spill `sm_120a` BF16 MMA `flint_dflash2_head_proj` kernel on the auxiliary stream concurrent with cuBLAS `unembed`. Nsight confirmed 10.4 µs of overlap, but 120-sample Forge A/B measured `+0.0001 ms` on `short_math` and an unstable sign flip at 4K (`−0.0086 ms` initially, reversed on repeat) due to SM/memory contention against 93.6% SOL `unembed`. Rejected and removed from the final tree.
3. **Cold-start auxiliary stream VRAM note**:
   - Creating the runner-owned non-blocking auxiliary stream (`DualStream`) incurs a one-time ~2 MiB CUDA driver context allocation on cold process startup, with **0 B** additional growth over 256 create/fork/join/destroy cycles and **0 B** warmed unload/teardown loss (`181,568` tokens HTTP capacity preserved identically).

---

## 3. Numerical & Full Acceptance Verification

### 3.1 Teacher-Forced KLD (`weights kld`)

Compared accepted `current` (`8e9b6f074e48`) against preserved PR #5 `wave2-small-bf16-fusion-accepted-build` (`ffb00d3dd908`) on `moe_attn_segmented` with NVFP4 Full KV and `chunk_size = 8`:

| Suite | Positions | Top-1 agreement | Median KL | Mean KL | p95 KL | Max KL | Max logit diff | Nonfinite | Unload loss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Golden (`--suite golden --all-positions`) | 361 | **361 / 361 (100%)** | **0** | **0** | **0** | **0** | **0** | 0 | 0 B |
| Agent (`--continuation 256`, PR #5 protocol) | 563 | 560 / 563 (99.47%) | 3.41e−9 | 0.000181 | 0.000846 | 0.0171 | 10.54 | 0 | 0 B |
| Agent (`--continuation 256`, matched-width replay) | 563 | **563 / 563 (100%)** | **0** | **0** | **0** | **0** | **0** | 0 | 0 B |

*(In the standard continuation protocol, `ref` generates 1 row at a time while `cand` scores in chunks of 8, reproducing PR #5's exact numbers. Replaying both builds at width 8 on the archived continuation IDs yields bitwise-identical logits across all 563 positions.)*

### 3.2 Full GPU Gates, Unit Tests & HTTP Quality

- **`dev check --gpu`**: **7/7 groups passed** (`ctest` 11/11, `ops-golden`, `e2e-golden`, `runtime-golden`, `dflash2-golden`, `forge-host`, `server`), **288/288** BF16 greedy and matched-reduction AR vs DFlash parity, **0 B** warmed teardown across all groups, zero tolerance relaxations.
- **New regression tests**: time-major SConv layout & scalar/vector rollback `0..8` (`test_ops_golden.cpp`); short-store accuracy, device-masked ring writes, and cross-boundary `5→0`/`5→3`/`8→8` + injected-error truncation rollback (`test_dflash2_golden.cpp`); multi-round pipelined greedy/stochastic parity, end-of-block live-prefix retention, mid-block stop/cancel discard, and 232.5 MB live-state veto invariance (`test_runtime_gpu.cpp`).
- **HTTP quality & smoke**: **6/6 canaries** passed, temperature-1.0 `seed 5080` streaming smoke passed (**3/3**, 62 chunks each with server telemetry), and **4/4 agent cases** emitted valid JSON tool calls (`bash` × 3, `str_replace_editor` × 1) matching `87732de` byte-for-byte.
- **`dev check --local`**: **5/5 groups passed** (237 Python tests, 27 Rust tests, format, lint, hygiene).

---

**Key archived evidence (local `.runs/`):**  
Acceptance summary `wave123-01a23754-acceptance.md` & GPU transcript `wave123-repair-gpu.log`; `dev check --gpu` `20261202T152553.210665Z-dev-check-32fdbd11.json`; `dev check --local` `20261202T155037.511938Z-dev-check-43763566.json`; KLD golden `20261202T152258.837959Z-weights-kld-ccbac970.json`, agent `20261202T152844.269619Z-weights-kld-e4a4777b.json` & matched-width `wave123-agent-matched-kld.json`; HTTP `/ready` `20261202T152849.733941Z-dev-serve-00b73562.json`, canary `20261202T152908.719356Z-bench-run-4445311b.json`, short `20261202T152914.842359Z-bench-run-2fa0afeb.json` / compare `20261202T152914.947694Z-bench-compare-c5da58c0.json`, agent `20261202T153024.063575Z-bench-run-fe6ba555.json` / compare `20261202T153024.203487Z-bench-compare-6b074ed1.json`, smoke `20261202T153026.746181Z-bench-run-f3e57773.json`; Forge MoE `20261202T153509.158606Z-forge-profile-81aa8296.json`, Nsight merged `20261202T153513.357186Z-forge-profile-99a1028a.json` & fixed `20261202T153517.556622Z-forge-profile-f5b528ca.json`, `ptxas` `20261202T153102.932778Z-forge-ptxas-3e475141.json`, frozen baseline `20261202T153500.561668Z-forge-freeze-baseline-0a95e0f2.json` (SHA-256 `8e9b6f074e486d1ee0292ddf0cfe0286b72b711af8fbcddfdebdca8c6e33e8f2`), Wave 3 ablation bundle `.runs/wave3-01a23746/`.
