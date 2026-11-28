# NVFP4 Target Full KV Cache — 128K Context Rollout & 4-Tier Verification

This report tracks the four-tier rollout and numerical acceptance of **NVFP4 Target Full KV** (while keeping Target 40-layer SWA KV and Drafter 5-layer SWA KV in BF16, removing the 3 GPU prefix snapshots, and preserving 0-VRAM `live_tokens_` linear continuation) on a single **RTX 5080 16 GiB** (`sm_120a`, driver 580.105.08, CUDA 13.0.88).

## Format & Layout

- **Scope**: Target Full Attention (`8` logical visits × K/V × `8` KV heads × `head_dim=128`).
- **Quantization**: Per-16-element blocks along `head_dim` (`8` blocks/head), FP4 E2M1 packed pairs (even in low nibble, odd in high nibble) + 1-byte FP8 E4M3 block scale with fixed power-of-2 shift `kNvfp4ScaleShift = 16.0f` (`0.5625 B/element`, `9 KiB/token` across all 8 Full visits, vs `32 KiB/token` in BF16).
- **Layout**: Token-major per-visit contiguous planes (`K_data`, `V_data`, `K_scale`, `V_scale`, each 256-byte aligned), enabling coalesced 128-bit data / 64-bit scale GPU loads and future contiguous D2H/H2D host KV offload.
- **Unified write-then-read**: Full NVFP4 attention reads both historical and newly written tokens from the NVFP4 cache, guaranteeing mathematical invariance across prefill chunk sizes and decode/verify widths.

---

## Tier 1 · Op-Level Quantization & Kernel Alignment (`ctest`)

**Status**: PASS (base revision `b46e824`, CUDA 13.0.88, `sm_120a`).

### Compilation & PTXAS (`engine/src/ops/attention.cu`)

- NVFP4 attention kernel: **48 registers**, **4,096 B shared memory**, **0 stack / 0 spill bytes** across all kernels in `attention.cu`.
- `cuobjdump --dump-sass` confirmed 128-bit packed-data loads and 64-bit scale loads for both K and V.

### GPU Unit Test Metrics (`nvfp4_kv_tests`)

1. **Pack / Unpack Exact Bit-Match** (zeros, all-zero blocks, `-0.0f`, subnormals, `k_l2_clip` boundary `±22.6274`, `±100`, random distributions, and `d_pos + pos_offset`):
   - Packed data mismatches: **0 / 5,120**
   - Scale byte mismatches: **0 / 640**
   - Dequantized BF16 mismatches: **0 / 10,240**
   - NaN / Inf count: **0**

2. **Decoupled Attention Kernel Alignment** (same dequantized K/V fed to NVFP4 kernel vs GPU BF16 FlashAttention and CPU FP32 reference, including `log_scale` at `position = 9000`):

| Capacity | Splits | Position | Tokens | CPU FP32 max abs err | CPU FP32 RMSE | GPU BF16 mismatches |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 16 | 448 | 1 | `9.696e-4` | `2.090e-4` | **0 / 3,072** |
| 512 | 16 | 448 | 8 | `1.912e-3` | `2.128e-4` | **0 / 24,576** |
| 512 | 16 | 448 | 64 | `1.912e-3` | `2.018e-4` | **0 / 196,608** |
| 16,384 | 32 | 9,000 | 1 | `2.331e-4` | `3.932e-5` | **0 / 3,072** |
| 16,384 | 32 | 9,000 | 8 | `2.433e-4` | `3.831e-5` | **0 / 24,576** |
| 16,384 | 32 | 9,000 | 64 | `4.864e-4` | `3.916e-5` | **0 / 196,608** |

3. **Chunk-Size / Prefill-Decode Invariance** (64-token sequence):
   - `chunk=1` vs `chunk=8` (`d_pos + pos_offset`): **0 / 196,608** BF16 mismatches
   - `chunk=1` vs `chunk=64`: **0 / 196,608** BF16 mismatches

4. **Regression Checks**: `./bin/dev check --local` and `./bin/dev check --gpu` (all 11 CTests, golden, `forge-host`, and server checks) passed.

---

## Tier 2 · Selectable NVFP4 Wiring & Short/Long-Context Teacher-Forced KLD Gate

**Status**: The historical prompt-tail gate failed on all four long prompts. The assistant-continuation gate passed on all four. BF16 remains the default.

### Infrastructure & Controls

- Wired `FlintKvFormat` (`FLINT_KV_BF16` / `FLINT_KV_NVFP4`) under Forward ABI 8 (`engine/src/loader/model_views.h`, `kv_layout.h`, `arenas.{h,cpp}`, `submodules.cpp`), keeping `FLINT_KV_BF16` as production default.
- Upgraded `Replay::Kld` and `weights kld` with fast chunk-256 prefill before `eval_start`, `--ref-kv-format` / `--cand-kv-format`, and `--suite agent --eval-tail N`.
- Controls on `django__django-11099` (256 evaluated positions) ruled out implementation bugs:
  - BF16 vs BF16: **0.0** logit diff across all 256 positions (`.runs/20261128T130935.675062Z-weights-kld-4ba1476d.json`).
  - Quant→dequant round-trip into BF16 attention vs packed NVFP4 attention: **exact match (0 diff)** across all 256 positions (`.runs/20261128T131056.051110Z-weights-kld-b6559a3d.json`).
- Scale range audit across all 10,817 positions × 8 Full visits (`5,538,304` blocks/plane): **0** saturated scales, **0** subnormal scales, **0** rounded-to-zero scales (`K` shifted scales `0.602–53.33`, `V` shifted scales `0.223–30.17`, well inside E4M3 normal range `[0.0156, 448]`).

### KLD Gate Results (BF16 Full KV vs NVFP4 Full KV, same `forward.so`)

Archives: `.runs/20261128T125540.890632Z-weights-kld-46fc87ae.json` (`golden`), `.runs/20261128T130806.636390Z-weights-kld-31ded6c0.json` (`agent`).

| Case | Tokens | Eval start | Positions | Mean KL | P95 KL | Max KL | Top-1 match | Max \|Δlogit\| | NaN/Inf |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `short_math` | 75 | 26 | 49 | `0.000662` | `0.002859` | `0.013251` | 100.00% | `3.5925` | No |
| `short_sky` | 125 | 23 | 102 | `0.003344` | `0.016536` | `0.034576` | 99.02% | `5.4353` | No |
| `short_code` | 161 | 24 | 137 | `0.003598` | `0.022105` | `0.053783` | 99.27% | `8.9469` | No |
| **Golden total** | **361** | — | **288** | **`0.003008`** | **`0.016536`** | **`0.053783`** | **99.31%** | **`8.9469`** | **No** |
| `django__django-11099` | 10,817 | 10,561 | 256 | `0.853051` | `5.282926` | `13.1972` | 78.91% | `21.9848` | No |
| `pydata__xarray-4687` | 16,937 | 16,681 | 256 | `0.373494` | `1.128344` | `24.2293` | 89.06% | `22.9239` | No |
| `pallets__flask-5014` | 27,320 | 27,064 | 256 | `0.198159` | `0.650351` | `9.6485` | 94.53% | `16.9602` | No |
| `psf__requests-1142` | 55,232 | 54,976 | 256 | `0.156217` | `0.541997` | `9.3732` | 93.75% | `16.7700` | No |
| **Agent total** | **110,306** | — | **1,024** | **`0.395230`** | **`2.287869`** | **`24.2293`** | **89.06%** | **`22.9239`** | **No** |

### Root-Cause Ablation on `django__django-11099` (256 prompt-tail positions)

Archive: `.runs/20261128T132442.101657Z-django-kv-ablations-fd4388d4.json`.

| K format | V format | KiB/tok | Mean KL | Median KL | P95 KL | Max KL | Top-1 / 256 |
|---|---|---:|---:|---:|---:|---:|---:|
| NVFP4 (production) | NVFP4 | 9.0 | `0.8531` | `0.00261` | `5.2829` | `13.197` | 202 (78.9%) |
| NVFP4 | BF16 | 20.5 | `0.7158` | `0.00242` | `4.1297` | `11.114` | 209 (81.6%) |
| BF16 | NVFP4 | 20.5 | `0.6163` | `0.00071` | `3.1941` | `16.289` | 216 (84.4%) |
| FP8 E4M3 (fixed) | NVFP4 | 12.5 | `0.7275` | `0.00137` | `4.1843` | `15.090` | 214 (83.6%) |
| FP8 E4M3 (fixed) | FP8 E4M3 (fixed) | 16.0 | `0.6386` | `0.00071` | `4.2655` | `11.989` | 216 (84.4%) |
| FP8 E4M3 (dynamic) | NVFP4 | 12.6 | `0.6330` | `0.00245` | `4.0806` | `9.400` | 214 (83.6%) |
| **FP8 E4M3 (dynamic)** | **FP8 E4M3 (dynamic)** | **16.25** | **`0.5839`** | **`0.00151`** | **`3.6084`** | **`10.936`** | **209 (81.6%)** |
| WHT-128 NVFP4 | WHT-128 NVFP4 | 9.0 | `0.9068` | `0.00186` | `6.0860` | `16.631` | 215 (84.0%) |
| WHT-128 NVFP4 | BF16 | 20.5 | `0.6354` | `0.00167` | `4.2095` | `10.277` | 211 (82.4%) |
| Restoring Full slots 0 & 2 to BF16 | Restoring slots 0 & 2 | — | `0.5411` | `0.00105` | — | `16.22` | 219 (85.5%) |

**Key Observations**:
- **Extreme heavy tail, low median**: Median position KL is **`0.00255`** for NVFP4 and **`0.00151`** for dynamic FP8, while just **13/256 positions contribute 50.4%** of total KL (and ~40–50/256 positions spike to `KL > 1.0`).
- **Not specific to NVFP4**: Even **dynamic per-token-head FP8 E4M3** on both K and V produces **`mean KL = 0.5839`** and **81.6% Top-1** at the same position clusters (and higher KL than NVFP4 on some positions, e.g., `pos 10814`: FP8 `1.60` vs NVFP4 `0.61`).
- **Evaluation-set mismatch hypothesis**: The 256 evaluated positions in `--suite agent --eval-tail 256` are **historical prompt-tail tokens** (third-party tool calls and `cat -n` tool observations) rather than Inkling 2 mini's own generated assistant continuations; combined with 128-expert top-8 MoE routing and 3-pass loop sensitivity, even tiny FP8 perturbations trigger sharp logit flips on ambiguous prompt-tail tokens.

### BF16-generated assistant continuations

The BF16 reference prefills each frozen round-one prompt in up to 256-token chunks through its penultimate token. The last prompt token predicts the first assistant token. Each subsequent reference step feeds back one greedy token. Evaluation includes the EOS prediction and stops at EOS or 256 predictions. The candidate scores the same input sequence in batches of up to eight rows. KL uses the full unpadded vocabulary and FP64 accumulation. Django and xarray reached EOS. Flask and Requests reached the 256-position limit.

| Candidate | Case | Prompt tokens | Teacher-forced input tokens | Predictions | Mean KL | Median KL | P95 KL | Max KL | Top-1 matches | Max abs logit difference |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NVFP4 | `django__django-11099` | 10,817 | 10,871 | 55 | 0.00133227306 | 2.69331947e-10 | 0.0110071027 | 0.0221154678 | 55/55 | 7.63799095 |
| NVFP4 | `pydata__xarray-4687` | 16,937 | 17,009 | 73 | 0.00317724519 | 4.77210569e-09 | 0.0370336421 | 0.0534668022 | 71/73 | 8.54057908 |
| NVFP4 | `pallets__flask-5014` | 27,320 | 27,575 | 256 | 0.00136430183 | 1.68420928e-08 | 0.0076225263 | 0.0490585354 | 255/256 | 11.2096992 |
| NVFP4 | `psf__requests-1142` | 55,232 | 55,487 | 256 | 0.00131340424 | 9.87940091e-09 | 0.011185778 | 0.0269736724 | 254/256 | 12.7399127 |
| Dynamic FP8 | `django__django-11099` | 10,817 | 10,871 | 55 | 0.00116656488 | 1.88097706e-10 | 0.00466000145 | 0.0289624037 | 55/55 | 7.01228237 |

NVFP4 aggregate mean KL was 0.001547979 with 635/640 top-1 matches. All evaluated logits were finite. The temporary FP8 control rounded both K and V through E4M3 with a per-token, per-head FP16 scale. Its 55 Django continuation IDs matched the NVFP4 experiment’s BF16 reference exactly. Full-precision run records are `20261128T134358.099480Z-weights-kld-fa441fcd.json` and `20261128T134514.045342Z-weights-kld-e36f8bab.json`.

### Matched greedy DFlash 2 HTTP run

RTX 5080, remote loopback, verification width 8, CUDA graphs enabled, 256-token prefill chunks, zero prefix slots, 192 MiB reserve. Each case had one measured round with no warmup. The six NVFP4 canaries passed, including stream/non-stream parity.

| Case | Format | Accepted/round | Tokens/round | ms/round | Decode tok/s | Prefill ms | Output tokens | Finish |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `django__django-11099` | BF16 | 3.500000 | 4.416667 | 40.744918 | 108.397976 | 30860.406503 | 54 | tool_calls |
| `django__django-11099` | NVFP4 | 3.500000 | 4.416667 | 41.620921 | 106.116505 | 31271.692470 | 54 | tool_calls |
| `pydata__xarray-4687` | BF16 | 5.000000 | 5.916667 | 43.538612 | 135.894701 | 49902.300486 | 72 | tool_calls |
| `pydata__xarray-4687` | NVFP4 | 4.904762 | 5.857143 | 44.530480 | 131.531098 | 50903.491379 | 124 | tool_calls |
| `pallets__flask-5014` | BF16 | 3.865672 | 4.850746 | 45.398905 | 106.847209 | 84042.035401 | 326 | tool_calls |
| `pallets__flask-5014` | NVFP4 | 3.666667 | 4.625000 | 47.322922 | 97.732764 | 86774.111416 | 112 | tool_calls |
| `psf__requests-1142` | BF16 | 3.793103 | 4.775862 | 53.355190 | 89.510731 | 189540.025881 | 278 | tool_calls |
| `psf__requests-1142` | NVFP4 | 4.055556 | 5.037037 | 58.043792 | 86.779945 | 201890.189978 | 273 | tool_calls |

NVFP4 increased round time on all four cases and reduced the geometric mean of the four decode-rate ratios to 0.95742. The 55,232-token case gained accepted drafts per round but spent 8.79% more time per round. Output lengths and actions can differ between the formats.

The historical BF16 run archived timings and finish reasons. A BF16 rerun captured outputs and reproduced all four historical token counts and acceptance histograms. Ignoring request-specific tool-call IDs, three of four function names and argument payloads agreed.

| Case | Observed next action |
|---|---|
| Django | Identical content and shell call to rerun the existing verification script. Both reasoning fields were empty. |
| xarray | Both looked up `apply_ufunc` with the same shell command. NVFP4 added reasoning about `duck_array_ops.where` and tracing `keep_attrs`. |
| Flask | BF16 proposed reordering the empty-name and dot checks in `blueprints.py` so `None` raises an explicit ValueError. NVFP4 accepted the observed TypeError and requested removal of six temporary test scripts. Only BF16 proposed another source edit on this turn. |
| Requests | Identical editor payload adding `data != []` to the `is_stream` condition in `prepare_body`. The explanations differed in wording. |

These samples cover one generated assistant turn per frozen prompt. The benchmark did not execute the proposed tool calls or grade the completed SWE-bench tasks.

| Format | Reserve MiB | Startup max context | Free bytes at readiness |
|---|---:|---:|---:|
| bf16 | 192 | 61,314 | 180,224,000 |
| nvfp4 | 192 | 218,005 | 180,224,000 |
| nvfp4 | 512 | 181,596 | 515,768,320 |

Run records: `20261128T080626.729473Z-bench-run-264397de.json` (BF16 baseline), `20261128T135144.330345Z-bench-run-86c79d64.json` (NVFP4 with generated outputs), and `20261128T135752.263684Z-bench-run-b7471201.json` (BF16 output capture).

### Django Four-Format Matrix, Recent-1,024 BF16 Hybrid & MoE Routing Causality

Archives: `.runs/20261128T141000Z-django-full-kv-forensics.md` and `.runs/20261128T141000Z-django-full-kv-forensics.json`.

**Four-format comparison on `django__django-11099` (exact sliding boundary `key > pos - 1024` for recent-1,024 BF16):**

| Region | Full KV format | Mean KL | Median KL | P95 KL | Max KL | Top-1 |
|---|---|---:|---:|---:|---:|---:|
| Prompt tail (`10,561–10,816`) | BF16 | `0` | `0` | `0` | `0` | 256/256 |
| Prompt tail (`10,561–10,816`) | Dynamic FP8 E4M3 | `0.583865` | `0.001458` | `3.6083` | `10.936` | 209/256 |
| Prompt tail (`10,561–10,816`) | NVFP4 | `0.853051` | `0.002554` | `5.2829` | `13.197` | 202/256 |
| Prompt tail (`10,561–10,816`) | NVFP4 + recent-1,024 BF16 | `0.840652` | `0.002910` | `5.0365` | `14.310` | 201/256 |
| Continuation (`10,816–10,870`) | BF16 (chunk-8 replay) | `0.000062` | `8.66e-11` | `0.000192` | `0.002305` | 55/55 |
| Continuation (`10,816–10,870`) | Dynamic FP8 E4M3 | `0.001167` | `1.88e-10` | `0.004660` | `0.028962` | 55/55 |
| Continuation (`10,816–10,870`) | **NVFP4** | **`0.001332`** | **`2.69e-10`** | **`0.011007`** | **`0.022115`** | **55/55** |
| Continuation (`10,816–10,870`) | NVFP4 + recent-1,024 BF16 | `0.003562` | `6.79e-10` | `0.007884` | `0.149311` | 55/55 |

- **Recent-1,024 BF16 rejected**: Keeping the most recent 1,024 Full-KV tokens in BF16 reduced prompt-tail mean KL by only **1.45%** (losing 1 Top-1 match) and slightly worsened continuation mean KL (`0.00356` vs `0.00133`). Target already has 40 BF16 SWA layers covering the recent 1,024 window, so pure NVFP4 Full KV is strictly simpler and cleaner.
- **Spike locations**: All 10 worst prompt-tail spikes occurred inside the final `tool` observation (editor status text, paths, line numbers, validator strings). On the largest spike (`pos 10,602`, ``running `cat -n` `` predicting `"n"` after `" -"`), BF16 was high-entropy (`3.97` nats, predicting `\` at `0.303`) whereas NVFP4 assigned `0.9999` to the actual token `"n"`. On the assistant continuation, all 55 Top-1 predictions matched and max KL was only `0.0221`.
- **MoE routing causality (confirmed)**:
  - Spike positions (`KL > 1.0`, 50 rows) had **30.15%** top-8 expert replacement rate (`74.88%` of visits changed expert set) vs **17.34%** on low-KL positions (`KL < 0.01`, 139 rows).
  - Under the **same NVFP4 prefill**, freezing BF16 MoE expert IDs on the 256 evaluated rows slashed mean KL from `0.8531` to **`0.2288` (−73.18%)** and median KL by **11×** (`0.00255 → 0.00023`, Top-1 `202 → 225`); freezing both IDs and weights reduced mean KL to **`0.1628` (−80.92%, Top-1 `232/256`)**. This confirms that discrete 128-expert top-8 MoE routing flips on high-entropy tool-observation tokens—not NVFP4 accuracy breakdown—drive the prompt-tail KL spikes.
