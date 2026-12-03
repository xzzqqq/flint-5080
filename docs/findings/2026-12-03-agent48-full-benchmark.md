# Full 48-case `coding_agent_48` benchmark on RTX 5080

Evaluated on `3e3ef0fe` (plus the `agent48` suite in `tools/bench_cli` and `workloads/agent48_cases.json.gz`). Hardware: one **RTX 5080 16 GB** (`sm_120a`, 84 SMs, 960 GB/s, 360 W limit), CUDA 13.0.88, driver 580.105.08.

## Configuration and protocol

- **Weights**: persistent block-128 FP8 checkpoints quantized from the `moe_attn_segmented` EXL3 3.3 bpw target and BF16 DFlash 2 drafter:
  - Target: `/home/xzq/models/flint-fp8-b128/Maxrio--Inkling-2-Mini-exl3--3.3bpw` (`1` FP8 shared unembed matrix, block K=128)
  - Drafter: `/home/xzq/models/flint-fp8-b128/incoai--Inkling-2-Mini-DFlash2` (`36` FP8 matrices, block K=128)
- **Server defaults**: NVFP4 Target Full KV, BF16 SWA and drafter KV, DFlash 2 speculative width 8, CUDA graphs, 256-token prefill chunks, zero GPU prefix snapshots, 512 MiB VRAM reserve (`vram_free_bytes = 513,671,168`), auto-allocated **`max_context = 270,080`** tokens.
- **Workload**: `--suite agent48` (`workloads/agent48_cases.json.gz`, workload SHA-256 `9765049dc3f41cc0af18e25ab7b6ac338d7f52dd2f48fa5139fb4b376a06b4f6`), 48 stratified SWE-bench Verified snapshots (Q1–Q4 × `explore`/`edit`/`debug`, 4 distinct tasks per cell), greedy (`temperature=0`), `reasoning_effort="max"`, `max_tokens=8192`, cold nonce per request (`[bench-agent48-<case-id>-r01]`), `--warmup 0 --rounds 1 --include-outputs`, over `remote_loopback` at C1.
- **Canary gate**: `./bin/bench run --suite canary --tag canary-fp8-b128` passed **6/6** on the same live server before `agent48` (`10.61–11.37 ms/round`, `370.9–538.5 tok/s`).

## Overall summary

All **48/48** requests completed cleanly with `finish_reason = tool_calls` (1 tool call per request, zero errors, zero truncations; 8/48 emitted explicit `reasoning_content`). Total wall time: **918.78 s** (15 min 19 s; `883.62 s` prefill + `32.76 s` decode + ~2.4 s HTTP/client overhead).

| Metric | Pooled / Total | Min | p10 | Median (p50) | Mean | p90 | Max |
|---|---:|---:|---:|---:|---:|---:|---:|
| Prompt tokens | 1,325,569 | 3,423 | 10,850 | 24,871 | 27,616 | 45,494 | 77,908 |
| Decode tokens (completion) | 13,285 | 37 | 52 | 97 | 277 | 625 | 3,318 |
| Prefill latency (s) | 883.62 | 1.94 | 6.30 | 16.47 | 18.41 | 30.95 | 54.81 |
| Prefill throughput (tok/s) | 1,500.2 | 1,421.5 | — | 1,506.7 | — | — | 1,766.4 |
| Decode round latency (`server_tpot_ms`) | **12.47** | 11.70 | 11.96 | **12.41** | 12.42 | 12.90 | 13.38 |
| Decode throughput (`server_decode_tok_s`) | **404.11** | 276.07 | 312.72 | **430.66** | 424.36 | 516.91 | 596.99 |
| Emitted tokens / round (`tokens_per_round`) | **5.04** | 3.42 | 3.86 | **5.34** | 5.28 | 6.55 | 7.60 |
| Accepted drafts / round (`spec_accepted_per_round`) | **4.06** | 2.44 | 2.89 | **4.43** | 4.34 | 5.57 | 6.80 |
| HTTP + host residual (`http_overhead_ms`) | — | 3.40 | 7.80 | 22.28 | 22.76 | 37.42 | 59.09 |

Following `metrics_version=2`, `server_decode_tok_s` and `tokens_per_round` count decode-generated tokens (`decode_tokens - 1`, totaling `13,237` tokens across `2,626` rounds).

## Quartile and stage breakdown

| Group | Cases | Prompt tokens | Decode tokens | Prefill s | Decode s | Pooled TPOT ms | Median TPOT ms | Pooled tok/s | Median tok/s | Pooled tok/rnd | Pooled acc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Q1** (3.4K–15.1K) | 12 | 123,071 | 1,553 | 71.61 | 3.68 | 11.90 | 11.97 | 419.16 | 452.79 | 4.99 | 4.03 |
| **Q2** (16.0K–25.0K) | 12 | 248,576 | 4,375 | 163.99 | 12.23 | 12.34 | 12.37 | 356.89 | 374.81 | 4.40 | 3.41 |
| **Q3** (24.5K–36.1K) | 12 | 352,471 | 2,850 | 235.56 | 6.59 | 12.51 | 12.52 | 430.63 | 446.06 | 5.39 | 4.41 |
| **Q4** (37.7K–77.9K) | 12 | 601,451 | 4,507 | 412.46 | 10.26 | 12.85 | 12.86 | 437.93 | 431.39 | 5.63 | 4.64 |
| **`explore`** | 16 | 415,326 | 6,931 | 277.41 | 17.38 | 12.47 | 12.52 | 397.83 | 465.60 | 4.96 | 3.97 |
| **`edit`** | 16 | 438,638 | 2,312 | 292.56 | 4.98 | 12.61 | 12.38 | **460.94** | **469.10** | **5.81** | **4.85** |
| **`debug`** | 16 | 471,605 | 4,042 | 313.66 | 10.39 | 12.42 | 12.34 | 387.36 | 383.85 | 4.81 | 3.83 |

Key observations:

1. **Flat context scaling under NVFP4 Full KV**: Linear regression of `server_tpot_ms` against prompt length across all 48 cases gives **`11.905 ms + 0.0188 ms / 1K tokens`** (`+0.188 ms` per 10K tokens, `+1.20 ms` across 64K tokens). Moving from Q1 (mean 10.3K) to Q4 (mean 50.1K, longest 77,908 tokens) increases pooled round time by only **+0.95 ms** (`11.90 → 12.85 ms/round`), while Q4 achieves **437.93 tok/s** pooled decode throughput.
2. **Stage-dependent DFlash 2 acceptance**: `edit` tasks (structured replacements and patches) reach **460.94 tok/s** pooled (`5.81 tok/rnd`, `4.85` accepted/round), peaking at **596.99 tok/s** on `scikit-learn__scikit-learn-25102` and **535.73 tok/s** at 77.9K context on `sphinx-doc__sphinx-7590`. Q2 pooled throughput (`356.89 tok/s`) is pulled down by `pytest-dev__pytest-10081`, which generated `3,318` tokens (759 rounds, `355.33 tok/s`, accounting for 25% of all decoded tokens in the run).
3. **Why 48 cases matter beyond the 4-case subset**: The 4-case `agent` subset (`565` decoded tokens) is useful for fast inner-loop checks, whereas `agent48` (`13,285` decoded tokens across `2,626` rounds) exposes heavy-tailed decode lengths (`37` to `3,318` tokens) and stage/repo acceptance spread (`276.1–597.0 tok/s`).

## DFlash 2 acceptance histogram

Summed across all `2,626` measured speculative rounds (verify width 8 = 1 anchor + 7 draft slots):

| Accepted drafts `k` | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 (full block) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Rounds | 347 | 314 | 293 | 226 | 194 | 165 | 129 | **958** |
| Share | 13.21% | 11.96% | 11.16% | 8.61% | 7.39% | 6.28% | 4.91% | **36.48%** |

Overall draft-slot acceptance rate: `10,664 / (2,626 × 7) = 58.01%` (`4.06` accepted drafts per round, with **36.48%** of rounds accepting all 7 proposals).

## Diagnostic comparison vs initial `@tier3-nvfp4-agent` baseline

The table below compares the four overlapping tasks against the initial Nov 28 NVFP4 baseline (`@tier3-nvfp4-agent`, run `20261129T102853.916063Z-bench-run-0f283cd3`, before MoE/Dense EXL3 MMA, small-BF16/SConv/Drafter fusions, conditional pipelining, and FP8 drafter/unembed). This comparison is diagnostic because the `agent48` nonce prefix adds 2 prompt tokens (`[bench-agent48-...]` vs `[bench-agent-...]`) and the FP8 run uses `max_context = 270,080` instead of `181,596`:

| Case | Baseline → Current TPOT ms | TPOT speedup | Baseline → Current tok/s | tok/s ratio | Baseline → Current prefill s | Prefill speedup |
|---|---:|---:|---:|---:|---:|---:|
| `django__django-11099` | 41.85 → 11.77 | **3.56×** | 105.5 → 450.3 | **4.27×** | 31.26 → 6.26 | **4.99×** |
| `pydata__xarray-4687` | 44.94 → 12.53 | **3.59×** | 130.3 → 527.4 | **4.05×** | 50.91 → 11.10 | **4.59×** |
| `pallets__flask-5014` | 47.39 → 12.20 | **3.88×** | 97.6 → 281.6 | **2.89×** | 86.77 → 18.17 | **4.77×** |
| `psf__requests-1142` | 58.09 → 12.94 | **4.49×** | 86.7 → 392.2 | **4.52×** | 201.64 → 37.97 | **5.31×** |

## Per-case results (all 48 requests)

| # | Quartile | Stage | Case | Prompt | Decode | Prefill s | TPOT ms | tok/s | tok/rnd | acc | Rounds | Finish |
|---:|:---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---|
| 1 | Q1 | explore | `mwaskom__seaborn-3187` | 3,423 | 92 | 1.94 | 11.97 | 506.70 | 6.07 | 5.13 | 15 | `tool_calls` |
| 2 | Q1 | explore | `mwaskom__seaborn-3069` | 3,502 | 54 | 1.98 | 12.28 | 539.46 | 6.62 | 5.75 | 8 | `tool_calls` |
| 3 | Q1 | explore | `scikit-learn__scikit-learn-14087` | 5,425 | 56 | 3.11 | 12.13 | 453.56 | 5.50 | 4.60 | 10 | `tool_calls` |
| 4 | Q1 | explore | `django__django-16950` | 12,498 | 89 | 7.23 | 11.76 | 374.02 | 4.40 | 3.45 | 20 | `tool_calls` |
| 5 | Q1 | edit | `django__django-11099` | 10,819 | 54 | 6.26 | 11.77 | 450.32 | 5.30 | 4.40 | 10 | `tool_calls` |
| 6 | Q1 | edit | `astropy__astropy-7606` | 10,863 | 71 | 6.32 | 11.93 | 489.12 | 5.83 | 4.92 | 12 | `tool_calls` |
| 7 | Q1 | edit | `matplotlib__matplotlib-24970` | 8,421 | 54 | 4.89 | 11.77 | 500.50 | 5.89 | 5.00 | 9 | `tool_calls` |
| 8 | Q1 | edit | `pytest-dev__pytest-6202` | 13,152 | 56 | 7.68 | 11.97 | 574.39 | 6.88 | 6.00 | 8 | `tool_calls` |
| 9 | Q1 | debug | `astropy__astropy-8872` | 12,726 | 517 | 7.44 | 11.70 | 397.40 | 4.65 | 3.66 | 111 | `tool_calls` |
| 10 | Q1 | debug | `scikit-learn__scikit-learn-25973` | 12,349 | 181 | 7.22 | 11.98 | 375.54 | 4.50 | 3.52 | 40 | `tool_calls` |
| 11 | Q1 | debug | `pytest-dev__pytest-10051` | 14,782 | 101 | 8.66 | 11.98 | 333.77 | 4.00 | 3.04 | 25 | `tool_calls` |
| 12 | Q1 | debug | `pylint-dev__pylint-7277` | 15,111 | 228 | 8.87 | 12.25 | 452.01 | 5.54 | 4.56 | 41 | `tool_calls` |
| 13 | Q2 | explore | `pydata__xarray-4687` | 16,939 | 120 | 11.10 | 12.53 | 527.44 | 6.61 | 5.67 | 18 | `tool_calls` |
| 14 | Q2 | explore | `pytest-dev__pytest-10081` | 17,701 | 3,318 | 11.61 | 12.30 | 355.33 | 4.37 | 3.37 | 759 | `tool_calls` |
| 15 | Q2 | explore | `psf__requests-1921` | 24,775 | 63 | 16.37 | 12.92 | 480.05 | 6.20 | 5.30 | 10 | `tool_calls` |
| 16 | Q2 | explore | `sympy__sympy-14248` | 24,549 | 129 | 16.22 | 12.58 | 376.99 | 4.74 | 3.78 | 27 | `tool_calls` |
| 17 | Q2 | edit | `pytest-dev__pytest-7324` | 18,130 | 56 | 11.89 | 12.30 | 372.63 | 4.58 | 3.67 | 12 | `tool_calls` |
| 18 | Q2 | edit | `matplotlib__matplotlib-25332` | 19,775 | 75 | 13.04 | 12.25 | 402.57 | 4.93 | 4.00 | 15 | `tool_calls` |
| 19 | Q2 | edit | `pydata__xarray-7233` | 19,498 | 55 | 12.87 | 12.34 | 437.57 | 5.40 | 4.50 | 10 | `tool_calls` |
| 20 | Q2 | edit | `sphinx-doc__sphinx-9320` | 15,983 | 54 | 10.48 | 12.11 | 312.56 | 3.79 | 2.86 | 14 | `tool_calls` |
| 21 | Q2 | debug | `matplotlib__matplotlib-24627` | 23,442 | 184 | 15.53 | 12.46 | 305.88 | 3.81 | 2.83 | 48 | `tool_calls` |
| 22 | Q2 | debug | `psf__requests-6028` | 23,648 | 129 | 15.68 | 12.60 | 298.71 | 3.76 | 2.79 | 34 | `tool_calls` |
| 23 | Q2 | debug | `django__django-14017` | 24,966 | 129 | 16.56 | 12.40 | 312.78 | 3.88 | 2.91 | 33 | `tool_calls` |
| 24 | Q2 | debug | `pydata__xarray-6992` | 19,170 | 63 | 12.65 | 12.30 | 458.23 | 5.64 | 4.73 | 11 | `tool_calls` |
| 25 | Q3 | explore | `pylint-dev__pylint-6528` | 29,680 | 112 | 19.80 | 12.51 | 422.51 | 5.29 | 4.33 | 21 | `tool_calls` |
| 26 | Q3 | explore | `pydata__xarray-3677` | 35,564 | 699 | 23.89 | 12.73 | 512.39 | 6.52 | 5.53 | 107 | `tool_calls` |
| 27 | Q3 | explore | `scikit-learn__scikit-learn-14629` | 25,675 | 121 | 17.11 | 12.42 | 386.59 | 4.80 | 3.84 | 25 | `tool_calls` |
| 28 | Q3 | explore | `psf__requests-1724` | 24,546 | 255 | 16.30 | 12.54 | 494.04 | 6.20 | 5.22 | 41 | `tool_calls` |
| 29 | Q3 | edit | `scikit-learn__scikit-learn-25102` | 29,855 | 39 | 19.97 | 12.73 | 596.99 | 7.60 | 6.80 | 5 | `tool_calls` |
| 30 | Q3 | edit | `sympy__sympy-12096` | 26,972 | 593 | 17.98 | 12.70 | 475.59 | 6.04 | 5.05 | 98 | `tool_calls` |
| 31 | Q3 | edit | `sphinx-doc__sphinx-8593` | 34,072 | 37 | 22.88 | 12.81 | 468.36 | 6.00 | 5.17 | 6 | `tool_calls` |
| 32 | Q3 | edit | `pydata__xarray-7393` | 29,317 | 37 | 19.59 | 12.77 | 469.83 | 6.00 | 5.17 | 6 | `tool_calls` |
| 33 | Q3 | debug | `pallets__flask-5014` | 27,322 | 135 | 18.17 | 12.20 | 281.63 | 3.44 | 2.46 | 39 | `tool_calls` |
| 34 | Q3 | debug | `django__django-14311` | 27,485 | 559 | 18.30 | 12.31 | 423.75 | 5.21 | 4.22 | 107 | `tool_calls` |
| 35 | Q3 | debug | `sympy__sympy-15875` | 36,110 | 189 | 24.31 | 12.38 | 276.07 | 3.42 | 2.44 | 55 | `tool_calls` |
| 36 | Q3 | debug | `astropy__astropy-7166` | 25,873 | 74 | 17.25 | 12.08 | 355.44 | 4.29 | 3.35 | 17 | `tool_calls` |
| 37 | Q4 | explore | `sympy__sympy-13091` | 42,019 | 68 | 28.50 | 12.75 | 477.65 | 6.09 | 5.18 | 11 | `tool_calls` |
| 38 | Q4 | explore | `sphinx-doc__sphinx-11445` | 42,112 | 1,072 | 28.49 | 12.82 | 500.32 | 6.41 | 5.42 | 167 | `tool_calls` |
| 39 | Q4 | explore | `pylint-dev__pylint-4551` | 37,675 | 118 | 25.42 | 12.40 | 377.28 | 4.68 | 3.72 | 25 | `tool_calls` |
| 40 | Q4 | explore | `astropy__astropy-13977` | 69,243 | 565 | 48.33 | 12.90 | 336.24 | 4.34 | 3.35 | 130 | `tool_calls` |
| 41 | Q4 | edit | `sphinx-doc__sphinx-7590` | 77,908 | 44 | 54.81 | 13.38 | 535.73 | 7.17 | 6.33 | 6 | `tool_calls` |
| 42 | Q4 | edit | `django__django-11138` | 39,970 | 961 | 27.05 | 12.85 | 485.02 | 6.23 | 5.24 | 154 | `tool_calls` |
| 43 | Q4 | edit | `sympy__sympy-13551` | 42,518 | 48 | 28.81 | 12.44 | 343.47 | 4.27 | 3.36 | 11 | `tool_calls` |
| 44 | Q4 | edit | `matplotlib__matplotlib-23299` | 41,385 | 78 | 28.04 | 12.42 | 326.36 | 4.05 | 3.11 | 19 | `tool_calls` |
| 45 | Q4 | debug | `psf__requests-1142` | 55,234 | 275 | 37.97 | 12.94 | 392.15 | 5.07 | 4.09 | 54 | `tool_calls` |
| 46 | Q4 | debug | `pylint-dev__pylint-4970` | 48,133 | 1,119 | 32.86 | 12.91 | 444.20 | 5.73 | 4.74 | 195 | `tool_calls` |
| 47 | Q4 | debug | `astropy__astropy-14096` | 44,363 | 71 | 30.13 | 12.86 | 418.58 | 5.38 | 4.46 | 13 | `tool_calls` |
| 48 | Q4 | debug | `sphinx-doc__sphinx-7748` | 60,891 | 88 | 42.06 | 12.91 | 481.54 | 6.21 | 5.29 | 14 | `tool_calls` |

## Run ledger

| Step | Tag | Run ID (under `.runs/`) |
|---|---|---|
| FP8 drafter quantization (block-128) | — | `20261203T044336.814847Z-weights-quantize-e023404f` |
| FP8 target unembed quantization (block-128) | — | `20261203T044342.845917Z-weights-quantize-589d5d2d` |
| Server launch (`max_context=270,080`) | — | `20261203T044412.169619Z-dev-serve-729b5d1e` |
| Canary gate (6/6 PASS) | `@canary-fp8-b128` | `20261203T044428.123062Z-bench-run-8a0a7c10` |
| Full `agent48` run (`--include-outputs`) | `@agent48-fp8-b128` | `20261203T045954.836530Z-bench-run-cdf52ac2` |
