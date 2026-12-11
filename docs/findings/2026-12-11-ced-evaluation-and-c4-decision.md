# CED (`1M` & `C4 × 128K`) Evaluation and Decision to Keep `main`

## Decision

We evaluated a full parallel implementation of **Inkling-2-Mini-CED** (`ISEEKYAN/Inkling-2-Mini-CED-EXL3-3.3bpw`, 36-visit `4×1024` NVFP4 Compact Cold + 48-visit `8×1536` FP8 Hot) on one RTX 5080 16 GB across both **single-slot `512K–1M`** zero-offload serving and **C1-isolated `C4 × 128K`** concurrency with a 4 GiB pinned host RAM prefix cache.

**Outcome: keep `main` (`C1/C2` up to `265K / 2×120.7K` + 4 GiB Host Prefix Cache) as the primary serving branch, and do not merge `ced`.**

Three measured findings drive this decision:

1. **Quality cost is inherent to the CED checkpoint even with dense Cold attention.** Across an 8.19-hour matched three-way evaluation (`4K–1M`), `ced_dense` trails `main` on `agent48` (`95.8%` vs `100.0%`, 2/48 thinking-budget runaways at `15K–18K`), `MRCR >34K` non-empty exact retrieval (`35.3%` vs `55.6%`, and `18.8%` vs `58.6%` at `32K`), and `RULER` `64K/128K` (`56.7% / 53.3%` vs `70.0% / 70.0%`). Adding `0x6f` hybrid sparse Cold further degrades `MRCR >34K` (`11.1%` non-empty exact hits).
2. **`main` is 26%–65% faster at decode inside `≤224K`.** Without CED's absorbed-MLA projections and Cold/Hot dual path, `main` sustains `485.9 tok/s` on `agent48` vs `371.7–386.9 tok/s` for `ced_dense`, `383.5` vs `267.7 tok/s` on `LongBench-v2`, and `346–356` vs `209–239 tok/s` on `RULER/MRCR`.
3. **`C4` concurrency does not multiply aggregate throughput on a 128-expert top-8 MoE under `W=8` speculation.** Single-slot `C1` (`T=8`) already harvests batch-8 weight reuse (`535.7 tok/s` short, `4.17 GB` MoE weight reads / `5.61 ms` per round). Scaling to `C4, W=8` (`T=32` across 4 independent requests) fans out across nearly all 128 experts (`~14–16 GB` across 48 visits; `nsys` measured `GroupedMoeMma = 12.71 ms/round` at ~85% of the 960 GB/s DRAM roofline, `27.9 ms/round` short GPU time) plus `4×` independent KV attention reads. As a result, `ced` `C4` aggregate decode on real coding agents (**`452.05 tok/s`**, `113.0 tok/s/slot`) stays below `main` `C1` (**`485.9 tok/s`**), while `main` already covers anti-head-of-line-blocking personal serving with `C2` (`2 × 120.7K`) and `10–40 ms` pinned Host RAM prefix cache restores.

The `ced` implementation remains viable strictly for workloads that genuinely require **zero-offload `512K–1M` context** or **4 × 128K simultaneously resident slots** on a single 16 GB GPU.

---

## Part 1: Matched Quality & Throughput Evaluation (`main` vs `ced_dense` vs `ced_hybrid`)

### Protocol and configurations

Three-way HTTP evaluation on one RTX 5080 16 GB (`sm_120a`, driver `580.105.08`, CUDA 13.0) completed all 22 phases in **8.19 hours** with zero request errors. Every request used greedy decoding (`temperature=0`, `seed=42`), CUDA graphs, width-8 FP8 DFlash 2 speculation, 2,048-token prefill chunks, and a 512 MiB VRAM reserve.

| Config | Commit | Checkpoint | Flags | Measured `max_context` |
| --- | --- | --- | --- | ---: |
| `main` | `6b8abcf` | `Maxrio/Inkling-2-Mini-exl3` (`3.3bpw`) | `--max-concurrent 1 --host-cache-mib 0` | 265,088 |
| `ced_dense` | `fcdb01e` (archived branch) | `ISEEKYAN/Inkling-2-Mini-CED-EXL3-3.3bpw` | `--sparse-cold-mode dense` (A2 Temp, full-history cap 691,151) | 1,136,753 |
| `ced_hybrid` | `fcdb01e` (archived branch) | `ISEEKYAN/Inkling-2-Mini-CED-EXL3-3.3bpw` | `--sparse-cold-mode hybrid` (`0x6f` > 32,768 Cold rows, cap 682,043) | 1,111,142 |

Hybrid sparse Cold (`0x6f`, `K = 16,384`) activates only above `32,768` Cold rows (`~34,816` prompt tokens); slices at or below `32K` are mathematically identical between `ced_dense` and `ced_hybrid` (marked `*`).

### Quality matrix

| Suite | Slice | `main` | `ced_dense` | `ced_hybrid` (`0x6f`) | Δ `ced_hybrid − main` | Δ `hybrid − dense` |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `agent48` | valid `tool_calls` (48) | 100.0% (48) | 95.8% (48) | 95.8% (48) | −4.2 pp | +0.0 pp |
| `ifeval` | prompt-strict (250) | 83.2% (250) | 84.8% (250)\* | 84.8% (250) | +1.6 pp | +0.0 pp |
| `humaneval_plus` | pass@1 (164) | 91.5% (164) | 90.2% (164)\* | 90.2% (164) | −1.2 pp | +0.0 pp |
| `math500` | accuracy (200) | 88.5% (200) | 87.0% (200)\* | 87.0% (200) | −1.5 pp | +0.0 pp |
| `ruler_mid` | 4K (5 tasks) | 72.7% (30) | 66.0% (30)\* | 66.0% (30) | −6.7 pp | +0.0 pp |
| `ruler_mid` | 32K (5 tasks) | 73.3% (30) | 72.7% (30)\* | 72.7% (30) | −0.7 pp | +0.0 pp |
| `ruler_mid` | 64K (5 tasks) | 70.0% (30) | 56.7% (30) | 64.7% (30) | −5.3 pp | +8.0 pp |
| `ruler_mid` | 128K (5 tasks) | 70.0% (30) | 53.3% (30) | 66.7% (30) | −3.3 pp | +13.3 pp |
| `ruler_mid` | 224K (5 tasks) | 70.0% (30) | 70.0% (30) | 53.3% (30) | −16.7 pp | −16.7 pp |
| `longbench_v2` | ≤32K (25) | 52.0% (25) | 60.0% (25)\* | 60.0% (25) | +8.0 pp | +0.0 pp |
| `longbench_v2` | 32K–96K (45) | 46.7% (45) | 43.2% (44) | 46.7% (45) | +0.0 pp | +3.5 pp |
| `longbench_v2` | 96K–224K (30) | 36.7% (30) | 33.3% (30) | 33.3% (30) | −3.3 pp | +0.0 pp |
| `mrcr_mid` | 32K (8) | 58.6% (8) | 18.8% (8)\* | 18.8% (8) | −39.8 pp | +0.0 pp |
| `mrcr_mid` | 64K (8) | 27.6% (8) | 6.1% (8) | 20.6% (8) | −7.0 pp | +14.5 pp |
| `mrcr_mid` | 128K (8) | 63.2% (8) | 36.9% (8) | 8.4% (8) | −54.7 pp | −28.5 pp |
| `mrcr_mid` | 224K (8) | 50.7% (8) | 50.4% (8) | 29.5% (8) | −21.2 pp | −20.9 pp |
| `ruler_ultra` | 512K (5 tasks) | — | 100.0% (5) | 80.0% (5) | — | −20.0 pp |
| `ruler_ultra` | 768K (5 tasks) | — | 48.0% (5) | 80.0% (5) | — | +32.0 pp |
| `ruler_ultra` | 1000K (5 tasks) | — | 60.0% (5) | 20.0% (5) | — | −40.0 pp |
| `mrcr_ultra` | 512K (4) | — | 27.3% (4) | 0.9% (4) | — | −26.4 pp |
| `mrcr_ultra` | 768K (4) | — | 25.0% (4) | 24.3% (4) | — | −0.7 pp |
| `mrcr_ultra` | 960K (4) | — | 3.7% (4) | 3.0% (4) | — | −0.7 pp |

### Attribution highlights

- **Short base & `LongBench-v2`**: `ced` stayed within `±1.6 pp` of `main` on `IFEval` / `HumanEval+` / `MATH-500`, and held overall parity on `LongBench-v2` (`main` `45.0%` vs `ced_hybrid` `46.0%`; matched `>34K` `main` `41.9%`, `ced_dense` `39.2%`, `ced_hybrid` `40.5%`).
- **`agent48` failure mode**: Both `ced_dense` and `ced_hybrid` failed the exact same two `15K–18K` snapshots (`pylint-dev__pylint-7277`, `pytest-dev__pytest-10081`), exhausting `max_tokens=8192` inside `reasoning_content` with empty final content (`main` completed both in `177` and `2,770` tokens). On 46/48 snapshots, `ced`'s median completion length ratio vs `main` was `1.00×` (p90 `1.85×`).
- **OpenAI MRCR (`>34K` matched slice, `n=24`)**: Cleanly separated the two error sources — `main` **47.1%** mean (`10/18 = 55.6%` non-empty exact hits), `ced_dense` **31.1%** (`6/17 = 35.3%`, −20.3 pp from 36v `4×1024` NVFP4 Cold compression), and `ced_hybrid` **19.5%** (`2/18 = 11.1%`, −24.2 pp more from `0x6f` page-mean top-512 selection).
- **Ultra-long (`512K–1M`)**: `ced_dense` scored `5/5` (`100%`) on `512K` `ruler_ultra` and `3/5` (`60%`) at `1M` at `80.0–93.7 tok/s`; `ced_hybrid` ran `2.2×–2.3×` faster (`187.6–207.8 tok/s`) but dropped to `20%` on `1M` `ruler_ultra` and `0.9%` on `512K` `mrcr_ultra`.

### Throughput ledger (`main` vs `ced`)

| Suite | `main` Prefill / Decode tok/s | `ced_dense` Prefill / Decode tok/s | `ced_hybrid` Prefill / Decode tok/s |
| --- | ---: | ---: | ---: |
| `agent48` (n=48) | 11,179 / **485.9** | 11,642 / 371.7 | 11,616 / 372.1 |
| `ifeval` (n=250) | 2,167 / **387.5** | — | 1,743 / 379.6 |
| `humaneval_plus` (n=164) | 4,920 / **520.8** | — | 3,939 / 511.7 |
| `math500` (n=200) | 3,393 / **558.0** | — | 2,728 / 509.1 |
| `ruler_mid` (n=150) | 7,657 / **346.4** | 7,489 / 209.5 | 7,710 / 286.1 |
| `longbench_v2` (n=100) | 8,674 / **383.5** | 8,724 / 267.7 | 8,913 / 315.4 |
| `mrcr_mid` (n=32) | 7,830 / **355.9** | 7,738 / 239.3 | 7,928 / 306.9 |
| `ruler_ultra` (n=15) | — | 2,701 / 80.0 | 2,703 / 187.6 |
| `mrcr_ultra` (n=12) | — | 2,817 / 93.7 | 2,818 / 207.8 |

---

## Part 2: CED `C4 × 128K` Concurrency & MoE Roofline Study

To test whether multi-slot concurrency on 16 GB VRAM could justify CED inside `≤128K` (with lossless dense Cold up to `256K`), we implemented a complete C1-isolated C4 runtime (`KvPoolArena`, `C4BatchRunner` for `B ∈ {2,3,4}` / `T = 8B ≤ 32`, interleaved `256/128`-token Cold/Hot prefill slicing, and a 4 GiB pinned host RAM `CedPrefixCache` holding 6 fixed+Hot checkpoints + 3,909 deduplicated 256-token Cold blocks = `1,000,704` cached tokens).

### Measured capacity & C1 non-regression (`--max-concurrent 4 --host-cache-mib 4096`)

- **Resident VRAM**: 4 simultaneous slots guaranteed **`133,347` prompt / `141,539` total tokens** each (`kv_arena_bytes = 3,065,905,152`, `vram_free_bytes = 448.7 MiB`, zero offload), plus solo elastic expansion to **`745,525`** tokens when idle.
- **C1 isolation (`bench --suite all` & `agent48`)**: `short` **535.73 tok/s** (`10.479 ms/round`, 0% regression vs pre-C4 `10.493 ms`), `agent48` (pure dense Cold) **11,685 tok/s** prefill / **386.88 tok/s** decode (`48/48` tool calls), `canary` **6/6 PASS**.

### C4 concurrency, interleaving & verify-width sweep

- **`c4_agent_multiturn`** (4 real SWE-bench snapshots `10.8K–55.2K`, Turn 2 cached): **4/4 prefix hits**, Turn-2 prefill **51.6–99.2 ms** (`17.4×–56.7×` speedup vs cold Turn 1), aggregate decode **452.05 tok/s** (`113.0 tok/s/slot`, `36.59 ms/round` median TPOT), 4/4 `tool_calls`.
- **`c4_interleaved`** (3 active decoding slots + 1 cold 28K prefill): decoding slots `client_itl_max_ms = 93.2 / 82.0 / 43.8 ms` (median **82.0 ms**, `p95 = 65.7 ms`).
- **Steady-state `C4 × 32K` / `C4 × 128K` verify-width sweep** (pure dense Cold, coding prompts):

| Verify width | `C4 × 32K` TPOT | `C4 × 32K` tok/rd | `C4 × 32K` aggregate | `C4 × 128K` TPOT | `C4 × 128K` tok/rd | `C4 × 128K` aggregate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `W = 4` (`T = 16`) | 29.32 ms | 2.87 | 391.8 tok/s (98.0/slot) | 42.82 ms | 2.83 | 265.4 tok/s (66.4/slot) |
| `W = 6` (`T = 24`) | 34.36 ms | 3.24 | 376.3 tok/s (94.1/slot) | 50.54 ms | 3.47 | 274.6 tok/s (68.6/slot) |
| **`W = 8` (`T = 32`)** | **37.84 ms** | **3.79** | **397.5 tok/s (99.4/slot)** | **57.20 ms** | **3.91** | **274.3 tok/s (68.6/slot)** |

### Roofline takeaway (why C4 cannot beat `main` C1/C2 on throughput)

`nsys` kernel profiling of `B=4, W=8` (`T=32`) short decode measured **27.9 ms/round** GPU time:
- `GroupedMoeMma`: **12.71 ms/round** (45.6%), reading **~14–16 GB** of activated experts across 48 visits (~85% of the 960 GB/s DRAM ceiling), compared to `4.17 GB` (`5.61 ms`) at `C1, W=8` (`T=8`). Because Inkling-2-Mini routes `top-8` of `128` experts per token, four unrelated `W=8` sequences (`256` assignments/visit) saturate almost the entire MoE weight table every round.
- `DenseMma` (`2.09 ms`), per-slot DFlash 2 drafter (`2.10 ms`), `Unembed<128, 2>` (`1.01 ms`), and per-slot attention/SConv/elementwise overhead (`~10 ms`) account for the remainder; at `C4 × 128K`, four independent dense Cold MLA scans add `+29.3 ms/round`.
- Under `W=8` speculative decoding on a sparse MoE, **queued C1 (or `C2` on `main` to prevent head-of-line blocking) delivers better mean completion time, higher aggregate throughput (`485.9` vs `452.1 tok/s`), faster host-cache turn switching (`10–40 ms`), and higher model quality.**

---

## Archive

The complete `ced` branch (`54d7e3d`, 28 commits covering `1M` resident serving, hybrid sparse Cold MLA, `C4 × 128K` concurrency, and `CedPrefixCache`) and the raw per-item JSONL traces from the 8.19-hour quality evaluation are preserved off-`main` for future reference.
