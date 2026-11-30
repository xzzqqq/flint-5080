# Decode Profiling Baseline & Optimization Roadmap (RTX 5080)

**Date**: 2026-11-30  
**Base revision**: `843591ba9ac828fbb78637fb57613adbdbae456b` (`main`, post NVFP4 Full Attention optimization)  
**Hardware**: One NVIDIA GeForce RTX 5080 (GB203, `sm_120a`, 84 SMs, 16,303 MiB GDDR7 @ 960 GB/s, driver `580.105.08`, max clocks 3,090 / 15,001 MHz, 360 W limit)  
**Software**: CUDA 13.0.88, CMake 3.22.1, Ninja 1.10.1, Rust 1.99.1  
**Configuration**: Inkling 2 Mini EXL3 3.3 bpw (`Maxrio/Inkling-2-Mini-exl3`) + DFlash 2 (`verify_len=8`), NVFP4 Full KV (`BLOCK_T=64` block-major), BF16 SWA KV, 450 MiB scratch, 512 MiB reserve (`kv_seq_len=173,568` in Forge), CUDA Graphs enabled.

---

## 1. Executive Summary & Overall SOL Gap

在完成 NVFP4 Full Attention `sm_120a` Tensor Core 优化后（[2026-11-30-nvfp4-full-attention-opt.md](2026-11-30-nvfp4-full-attention-opt.md)），长 context Full Attention 已不再是 decode 的主要瓶颈（55K 8 visits 仅 `0.77 ms`，~69% SOL）。本轮 profiling 对当前 `HEAD` 的完整 decode 阶段进行了短/长 context（`L=27` 与 `L=55,232`）和 AR `T=1` 对照实测。

按 960 GB/s GDDR7 逻辑带宽下限核算（见 [model.md](../model.md) §3：`short_math` 首轮 48 visits 去重后命中 717 even + 700 odd = 1,417 unique experts = `4.602 GB`；Target shared `2.099 GB`；Draft `1.664 GB`；Commit / `StoreContextKv` `0.090 GB`）：

| Mode & Context (`short_math`, step 1) | `forge run` Steady-State Median (50 iters) | `nsys` Wall (`GPU` / `Gap`, Kernel Instances) | Logical Traffic (960 GB/s Floor) | Current SOL | Gap to 70% SOL Target |
|---|---:|---:|---:|---:|---|
| **DFlash 2 Merged (`T=8`, `L=27`)** | **35.673 ms/rnd** (`round 35.379` + `commit 0.289`) | 35.794 ms (`34.226` / `1.567`, 4,360) | `8.462 GB` (**8.814 ms**) | **24.7%** | Target **≤ 12.6 ms**（需压缩 ~23.1 ms） |
| **DFlash 2 Verify-Only (`T=8`, `L=27`)** | **33.385 ms** (`verify 33.079` + `commit 0.289`) | 33.417 ms (`31.903` / `1.513`, 4,223) | `6.798 GB` (**7.081 ms**) | **21.2%** | — |
| **DFlash 2 Merged (`T=8`, `L=55,232`)** | **39.999 ms/rnd** (`round 39.704` + `commit 0.284`) | 40.312 ms (`38.422` / `1.889`, 4,359) | `~9.174 GB`\* (**~9.556 ms**) | **~23.9%** | Target **≤ 13.7 ms**（需压缩 ~26.3 ms） |
| **AR (`T=1`, `L=27`)** | **12.548 ms/tok** | 13.023 ms (`11.790` / `1.234`, 2,949) | `3.353 GB` (**3.492 ms**) | **27.8%** | — |
| **AR (`T=1`, `L=55,232`)** | **14.199 ms/tok** | — | `4.024 GB` (**4.192 ms**) | **29.5%** | — |

*\*注：tiled `L=55,232` 下 `GroupedGemmSmall<4>` 比 `L=27` 高 `1.626 ms`（`18.949` vs `17.323 ms`），原因是不同 prompt token 路由命中了更多 unique experts（该轮 `accepted=7` vs `L=27` 的 `accepted=4`），而非 KV 长度导致。真正的 context-dependent 增量全部来自 Attention KV：Target SWA `+1.319 ms`、Target Full NVFP4 `+0.706 ms`、Draft SWA `+0.389 ms`。*

**核心结论**：当前 decode 距离 [benchmark.md](../benchmark.md) 的 **≥ 70% SOL** 目标仍有 **~2.9×** 空间。时间高度集中在三个方向：

1. **EXL3 dequant + matmul + WHT**（MoE `GroupedGemmSmall<4>` + Attention `DenseMatmul<12,8>` + `Wht`）：占 `L=55K` GPU 时间的 **64.5%**（`24.75 ms` vs `5.77 ms` floor）。
2. **明确的结构性浪费与 legacy SIMT Attention**：`rel_logits_proj` 1,152 次碎 cuBLAS launch（`1.13 ms` GPU + `~0.4 ms` gap）与 45 层 BF16 SWA SIMT `Flash`（`1.99 ms` vs `0.22 ms` floor，仅 ~11% SOL）。
3. **长尾小算子 + Graph scheduling gap**：`BlockResidual`、`SConv`、`Norm`、Small BF16 GEMMs、`Route`、`GroupTokens` 合计 `~6.7 ms` GPU + `1.57–1.89 ms` inter-kernel gap（4,360 次 launches）。

---

## 2. Decode Round Pipeline Architecture

参考 `engine/src/model/spec_round.cpp`、`dflash2_forward.cpp`、`inkling2_forward.cpp` 与 `submodules.cpp`，每轮 DFlash 2 decode 由 5 个逻辑阶段构成：

1. **Draft（CUDA Graph 内）**：`Embed` 8 行（1 anchor + 7 mask tokens）→ 5 层 BF16 Decoder（每层含 `Norm`、intra-block `GroupedConv`、Q/K/V/O、`Rope`、`WriteKv`、SWA `Flash<Mode::Draft>` `window=2056`、Dense SwiGLU MLP）→ 共享 `unembed` (`7 × 200,058`) + rank-256 `projection` → `TopTiles` (top-16) + `Edges` + `Walk` 产出 7 个 draft tokens。
2. **Prepare + SWA Backup（CUDA Graph 内）**：`PrepareIds` 组装 `T=8` verify input IDs；`SwapSlots` 备份 target 40 层 SWA KV 将被覆写的 8 个 slots。
3. **Target Verify（CUDA Graph 内，48 logical visits，`T=8`）**：
   - **Loop / Residual / MessageGate / SConv**：`BlockResidual` 聚合 carry blocks；Pass 1/2（visits `18..41`，共 24 visits）经 `Merge` + `BlockResidual<4>` + 4 路 `MessageGate`（`Prep` + `down` + `forget` + `gain` + `Mix`）注入 cross-pass message；随后 `Norm` 与 sublayer `SConv`。
   - **Attention（40 SWA BF16 + 8 Full NVFP4）**：5 路 6.0b EXL3 线性投影（`q_proj`, `k_proj`, `v_proj`, `o_gate_proj`, `o_proj`，各含前后 `Wht`）+ 辅助 BF16 投影（`wr_du`, `rel_logits_proj`, `attn_sink_proj` 及 Full 层 `k/v_weight_proj`）+ `Clip` / `SConv` + Attention kernel（SWA 走 SIMT `Flash<Mode::Target>`，Full 走 `Nvfp4DecodeMma` + `CombineNvfp4`）。
   - **Sparse MoE（48 visits，128 experts top-8）**：Router BF16→FP32 GEMM + `Route` + `GroupTokens` + `Wht` + 2 次 EXL3 `GroupedGemmSmall<4>`（`gate_up` & `down`，3.0b/3.5b）+ `Swiglu` + `Accum`。
   - **LM Head**：`output_query` `BlockResidual` + `final_norm` + `unembed` (`8 × 200,058`) + `Head` / `ReduceHead` softcap argmax。
4. **Accept / Sample（CUDA Graph 内）**：GPU 端 `Greedy`（或 stochastic rejection sampling）决定 `accepted_draft_count` 与输出 tokens。
5. **Commit + Context KV Rebuild（Graph 外，`commit_and_store_ms`）**：`SwapSlots` 恢复被拒 SWA slots、`Commit` sconv trace、`StoreContextKv`（`fc` + `Norm` + 5 层 `k/v_proj` + `Rope` + `WriteKv`）将本轮 accepted 的 target 4-way taps 写入 drafter KV。

---

## 3. Complete Stage & Kernel Attribution (`nsys`, 0.000 ms Residual)

通过对比同一 prefix 下的 `merged`（Draft + Verify + Commit）与 `fixed_proposal`（Verify + Commit）两份 `nsys` capture，将全部 4,360 个 kernel instances 划分为互斥分组（`SUM - total_gpu_kernel_ms = 0.00000 ms`）：

### 3.1 DFlash 2 (`T=8`) 分阶段实测与 SOL 对照

| Stage / Sub-stage | Instances (`L=27`) | `L=27` Time | `L=55,232` Time | `L=55K` % Wall | 960 GB/s Floor (`27` / `55K`) | SOL (`27` / `55K`) |
|---|---:|---:|---:|---:|---:|---:|
| **Draft — 5-layer BF16 GEMMs + ops** | ~95 | `1.123 ms` | `1.133 ms` | 2.8% | `0.771 ms` | **68.7%** / **68.0%** |
| **Draft — 5× SWA Attention (BF16)** | 10 | `0.034 ms` | **`0.423 ms`** | 1.0% | `0.001` / `0.044 ms` | — / **10.4%** |
| **Draft — Unembed (`7×V`) + Selector** | 7 | `1.129 ms` | `1.130 ms` | 2.8% | `0.962 ms` | **85.2%** / **85.1%** |
| *Draft GPU Subtotal* | *~112* | *`2.287 ms`* | *`2.686 ms`* | *6.7%* | *`1.734` / `1.777 ms`* | *75.8% / 66.2%* |
| **Target MoE — `GroupedGemmSmall<4>` (EXL3)** | 96 | **`17.323 ms`** | **`18.949 ms`** | **47.0%** | `4.794 ms`\* | **27.7%**\* |
| **Target MoE — Router + Group + SwiGLU + Accum** | 240 | `1.113 ms` | `1.118 ms` | 2.8% | `0.030 ms` | **2.7%** |
| **Target EXL3 `Wht` (Attn 480 + MoE 192)** | 672 | **`1.086 ms`** | **`1.102 ms`** | 2.7% | — (activation) | — |
| **Target Attn — `DenseMatmul<12,8>` (EXL3 6b)** | 240 | **`4.631 ms`** | **`4.698 ms`** | **11.7%** | `0.975 ms` | **21.1%** / **20.8%** |
| **Target Attn — 40× SWA `Flash` (BF16)** | 80 | `0.252 ms` | **`1.571 ms`** | **3.9%** | `0.006` / `0.175 ms` | — / **11.1%** |
| **Target Attn — 8× Full `Nvfp4DecodeMma` + Combine + Cache** | 24 | `0.061 ms` | `0.767 ms` | 1.9% | `0.000` / `0.530 ms` | — / **69.1%** |
| **Target Attn — `rel_logits_proj` GEMM** | **1,152** | **`1.130 ms`** | **`1.133 ms`** | **2.8%** | `0.0016 ms` | **0.14%** |
| **Target Attn — `Clip` + SWA `Cache` + `Gate`** | 232 | `0.276 ms` | `0.280 ms` | 0.7% | ~`0.00 ms` | — |
| **Target Loop — `BlockResidual` (`<1>`, `<4>`, `<3>`)** | 120 | **`1.364 ms`** | **`1.399 ms`** | **3.5%** | ~`0.003 ms` | — |
| **Target Loop — `SConv` (`kv+attn+mlp`)** | 192 | `0.688 ms` | `0.689 ms` | 1.7% | ~`0.002 ms` | — |
| **Target Loop — `Norm` (203) + `Add` / `Cast`** | 347 | `0.611 ms` | `0.616 ms` | 1.5% | ~`0.001 ms` | — |
| **Target Loop — `MessageGate` (FG-GEMM + Prep/Merge/Mix)** | 408 | `0.625 ms` | `0.630 ms` | 1.6% | `0.059 ms` | **9.4%** |
| **Small BF16 GEMMs (`wr_du`/sink/dyn/`msg_down` + `CtxKV`)** | 363 | **`1.696 ms`** | **`1.702 ms`** | **4.2%** | `0.244 ms` | **14.3%** |
| **Target LM Head (`8×V` unembed + `Head` argmax)** | 3 | `1.043 ms` | `1.042 ms` | 2.6% | `0.960 ms` | **92.1%** |
| **Commit / Rollback / Accept non-GEMM** | 19 | `0.042 ms` | `0.040 ms` | 0.1% | — | — |
| **Total GPU Kernel Time** | **4,360** | **`34.226 ms`** | **`38.422 ms`** | **95.3%** | — | — |
| **CUDA Graph / Launch Scheduling Gap** | — | **`1.567 ms`** | **`1.889 ms`** | **4.7%** | `0 ms` | — |
| **`nsys` Total Wall Time** | **4,360** | **35.794 ms** | **40.312 ms** | **100%** | **8.814 / ~9.556 ms** | **24.6% / ~23.7%** |

*注：`Small BF16 GEMMs` 中包含 Graph 外的 `StoreContextKv`（11 次 GEMM，`89.7 MB`，`commit_and_store_ms` 总计 `0.284–0.328 ms`，其中非 GEMM 约 `0.04 ms`），其余 `~1.41 ms` 属于 Verify 内部的 `wr_du` (48) + `attn_sink` (48) + `k/v_weight_proj` (16) + `msg_down` (96) + `splitKreduce` (144)。*

### 3.2 AR (`T=1`, `L=27`) 关键算子对照

对照 `T=1`（`nsys` `wall=13.023 ms`, `gpu=11.790 ms`, `gap=1.234 ms`, 2,949 instances）可以直观区分 bandwidth-bound 与 compute/launch-bound：

| Component | AR `T=1` (`L=27`) | DFlash 2 `T=8` (`L=27`) | Ratio (`T=8 / T=1`) | Diagnosis |
|---|---:|---:|---:|---|
| EXL3 MoE (`IndexedGemv` vs `GroupedGemmSmall<4>`) | `2.982 ms` (43.6% SOL, 384 exp) | `17.323 ms` (27.7% SOL, 1,417 exp) | `5.81×` (vs `3.69×` bytes) | `T=8` 每 GB 反而比 `T=1` 慢 **1.58×**（SIMT compute + 4-split + empty CTAs） |
| EXL3 Attn Dense (`DenseMatmul<12,1>` vs `<12,8>`) | `2.148 ms` (45.4% SOL, 0.937 GB) | `4.631 ms` (21.1% SOL, 0.937 GB) | **`2.16×`** (vs **`1.00×`** bytes!) | 读**完全相同的权重**耗时翻倍，直接证明 `T=8` 已撞 SIMT / smem 墙 |
| EXL3 `Wht` (672 launches) | `0.894 ms` | `1.086 ms` | `1.21×` | 主要受 672 次 launch 与低并发拖累 |
| `rel_logits_proj` (`32x32_32x1_nn_align8`) | `0.155 ms` (144 calls) | `1.130 ms` (1,152 calls) | **`7.29×`** | `RunParityRowMatmul` 按 `m=8` 切碎 `m=24×T` |
| `BlockResidual` (120 calls) | `1.202 ms` | `1.364 ms` | `1.13×` | `gridDim.x = T`（1 或 8 CTAs on 84 SMs），严重欠载 |
| `SConv` (192 calls) | `0.268 ms` | `0.688 ms` | `2.57×` | `Conv<true>` 按 `t=0..7` 串行循环 + 写 trace |
| `Route` (48 calls) | `0.413 ms` | `0.427 ms` | `1.03×` | O(128²) 双层循环，单 CTA latency-bound |

---

## 4. Root-Cause Analysis of Key Bottlenecks

### 4.1 P0: EXL3 MoE & Dense Attention (`24.75 ms`, 64.5% of GPU Time)

在 `engine/src/ops/exl3_linear.cu` 中：

- **SIMT FP32 瓶颈**：`ExpandTile` 在 shared memory (`weight[16][17]` FP32) 中逐 tile 解包 trellis（`__dp4a` + `__float2half_rn` + `__half2float`），随后 `DotTiles<K2, TM>` 使用 **标量 FP32 `fmaf`** 循环乘加。对于 `T=8`，算术强度升至 `8×`，RTX 5080 FP32 SIMT 与 shared memory read bandwidth 迅速饱和，导致 `DenseMatmul<12,8>` 仅 21.1% SOL、`GroupedGemmSmall<4>` 仅 27.7% SOL。
- **MoE 调度与 Split-K 失衡**：`GroupedGemmSmall<4>` 在 `T=8` 时发射固定 grid `(n/64, max_tiles=64, splits=4)`；实测每层平均仅 ~29.5 个 unique experts，导致 **> 50% 的 CTAs 立即 early-exit**；同时 `splits=4`（远小于 `IndexedGemv` 的 12）使小 N 投影并行度不足，且 `rows <= 4` 与 `rows <= 8` 分支共享同一低并发结构。
- **672 次独立 `Wht` kernel**：每轮 48 visits × (5 Dense + 2 MoE) × 2（in/out）= 672 次 `Wht` launch，占 `1.10 ms` GPU 时间及可观的 graph scheduling bubble，且引入额外的 FP32 `rotated` / `projected` global memory 往返。

### 4.2 P1: Structural Waste & Legacy SIMT SWA Attention (`~3.5 ms`)

- **`rel_logits_proj` 1,152 次碎 GEMM（`1.13 ms` GPU + `~0.4 ms` gap）**：`engine/src/model/submodules.cpp:156` 在 `t <= 8` 时通过 `RunParityRowMatmul` 调用 `[t*24, 16] × [16, 1024]`（`m=192, k=16, n=1024`），被 `while (m >= 8)` 切成 **24 次 `m=8` cuBLAS 调用/visit**，48 visits 合计 **1,152 次 kernel launch**（占整轮 4,360 次 launches 的 **26.4%**！），读取仅 `1.57 MB` 权重却消耗 `1.13 ms`（0.14% SOL）。由于 `K=16` 极短，单次 batched call 或自定义 fused kernel 即可将此项压至 `< 0.05 ms` 并直接消去 1,104 次 kernel launches。
- **45 层 BF16 SWA Attention 仍跑 legacy SIMT（`1.99 ms` vs `0.22 ms` floor）**：`engine/src/ops/attention.cu` 中 Target 40 层 SWA（`Flash<Mode::Target>`, `1.571 ms`, 11.1% SOL）与 Draft 5 层 SWA（`Flash<Mode::Draft>`, `0.423 ms`, 10.4% SOL）在 context ≥ 2K 时固定读取 `167.8 + 42.1 = 209.9 MB` BF16 KV，比 55K Full Attention（`509.1 MB`, `0.767 ms`）数据量少一半以上，耗时反而是其 **2.6×**。复用上轮 `Nvfp4DecodeMma` 的 `sm_120a` Tensor Core decode 架构写 BF16 SWA（无需解量化，且无远近区动态尺度）可直接回收 `~1.5–1.6 ms`。

### 4.3 P2: Long-Tail Small GEMMs, Low-Occupancy Ops & Graph Gap (`~8 ms`)

- **Small BF16 GEMMs（Verify 侧 `~1.87 ms`：`wr_du` 48 + `attn_sink` 48 + `k/v_weight_proj` 16 + `msg_down` 96 + `msg_forget/gain` 192 + `router` 48 + `splitKreduce` 192）**：超过 600 次小 shape cuBLAS 调用（`M=8`），总权重流量仅 `~0.24 GB`（`0.25 ms` floor），实际仅 ~13% SOL。可将同输入投影合并（如 `wr_du + attn_sink`、`forget + gain`、`k_weight + v_weight`）或用 warp-specialized custom BF16 small-M GEMM 替代。
- **`BlockResidual`（`1.36–1.40 ms`, 120 launches）**：`engine/src/ops/loop_res.cu:165` 仅启动 `gridDim.x = T = 8` 个 CTAs（84 SMs 利用率 < 10%），对每个 token 串行扫完 `width=2304` 与最多 8 个 carry planes。改为沿 channel 切分或与后续 `Norm` / `MessageGate Prep` 融合可显著提升 SM 占用率并减少 launch 数。
- **其余小算子**：`SConv`（`0.69 ms`, 192 calls）、`Norm`（`0.52 ms`, 203 calls）、`Route`（`0.43 ms`, 48 calls，O(128²) 循环可换 warp bitonic/radix top-8）、`GroupTokens`（`0.29 ms`, 48 calls，单线程 128-step prefix sum 可换 warp scan）、`Clip`/`Prep`/`Accum`/`Merge`/`Mix`/`Add`/`Cast`（`~0.9 ms`）。
- **CUDA Graph Scheduling Gap（`1.57–1.89 ms`）**：4,360 次串行 kernel launches 平均产生 `0.36–0.43 µs/launch` bubble；上述 fusion 与 launch 合并（目标将 kernel 数从 `4,360` 降到 `< 1,500`）会同步消减 `~1.0–1.2 ms` gap。

---

## 5. Optimization Roadmap to ≥ 70% SOL

目标：将 DFlash 2 `T=8` decode 从当前 **`35.7–40.0 ms/rnd`（~24% SOL）** 压降至 **`12.5–14.5 ms/rnd`（≥ 70% SOL）**，对应端到端 `server_decode_tok_s` 从 `~125–155 tok/s` 提升至 **`~330–400+ tok/s`**（按当前 `4.5–5.5 tok/rnd` 接受率估算）。

| Phase | Scope & Key Changes | Target Savings (`L=27` / `L=55K`) | Expected `forge` Round Latency | Expected SOL (`L=27` / `L=55K`) | Numerical & Acceptance Gate |
|---|---|---:|---:|---:|---|
| **Baseline (`843591b`)** | Current production (`Nvfp4DecodeMma` Scheme B + Block64) | — | `35.7` / `40.0 ms` | 24.7% / 23.9% | Frozen baseline |
| **Phase A (P1 Quick Wins)** | 1) Fix `rel_logits_proj` 1,152 launches → single batched GEMM / custom `K=16` kernel<br>2) `sm_120a` Tensor Core BF16 SWA decode kernel（Target 40 visits + Draft 5 layers） | `-1.5` / **`-3.1 ms`** | `~34.2` / `~36.9 ms` | 25.8% / 25.9% | `e2e-golden`, `runtime-golden`, `weights kld` (golden + agent) |
| **Phase B (P0 Core — EXL3 `sm_120a` Tensor Core)** | 1) 离线 weight repack (`weights repack` + `layout_tag`) 对齐 `sm_120a` `mma.sync` tile 与 128-bit coalesced trellis 加载<br>2) Tensor Core (`m16n8k16` FP16/BF16 MMA, FP16 in-register dequant) 重写 `DenseMatmul`（Target Attn 6b）与 `GroupedGemm`（Target MoE 3.0b/3.5b，消除 empty-tile CTA 浪费，调优 Split-K / persistent CTA scheduling）<br>3) 融合输入/输出 `Wht`（672 launches）进 EXL3 prologue/epilogue 或相邻 op，消除 FP32 intermediate 往返 | **`-14.5` ~ `-17.0 ms`** | **`~17.5` ~ `20.0 ms`** | **~45%–52%** | `ops-golden`, `e2e-golden`, `weights kld` (golden + agent `--continuation 256`), `dev check --gpu` |
| **Phase C (P2 Long-Tail Fusion & Graph Slimming)** | 1) Small BF16 GEMM 合并与 custom small-M GEMM（`wr_du+sink`, `forget+gain`, `msg_down`, `router`, `StoreContextKv`）<br>2) `BlockResidual` 提并发 + 融合 `Norm` / `MessageGate Prep`<br>3) `Route` warp top-8、`GroupTokens` warp scan、`SConv` + `Add`/`Cast` + `Clip`/`Cache` 融合，将总 kernel 数从 `4,360` 压至 `< 1,500`（回收 `~1.0+ ms` Graph gap） | **`-4.5` ~ `-6.0 ms`** | **`~12.5` ~ `14.5 ms`** | **~66%–72%** | Full acceptance: `dev check --local/--gpu`, `weights kld`, HTTP `canary` + `short` + `agent` `bench compare` |

### 关键设计原则与风险控制

- **Phase A 优先落地**：改动面小、独立性强，先清理 `1,152` 次碎 launch 和 SWA 干扰项，可让 Phase B 的 `nsys` / `ncu` 信号更干净；同时立即可在长 context `agent`（≥ 2K）拿到 `~3 ms/rnd`（+8%）确定收益。
- **Phase B 决定天花板**：EXL3 权重（`5.54 GB` / round）本身决定整个 decode 65% 的带宽账本。核心工程决策点在于：
  - 是否引入离线 `weights repack`（标准 `safetensors` + `layout_tag`）将 trellis tile 从当前 16×16 顺序重排为 `mma.sync` fragment-friendly 布局，省去 shared-memory 转置与 bank conflict；
  - `GroupedGemm` 针对 `T=8` 稀疏 routing（每 expert 平均仅 `~2.1` rows）采用 persistent/work-stealing CTA 或动态 `num_tiles` 压缩（配合 indirect launch 或 compacted tile list）避免 50% 空 CTA，并评估 `m16n8k16` FP16 MMA 相比 FP32 SIMT 的 `KLD` 影响；
  - 兼顾 AR `T=1` 与 Prefill `T=256`（若 Tensor Core EXL3 同步覆盖 `T=256` prefill，128K prefill `296 s` 也有望再获大幅加速）。
- **验证纪律**：每阶段在 `forge` 上以 `ab`（交错 A/B）+ `profile --nsys` + `ptxas`（0 spill）快速迭代，保留大幅提速候选（`--save`）；阶段收口统一执行 `weights kld`、`dev check --gpu` 与 HTTP `bench` 验收。

---

## 6. Run Archive Index (`.runs/`)

| Measurement | Archive File | Key Readout |
|---|---|---|
| Initial GPU status | `20261130T075333.132388Z-dev-status-808b998f.json` | RTX 5080, 0/16,303 MiB, lease free |
| Forge daemon startup | `20261130T075408.093052Z-forge-start-f84fda6b.json` | NVFP4 Full KV, `kv_seq_len=173,568`, free `442.88 MiB` |
| DFlash 2 `L=27` fixed-proposal steady-state | `20261130T075428.942583Z-forge-run-a524a031.json` | `33.385 ms` (`verify 33.079` + `commit 0.289`) |
| DFlash 2 `L=27` merged steady-state | `20261130T075441.845252Z-forge-run-de47914b.json` | **`35.673 ms`** (`round 35.379` + `commit 0.289`) |
| AR `T=1` `L=27` steady-state | `20261130T075444.292728Z-forge-run-40153992.json` | **`12.548 ms`** (27.79% SOL) |
| DFlash 2 `L=27` merged `nsys` | `20261130T075515.696952Z-forge-profile-8bd38067.json` | `wall 35.794` / `gpu 34.226` / `gap 1.567 ms`, 4,360 inst |
| DFlash 2 `L=27` verify-only `nsys` | `20261130T075519.403358Z-forge-profile-a88482dc.json` | `wall 33.417` / `gpu 31.903` / `gap 1.513 ms`, 4,223 inst |
| AR `T=1` `L=27` `nsys` | `20261130T075523.117198Z-forge-profile-5b582a3f.json` | `wall 13.023` / `gpu 11.790` / `gap 1.234 ms`, 2,949 inst |
| DFlash 2 `L=27` eager stage breakdown | `20261130T075523.721783Z-forge-profile-83f4d746.json` | 50 stages (`verify 38.046 ms`) |
| DFlash 2 `L=55,232` merged steady-state | `20261130T075751.393332Z-forge-run-adebe30e.json` | **`39.999 ms`** (`round 39.704` + `commit 0.284`) |
| DFlash 2 `L=55,232` merged `nsys` | `20261130T075755.151497Z-forge-profile-a3d3341e.json` | `wall 40.312` / `gpu 38.422` / `gap 1.889 ms`, 4,359 inst |
| DFlash 2 `L=55,232` verify-only `nsys` | `20261130T075758.890162Z-forge-profile-21e601d3.json` | `wall 37.454` / `gpu 35.669` / `gap 1.785 ms`, 4,222 inst |
| AR `T=1` `L=55,232` steady-state | `20261130T075957.653285Z-forge-run-8c088899.json` | **`14.199 ms`** |
