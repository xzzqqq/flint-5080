# Flint-5080 模型规格与 RTX 5080 硬件账本

> **锁定权重**：`Maxrio/Inkling-2-Mini-exl3` 分支 `3.3bpw`（base `thinkingmachines/Inkling-2-Mini` 修订 `ed40e7da`，提交 `b57f9b6c`，15 文件 `13.73 GB`，相对官方混合 NVFP4/MXFP8 参考 teacher-forced KL **0.0121**、Top-1 **95.9%**）。  
> **文档边界**：本文档仅沉淀高频查阅的模型核心规格、非标准结构速记以及 16 GiB VRAM / 960 GB/s Roofline 物理账本。逐行精确数学公式见 [\_inkling2\_ref.py](../tools/weights_cli/_inkling2_ref.py)、[\_dflash2\_ref.py](../tools/weights_cli/_dflash2_ref.py) 与 [exl3\_linear.cu](../engine/src/ops/exl3_linear.cu)；完整 tensor 清单以 `./bin/weights inspect --tensors` 和 [arenas.cpp](../engine/src/loader/arenas.cpp) 为准。

---

## 1. 拓扑速查与非标准结构

### 1.1 核心维度（`text_config` + `dflash_config`）

| 维度 | Text backbone（`model.safetensors`，11.57 GiB） | DFlash 2 drafter（独立目录的 `model.safetensors`，944.11 MiB） |
|---|---|---|
| 深度与循环 | `24` physical layers，中间 `6..17` 循环 3 遍共 **48 logical steps**（`visit 0..47`） | `5` 层 Dense BF16 Decoder，配置 `--draft-dir` 时载入（`--no-spec` 跳过） |
| Attention 排布 | **40 SWA (`window=1024`) + 8 Full**（physical layers `5,11,17,23`） | 5 SWA（每个 query 最多回看 2047 个位置，intra-block 双向可见） |
| `hidden_dim` 与 head | `hidden=2304`，GQA `24Q / 8KV`，`head_dim=128` | 32Q / 8KV，`head_dim=128`，Dense `intermediate=6912` |
| FFN / MoE | `128` routed experts / `top-8` / `0` shared / `intermediate=1152` | Dense 标准 SwiGLU（无 softcap） |
| Vocab 与采样点 | `vocab=201024`（有效 `200058`），`embed`/`unembed` 不共享，softcap `30.0` | 共用 backbone `embed`/`embed_norm`/`unembed[:200058]`；采样 logical steps `[5,23,41,48]` |
| 量化构成 | EXL3 `mul1`（偶 expert `3.0b`、奇 expert `3.5b`、Attention `6.0b`）+ 其余 BF16/F32 | 81 个 BF16 tensor，candidate selector `rank=256`, `top-k=16` |

生产布局 `moe_attn_segmented`（向下兼容 `moe_gate_k12_down_k6` 与 `raw_exl3`）离线重排全部 EXL3 trellis（保留量化位流与缩放向量，VRAM 占用零增量）：6,144 个 MoE expert 排成 `[12, N/16, 3, 4*k2, K/576, 2]`，120 个 6.0b Attention 矩阵（`q_proj`/`k_proj`/`v_proj`/`o_gate_proj`/`o_proj`）排成 `[12, N/16, K/768, 48, 4, 2]`。在生产路径下，全部 batch 宽度（`T = 1..256`，含 C1/C2 decode 与 chunked prefill）统一走 22-bit compensated FP16 MMA（每 4 行携带 4 列 `4096×` FP16 输入残差，12 个 K 段按序在 FP32 中累加）：
- **MoE**：`T <= 32` 用 4-row tile、`T > 32` 用 16-row tile 复用解码权重（两者算术逐位一致），gate/up 与 down 分别按 128-bit 和 64-bit `ld.global.cs` 加载；`T <= 16` router 走 8-row-tiled BF16 MMA 小 kernel，`T > 16` 走 cuBLAS。
- **Target Shared Dense 6.0b**：`Q/K/V/O_gate` 合并为单组 `Prepare`/`MMA`/`Finish`（3 次 launch 取代 12 次），`O_proj` 在 `Prepare` 内融合 `gated_mul_sigmoid`，均采用 vectorized 4-element-per-lane canonical WHT 与 128-bit `ld.global.cs.v4.u32` 加载；`T <= 32` 走单遍权重通读 + split-K（`Q/K/V/O_gate` 3 splits，`O_proj` 12 splits，并在前段 epilogue 对 `O_proj` 做 L2 bulk prefetch），`T > 32` 走 16-row tile 4× 权重复用（`splits = 1`）。
- **Small BF16 GEMM、长尾算子融合与双 Stream Overlap（`small_bf16.cu` / `loop_res.cu` / `sconv.cu` / `dual_stream.h`）**：`BlockResidual` 在 `T <= 16` 采用 channel-split 统计（直读 cross-pass dual-pointer query 消除 `Merge`），`2 <= T <= 16` 按 8 路精确复现 512-thread `InvRms` 归约树分块并行写入/归一化（`T=1`/`T=8`/`T=256` 保持精确一致）；`SConv` 每层 state/trace 采用 time-major `[3, C]` / `[3+T, C]` 布局（0 B VRAM 增量，向量化合并访存），`Q/K/V` 后置合并为单次 `FusedQkvPrep`，sublayer `attn/mlp_sconv` 与 `Cast`/`Add`/boundary copy 合并为 `FusedSublayerSconv`；`T <= 16` 下 Loop Message Gate、`wr_du + attn_sink + rel_clip + rel_logits` 与 Full `k/v_weight_proj` 走 6 个自定义 `sm_120a` BF16 MMA / GEMV 融合 kernel；Graph 内通过 `DualStream` fork/join 并行 `WrDuSinkSplit+RelClipLogits ∥ DenseQkvg+FusedQkvPrep`（48 visits）与 `BlockResidual(attn) ∥ BlockResidual(messages)`（24 visits）。
- **DFlash 2 Drafter MMA 融合、Graph 内 Device Commit 与跨轮流水线（`dflash2_mma.cu` / `spec_rollback.cu` / `spec_round.cpp`）**：5 层 drafter body（`M=8`）用自定义 `sm_120a` BF16 MMA 将 `kernel_proj + GroupedConv`、`Q/K/V + RoPE + WriteKv`、`gate/up + SiLU` 与 `o/down_proj + GroupedConv + Add + Norm` 压缩至 `65` 次 launch（原 `135` 次），2K 窗口 `SwaDecodeMma<true>` 采用 32 splits 与向量化 partial 写回；`1 <= T <= 8` `StoreContextKv` 压缩为 `3` 次 launch（含单次 80-CTA 五层融合 `K/V + k_norm + RoPE + WriteKv`），连同设备端 `*d_accepted` 掩码驱动的 `SWA restore` 与 `SConv commit` 一并纳入单次 `SpeculativeRunner` CUDA Graph；`ModelExecutor::Decode` 配合 GPU 端 `AdvanceInputConditional`、CUDA 条件 IF 节点与双缓冲 pinned 输出实现 1-round async pipelining（重叠 Host token 解析 / SSE 回调与下一轮 GPU Graph）。
- **FP8 W8A16 Blockwise 量化（`fp8_w8a16.cuh` / `dflash2_fp8_mma.cu` / `unembed_fp8.cu`）**：通过 `weights quantize` 生成标准 `safetensors`（兼容原 BF16 权重），将 DFlash 2 的 35 个 attention/MLP 投影与 `fc` 以及共享 `unembed`（或独立 drafter `unembed` fallback）存为行优先 `F8_E4M3 [N, K]` + `<name>_scale` (`F32 [N, K/block_k]`，默认 `block_k=128`，亦支持 `64`，每元素 `1 + 4/block_k` 字节；norm/conv/selector 保持 BF16）。`unembed_fp8` 每 warp 独立遍历完整 `K` 维计算 16 个词表行（含 128B L2 fetch hint 与 register preloading，零 shared memory/barrier，尾部屏蔽 6 个 padding 行）；启用 `1×128` FP8 drafter 与共享 `unembed` 后，weights arena 从 `13,418,483,200 B` 降至 `12,603,535,360 B`（净省 **777.19 MiB**），512 MiB reserve 下实测 `max_context` 提升至 **270,080**。[FP8 drafter](findings/2026-12-03-fp8-drafter.md) · [FP8 unembed](findings/2026-12-03-fp8-unembed.md)

原始 `raw_exl3` checkpoint 以及 `match_batched_reductions` 诊断模式继续保留 canonical ordered FP32 路径（同时支持读取 segmented attention/expert trellis）：MoE 大 batch (`T > 8`) 走 warp-register FP32 FMA，其余小 batch 与 Dense 矩阵走原 SIMT 路径。

### 1.2 编写 op 最易踩坑的 5 项非标准特征

1. **Target Attention（无 RoPE）**：采用 learned relative bias（`d_rel=16, rel_extent=1024`）+ Q/K per-head L2 clip（`16√2`）+ unweighted V-RMSNorm + Full physical layer log-position scaling（`floor=8192, alpha=0.1`，同时作用于 Q 和 R）+ per-head Attention Sink（Softmax 后丢弃）+ `sigmoid` output gate + causal depthwise short conv（`k=4`，SWA 静态除 $\sqrt{5}$，Full 动态除 $3$）。
2. **MoE Router 与 Softcapped SwiGLU**：Router 按 $\sigma(\text{logits}) + b$ 选 top-8，routing weight 取**未加 bias** 分数 normalize 后乘 `8.0`；expert 激活 $\text{cap}(\text{gate},4)\cdot\sigma(\text{gate})\cdot\text{cap}(\text{up},25)$ 中 **$\sigma$ 作用于未截断的原始 `gate`**。
3. **3-Pass 循环与 State 隔离**：每 6 个 physical layers 重置 Attention-Residual block 边界；Pass 1/2 经 low-rank controller（`gate_rank=64`）混入 cross-pass message；48 个 logical steps 各自持有独立 KV 与 4 份 FP32 conv 3-step 历史（`k/v/attn/mlp_sconv`）。
4. **EXL3 精确子集与双命名空间**：全局 codebook 常量 `mul1 = 0x83dcd12d`（25,582 tensor 中 6,264 个 `.mul1` 仅在 host 校验不占 VRAM）；统一 `16×16` tile 与 `128`-wide WHT，全部 $K,N \in \{1024,1152,2304,3072\}$ 整除 128；EXL3 tensor 无 `model.llm.layers.` 前缀，未量化层均有该前缀。
5. **DFlash 2** 将四路 target tap 拼接后用 `fc` 投影并 normalize，五层共享 context 特征，各自投影 KV。intra-block conv 使用两个 causal tap，每组 16 channels。每个 draft position 从有效 vocab 的原始 logits 选 16 个 candidate，加上依赖前一 token 的 edge score，再做 softcap。

---

## 2. RTX 5080（16,303 MiB）VRAM 实测与 128K 容量账本

### 2.1 静态 VRAM 构成与当前实测水位

Text weights 按组件拆分为：`moe_experts` **9.30 GiB**（80.4%，有效 `3.266 bpw`）、`embed` **883.4 MiB**、`unembed` **883.4 MiB**、`attention` **492.4 MiB**、`loop_aux/router/norms` **69.1 MiB**；独立 drafter weights 占 **944.11 MiB**（`model-vision.safetensors` 607.0 MiB 当前跳过）。

生产默认配置（DFlash 2、NVFP4 Full KV、BF16 SWA KV、450 MiB scratch、0 个 GPU snapshot、512 MiB reserve）在 RTX 5080（板卡 16,303 MiB，CUDA 进程可见 15,840.06 MiB）上实测 `max_context = 181,568`、启动空闲 VRAM **491.88 MiB**；超过 128K（131,072 tokens）仍有 50,496 tokens（约 **444 MiB**）余量。[NVFP4 rollout](findings/2026-11-28-nvfp4-full-kv.md) · [NVFP4 attention opt](findings/2026-11-30-nvfp4-full-attention-opt.md)

NVFP4 Full KV 沿 `head_dim` 每 16 elements 分块，存 FP4 E2M1 packed pairs 与 1 B FP8 E4M3 scale（`scale_shift = 16`，`0.5625 B/element`），每 visit 分离存放 block-major（`BLOCK_T = 64`，`[blocks][8 kv_heads][64][64 B / 8 B]`）、256 B 对齐的 K/V data 与 scale 平面，保持单段连续 prefix。

| DFlash 2 KV 分项 | 生产 NVFP4（0 snapshot） | BF16 对照（0 snapshot） |
|---|---:|---:|
| Target 40 层 SWA ring + 48 层 FP32 conv state | 163.66 MiB | 163.66 MiB |
| Drafter 5 层 SWA ring（`5 × 2056 × 2 × 1024 × 2 B`） | 40.16 MiB | 40.16 MiB |
| Fixed state 合计（亦即单个可选 GPU snapshot 大小） | 203.81 MiB | 203.81 MiB |
| Target 8 个 Full visit 增量 | 9 KiB/token | 32 KiB/token |
| 128K tokens Full KV / 含 Fixed state 总量 | 1,152 / 1,355.81 MiB | 4,096 / 4,299.81 MiB |
| 512 MiB reserve 下实测 `max_context` | **181,568** | 51,074 |

Forge 有独立的内存布局（默认 NVFP4 Full KV）。RTX 5080 双模型启动时 weights Arena 为 **13,418,483,200 B**，自动分配 **173,619 tokens**，对应 KV **1,813,786,624 B**、scratch 450 MiB、I/O **69.11 MiB**，warmup 后剩余 **464,388,096 B**（442.88 MiB）。

## 3. RTX 5080 带宽下限

### 3.1 DFlash 2 的 `short_math` 首轮

BF16 baseline 使用 27-token prefix，draft block 和默认 target verify block 各 8 行（1 个 anchor 和 7 个 proposal）。逻辑流量按每个 logical layer、每种投影的使用量计算，batch 内相同行或 expert 只计一次。诊断时从原生 target router 收集每层的 64 个选择。48 个 logical layers 合计命中 717 个偶数和 700 个奇数 expert（逐层去重）。带宽采用 960 GB/s，GB 使用十进制。

| 每轮主要读取 | GB | 计算依据 |
|---|---:|---|
| Draft block、共享 vocab 投影与 selector | 1.664 | 五层 conv 与 Q/K/V/O、MLP、norm、rank-256 投影；vocab 投影本身 0.922 GB，codebook 至多 209 次不同行读取 |
| Commit target tap 后重建 context KV | 0.090 | 一次 `fc` 和五组 K/V 投影 |
| Target verify，共享 weights 和 unembed head | 2.099 | Forge 的 3.348 GB 单行计数扣除平均 1.248 GB expert 项并计入 verify block 的 embedding 行 |
| Target verify，本轮路由命中的 expert | 4.602 | 偶数 expert 3,002,112 B/个，奇数 expert 3,499,776 B/个 |
| Verify 和 draft 的可见 KV | 0.008 | `(48 + 5) × (27 + 8) × 4096 B` |
| **合计** | **8.463** | **8.815 ms** 逻辑下限；width 8 merged graph 的 wall time **36.781 ms/round**，即 **24.0% SOL** |

此账本估计 weights 和 KV 的逻辑读取，实际 DRAM 流量还取决于 cache、临时 tensor、rollback 和写入。其他 prefix 或 draft path 的 expert 集合需要重新计数。长 context 中，drafter 每层的 8 行合计最多可见 2,055 个不同的 KV 位置，ring 容量为 2,056，target SWA ring 保留 1,024 个，target Full 层随 context 增长。[Routing](findings/2026-11-27-dflash2-pivot-baseline.md) · [Merged graph timing](findings/2026-11-28-verify-width-study.md)

### 3.2 AR 单 token 对照

Forge 的单 token weight 计数为 **3,347,790,336 B**，短 context weight 下限 **3.487 ms**。在 27-token prefix 首步计入 KV 读取后，下限为 3.493 ms；使用同一常驻模型测得 AR graph **12.569 ms/token**，约 **27.8% SOL**。

下表为给定 context 的带宽估算。40 层 SWA 始终使用 BF16，KV 读取项为 `(40 × min(L, 1024) × 2 + 8 × L × full_bytes_per_element) × 2 × 1024`。三列分别为 BF16 对照、假设的 FP8 Full KV 和生产 NVFP4 Full KV。

| Context | BF16 ms/token | FP8 ms/token | NVFP4 ms/token（0.5625 B/element） |
|---|---:|---:|---:|
| 1,024 | 3.697 | 3.680 | 3.672 |
| 32,768 | 4.781 | 4.221 | 3.977 |
| 65,536 | 5.899 | 4.781 | 4.291 |
| 131,072 | 8.136 | 5.899 | 4.920 |
