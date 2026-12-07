<h1 align="center">Flint-5080</h1>

<p align="center">
  <strong>单张 RTX 5080 16 GB 上最快的 Inkling 2 Mini 推理引擎</strong>，面向 <code>sm_120a</code> 从零打造。
</p>

<p align="center">
  <img src="https://img.shields.io/badge/GPU-RTX%205080%20(sm__120a)-F35B25?style=flat-square&labelColor=141312" alt="RTX 5080 sm_120a" />
  <img src="https://img.shields.io/badge/Model-Inkling%202%20Mini%20%2B%20DFlash%202-2A2826?style=flat-square&labelColor=141312" alt="Inkling 2 Mini + DFlash 2" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-2A2826?style=flat-square&labelColor=141312" alt="Apache-2.0" /></a>
</p>

<p align="center">
  <a href="README.md">English</a> · <strong>简体中文</strong>
  &nbsp;&nbsp;|&nbsp;&nbsp;
  <a href="#设计哲学">设计哲学</a> · <a href="#核心技术实现">核心技术</a> · <a href="#快速开始">快速开始</a> · <a href="#架构与文档">架构与文档</a>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/hero_zh.png" />
    <source media="(prefers-color-scheme: light)" srcset="assets/hero_zh_light.png" />
    <img src="assets/hero_zh.png" alt="Flint-5080 与 Basalt、Strata、llama.cpp、vLLM/SGLang 在单张 RTX 5080 16 GB 上的性能对比" width="900" />
  </picture>
</p>

<details>
<summary><strong>完整基准测试、服务端遥测与数值审计</strong></summary>

<br />

### 同卡横向对比（`agent48`，客户端单任务中位数）

单张 **RTX 5080 16 GB**（`sm_120a`，960 GB/s GDDR7），48 例真实 **SWE-bench Verified** 编程 Agent 会话（3.4K–77.9K 上下文，共 133 万 prompt tokens，C1 贪心解码）。

| 引擎 | 权重 / KV / 投机解码 | 内存卸载 | 最大上下文 | Prefill (tok/s) | Decode (tok/s) | Q4 长上下文 Decode (38K–78K) | 总耗时 |
|---|---|---|---:|---:|---:|---:|---:|
| **Flint-5080** | EXL3 3.3bpw + NF4/Q2/FP8 (12.6 GB) · NVFP4 KV · **Tree DFlash 2** | **0 GB** | **241K** | **11,228** | **520.0** | **511.1** | **147 s** |
| **Basalt** (`49fc44f`)\* | NVFP4-MX8 (19.6 GB) · NVFP4 KV · **DFlash 2** | 6.5 GiB | 92K | 9,368 | 289.8 | 281.2 | 194 s |
| **Strata** (`v0.2.25`) | SQ-10 (11.0 GB) · FP8 KV · **DFlash 2** | 0 GB | 92K | 3,657 | 240.2 | 209.2 | 485 s |
| **`llama.cpp`** (`dd6b0fad`) | `UD-Q3_K_XL` (13.6 GB) · Q8_0 KV · AR | 0 GB | 92K | 2,349 | 105.6 | 99.7 | 836 s |
| **vLLM / SGLang** | 官方权重 (~20 GB) | 0 GB | — | OOM | OOM | OOM | OOM |

- **对比 Basalt（DFlash 2）**：Prefill **1.20×**（汇总 **1.23×**）· Decode **1.79×**（38K–78K 长上下文中位 **1.82×** / 汇总 **1.88×**）· 总耗时 **1.32×** · 最大上下文 **2.6×** · **零主机内存卸载**。
- **对比 Strata（DFlash 2）**：Prefill **3.07×** · Decode **2.16×**（38K–78K 长上下文 **2.44×**）· 总耗时 **3.30×** · 最大上下文 **2.6×**。
- **对比 `llama.cpp`（AR）**：Prefill **4.78×** · Decode **4.92×**（38K–78K 长上下文 **5.13×**）· 总耗时 **5.69×** · 最大上下文 **2.6×**。

*\*单任务中位数对全部 48 例等权统计，不受个别超长输出轨迹偏移影响（全量客户端汇总 Prefill / Decode：Flint-5080 `10,854 / 502.9` 且 Q4 汇总 `529.7`，Basalt `8,851 / 294.9`，Strata `3,333 / 245.7`，`llama.cpp` `2,123 / 102.9`）。Basalt 通过将 6.5 GiB（1,060 个专家与 embedding）卸载到主机内存来保留 19.6 GB 官方 NVFP4/MXFP8 专家权重（GPU 缓存命中率 96.8%）；其余引擎均 100% 驻留显存。Flint-5080 全部 48/48 例均以 `tool_calls` 正常结束。*

### 服务端遥测细分数据

| 负载 | 上下文长度 | Decode (tok/s) | ms/round | tok/round | Prefill (tok/s) |
|---|---:|---:|---:|---:|---:|
| **`agent48`（48 例 SWE-bench）** | **3.4K–77.9K**（均值 27.6K） | **490.0** 中位 / **488.5** 汇总（峰值 **678.6**） | **10.69** 中位 / **10.72** 汇总 | **5.23** 中位 / **5.24** 汇总 | **11,055** 汇总 / **11,547** 中位 |
| `agent48` Q4（最长四分位） | 37.7K–77.9K | **519.0** 汇总（77.9K 峰值 **609.5**） | **10.96** | 5.69 | **10,465** 汇总 |
| `short`（`chat` / `debug` / `review`） | 63–1,091 | **495.7–605.4** | **9.75–10.38** | 4.85–6.30 | **2,325–10,926** |
| AR `--no-spec`（`4K`，Forge） | 4,096 | **167.4** | 5.98 ms/tok | 1.00 | — |

*独立 Forge `T=2048` Prefill 吞吐达 **13,726 tok/s**（`149.2 ms`）。匹配双并发 C2（2×256 tokens）聚合吞吐达 **512.9 tok/s**。*

### 模型配置与数值精度审计

- **16 GB 全显存驻留**：`3.3 bpw` EXL3 主模型（`Maxrio/Inkling-2-Mini-exl3`，分段 MMA 重排）+ 流式加载 `NF4-g16` / `UnembedQ2` / block-128 FP8 DFlash 2 草稿模型（`incoai/Inkling-2-Mini-DFlash2`）与共享 FP8 unembed（总权重 `12.61 GB`）+ NVFP4 Full KV（`9 KiB/tok`）/ 双槽 C2 BF16 SWA 环形缓冲——默认 2,048 prefill chunk 与 4 GiB 锁页主机前缀缓存下纯显存容纳 **241,216 tokens**（[显存预算](docs/model.md)）。
- **数值精度审计**：`3.3 bpw` EXL3 相对约 20 GB 官方权重的 FP64 teacher-forced KL 为 `0.0121`；block-128 FP8 unembed 仅引入 `5.1e-5` agent KL；防溢出分块动态缩放 FP8 MoE Prefill（`v ∈ [2, 46)`）相对精确 FP32 MoE 的续写 KL 为 `0.00133`（`99.65%` top-1，低于原截断 FP16 Prefill 的 `0.00139`），同时 `T <= 32` 解码与短 Prefill 保持逐 bit 精确，树投机 / `UnembedQ2` / `NF4-g16` 草稿对目标模型零 KLD。
- **适用范围**：Linux、单张 RTX 5080（`sm_120a`）、低并发（C1 优先，可行时支持 C2）、纯文本推理。

*完整档案：[评测协议](docs/benchmark.md) · [Decode 投机与 FP8 Prefill 优化](docs/findings/2026-12-07-decode-spec-and-fp8-prefill-opt.md) · [外部引擎同卡对比](docs/findings/2026-12-05-external-agent48-comparison.md) · [Decode 残差优化](docs/findings/2026-12-05-kld-decode-residual-opt.md) · [Prefill SOL 第二轮](docs/findings/2026-12-05-prefill-sol-round2.md) · [Decode SOL 优化](docs/findings/2026-12-04-track-a-decode-sol-optimization.md)*

</details>

---

## 设计哲学

> **软件已经很便宜，硬件依然昂贵。**

通用推理引擎的诞生，是因为过去为单个模型手写专用引擎的人力成本过高。Coding Agent 改写了这笔账：当软件编写与验证变得廉价，任何为了兼容百种模型而保留的抽象层，都会直接变成压在眼前这块硅片上的抽象税。

### 1. 一卡一模型全栈协同设计（Per-Model, Per-GPU Co-Design）

因为只需服务单张 **RTX 5080（`sm_120a`）** 上的 **Inkling 2 Mini + DFlash 2**，`engine/` 在编译期固化全部维度并拆除内部边界——分段 EXL3 权重重排、`NVFP4 Full + BF16 SWA 环形`异构静态 KV 池、48 层循环前向的跨算子融合，以及囊括 DFlash 2 起草、验证与 GPU 原地回滚的单张条件 CUDA Graph 全部围绕这块芯片的物理极限联合设计。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/codesign_zh.png" />
    <source media="(prefers-color-scheme: light)" srcset="assets/codesign_zh_light.png" />
    <img src="assets/codesign_zh.png" alt="一卡一模型全栈协同与通用推理引擎对比" width="900" />
  </picture>
</p>

### 2. 整图秒级热重载（Whole-Graph Hot-Reload）

Kernel 优化本质上是经验搜索；每次改代码都重新编译主程序并重载 12.6 GB 权重，会直接拖垮迭代节奏。

`forge` 将权重与 KV Arena 常驻锁死在显存中，从修改 `.cu` 到同步、`nvcc` 增量编译链接再到 `dlopen` 热替换整个前向计算图（算子、融合、流拓扑与 CUDA Graphs）为单个 `forward.so` 全程仅需 **1.33 s**，无需重启即可跑交错 A/B 对比与性能分析。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/forge_zh.png" />
    <source media="(prefers-color-scheme: light)" srcset="assets/forge_zh_light.png" />
    <img src="assets/forge_zh.png" alt="forge 1.33 秒端到端热重载工作台" width="900" />
  </picture>
</p>

### 3. Agent 原生工程闭环（Agent-Native Engineering Loop）

整个仓库围绕 Coding Agent 在无状态会话中的真实工作方式设计：

| 命令 | 职责 |
|---|---|
| `bin/dev` | 构建、服务启停、单卡 lease 锁状态与验收门禁 |
| `bin/forge` | 常驻显存整图热重载、交错 A/B 对比与零重启 profiling |
| `bin/bench` | 黑盒 OpenAI HTTP 基准测试与配对统计对比 |
| `bin/weights` | 权重检查、离线重排、FP8 量化、golden 基准与 `kld` 审计 |

- **分级可执行验证**：所有 CLI 均支持 `--json` 输出、远程 5080 同步、单卡 lease 互斥锁与 `.runs/` 自动归档。精确语义由 bit-exact golden 守门，非逐 bit 的 MMA 融合与量化则由 FP64 teacher-forced `kld` 与配对 `agent48` 基准自动验收。
- **跨会话记忆**：核心文档原地维护，所有带日期的 GPU 实验日志与**已证伪路径（rejected dead ends）**归档在 [docs/findings/](docs/findings/README.md)，避免新会话重复踩坑。

---

## 核心技术实现

在 Blackwell `sm_120a` 上实现 1.7×–4.7× 解码加速的关键工程拆解：

- **分段 `sm_120a` EXL3 MMA**：零显存开销离线权重重排 + 22-bit 补偿 FP16 MMA，稀疏 MoE 路由投影达到 RTX 5080 `960 GB/s` 逻辑带宽上限的 **88.7%**（完整 MoE 区间 **82.0%**），全内核零寄存器溢出（`0` register spills）。
- **异构静态 KV 池**：Full Attention 层采用 `BLOCK_T=64` NVFP4（`9 KiB/tok`）配合协作 Tensor Core Attention，SWA 层保留 BF16 环形缓冲——在 16 GB 显存内实现 **266K 上下文**与热路径 `0 B` 动态分配。
- **整轮条件 CUDA Graph**：将 DFlash 2 起草、8-token 验证、提交与 GPU 原地回滚融为单张条件图，每轮砍掉 **360+ 次 kernel launch**，单轮延迟压至 **11.34 ms**。
- **Block-128 FP8 草稿与共享 Unembed**：省出 **777 MiB** 显存（上下文 `181K → 266K`）并带来 10–13% 解码提速，agent KL 仅 `5.1e-5`。

---

## 快速开始

**环境要求**：Linux + 单张 **RTX 5080 16 GB**（`sm_120a`）、CUDA 13.0+、CMake、Ninja、C++20 编译器、Rust 工具链，以及用于离线工具的 Python 3.11+（生产环境 `server` 二进制**零 Python 依赖**）。

将 `.dev.toml.example` 复制为 `.dev.toml`，本机直接运行请设置 `[remote].enabled = false`（远程开发则配置 SSH）。

### 1. 准备权重

下载 [`Maxrio/Inkling-2-Mini-exl3`](https://huggingface.co/Maxrio/Inkling-2-Mini-exl3)（`3.3bpw`）与 [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2)，在目标主机执行一次 EXL3 离线重排：

```bash
./bin/weights repack \
  --path /path/to/raw/Maxrio--Inkling-2-Mini-exl3--3.3bpw \
  --out /path/to/repacked/Maxrio--Inkling-2-Mini-exl3--3.3bpw
```

*（推荐）* 将草稿模型与共享 unembed 量化为 block-128 FP8（最大上下文 `181K → 266K`，解码提速 +10–13%）：

```bash
./bin/weights quantize --unembed --block-k 128 \
  --path /path/to/repacked/Maxrio--Inkling-2-Mini-exl3--3.3bpw \
  --out /path/to/fp8/Maxrio--Inkling-2-Mini-exl3--3.3bpw

./bin/weights quantize --draft --block-k 128 \
  --path /path/to/incoai--Inkling-2-Mini-DFlash2 \
  --out /path/to/fp8/incoai--Inkling-2-Mini-DFlash2
```

### 2. 编译、启动与验证

在 `.dev.toml` 中配置 `[model].weights_dir` 与 `[model].draft_weights_dir`（或通过 `--model-dir` / `--draft-dir` 传入；纯自回归可加 `--no-spec`）：

```bash
./bin/dev build
./bin/dev serve start
./bin/bench run --suite canary --no-archive
./bin/bench run --suite agent48
```

服务接口：`POST /v1/chat/completions`（SSE 流式与 JSON，支持 reasoning 与增量 tool calls）、`POST /v1/responses`、`POST /v1/messages`（含 `/count_tokens`）、`GET /ready`、`GET /metrics`。

---

## 架构与文档

```text
OpenAI Chat & Responses + Anthropic Messages HTTP (SSE / JSON, /ready, /metrics)
        │
        ▼
server/   轻量的单 crate Rust 外壳
          多协议 HTTP、分词、Jinja 模板、reasoning 与增量 tool-call 流式解析
        │
        │  请求级 C ABI (engine/include/engine_api.h)
        ▼
engine/   自包含 C++/CUDA sm_120a 引擎
          safetensors mmap 加载、静态显存 Arena (NVFP4 Full KV / BF16 SWA KV)、
          VRAM + 宿主固定内存两级前缀缓存、C1/C2 调度器、CUDA Graphs、AR + DFlash 2
```

同一套 `sm_120a` 内核核心编译为两种模式：静态链接 `libengine.a` 的单一原生 **`server`** 二进制，以及常驻显存的 **`forge-host` + `forward.so`** 调优工作台。

- [docs/architecture.md](docs/architecture.md) — 系统蓝图、模块边界与工具链
- [docs/model.md](docs/model.md) — Inkling 2 Mini 模型结构、权重排布与 5080 SOL roofline 预算
- [docs/benchmark.md](docs/benchmark.md) — 固定评测协议、测试负载与验收门禁
- [docs/findings/](docs/findings/README.md) — 带日期的 GPU 实验日志、KL 精度审计与已证伪路径档案

---

## 许可证

本项目基于 [Apache License 2.0](LICENSE) 开源。
