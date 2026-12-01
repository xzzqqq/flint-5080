# MoE prefill 的 FP32 寄存器实现

2026-12-01，RTX 5080 16 GB，CUDA 13.0.88，驱动 580.105.08。生产对照为 `d45701f`，两边加载同一份 `moe_gate_k12_down_k6` checkpoint。HTTP 使用 C1、NVFP4 Full KV、DFlash 2 T=8、256-token prefill chunk、零 prefix snapshot、512 MiB 预留。两边的服务容量均为 181,568 tokens。各套件独立重启，short 每例一次预热和三次测量，agent 每例一次冷测。测量结果使用各用例中位数的配对几何平均。

## 生产结果

| 对照 | 套件 | Prefill 耗时变化 | TTFT 变化 | 端到端耗时变化 | Decode 吞吐变化 |
|---|---|---:|---:|---:|---:|
| 已合入的 packed decode | short | -33.3% | -32.0% | -23.7% | +0.03% |
| 已合入的 packed decode | agent | -37.4% | -37.3% | -37.0% | -0.01% |
| 优化前原版 0bb5a60 | short | -26.5% | -28.1% | -33.3% | +64.7% |
| 优化前原版 0bb5a60 | agent | -30.3% | -30.3% | -30.5% | +69.6% |

| 用例 | 输入 tokens | Prefill 秒，原 packed → 新版 | 端到端秒，原 packed → 新版 | 新版 decode tok/s |
|---|---:|---:|---:|---:|
| short_chat | 63 | 0.185 → 0.138 | 0.412 → 0.365 | 280.1 |
| short_debug | 273 | 0.670 → 0.427 | 0.981 → 0.737 | 203.8 |
| short_review | 1,091 | 2.594 → 1.619 | 2.953 → 1.974 | 178.7 |
| django__django-11099 | 10,817 | 26.153 → 16.366 | 26.404 → 16.617 | 218.9 |
| pydata__xarray-4687 | 16,937 | 41.126 → 25.649 | 41.593 → 26.117 | 271.3 |
| pallets__flask-5014 | 27,320 | 66.399 → 41.533 | 67.206 → 42.341 | 169.4 |
| psf__requests-1142 | 55,232 | 135.675 → 85.432 | 136.908 → 86.666 | 239.6 |

## 内核与精度

对固定的 256-token 输入，Forge 用 Nsight Systems 测量前三个 logical visits。原先 gate/up 和 down 共六次 `GroupedGemmLarge` 调用耗时 23.606 ms，占 GPU 时间 70.3%。新 kernel 的六次投影共 8.873 ms。完整 48 层交错 A/B 的中位数从 579.782 ms 降到 351.340 ms，提速 1.65×。

每个 warp 处理 16 个输出列。同一 lane 用 FP32 FMA 累加两个间隔 8 列的输出，warp shuffle 分发解码后的 FP16 权重。尾部不足 16 行时，空 lane 读最后一个有效行，只有真实行写结果。四段 K 归约、段内 K 顺序和最终舍入与原有 SIMT 路径一致。raw 和 packed 权重都走新 prefill kernel，T≤8 保留已验收路径。

尝试过分别为 4、8、16 行实例化并完全展开权重包，前三层跑到 18.9 ms，但冷启动算子和 e2e 测试报告 2 MiB 显存差额。最终版本统一 16 行，以寄存器移位逐项消费权重包。原有零差额检查保持启用，合成算子和真实模型 e2e 均通过。

Forge 在 T=9、17、33、127、255、256、257、512 对照了隐藏输出和回放状态，其中 9、33、255、256 覆盖完整 48 层及 logits，全部逐位一致。独立算子测试覆盖两种布局、两种专家比特率、两种 K 维度和 1–16 行尾块，与原 FP32 内核逐字节比较。对已发布 decode，361 个 teacher-forced 位置的最大 logits 差为零。三个固定 proposal 用例的整段 MoE SOL 单次复测依次为 80.13%、81.72%、81.83%（math、sky、code）。

本地检查与 GPU 七组验收通过。六项 HTTP canary 和种子 5080 的温度 1.0 冒烟通过。short 和 agent 共 13/13 个实测响应的文本、推理、工具名、解析后的参数与结束原因和 packed 对照一致。单次 agent 测量用于这四个冻结提示的比较。

[测量与配对比较归档](../../.runs/20261201T073450.015031Z-MoE-register-prefill-production-qualification-1b3d7c79.json) · [GPU 验收](../../.runs/20261201T073108.258535Z-dev-check-bd003eaa.json) · [short HTTP](../../.runs/20261201T073135.313969Z-bench-run-4c7fc25b.json) · [agent HTTP](../../.runs/20261201T073432.534781Z-bench-run-b1c24ce8.json) · [decode 生产验收](2026-12-01-moe-production-acceptance.md)
