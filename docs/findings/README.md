# GPU Findings Archive

Dated, evidence-backed notes from RTX 5080 experiments, numerical error analyses,
and rejected dead ends. Naming convention: `YYYY-MM-DD-<short-topic>.md`.

- [2026-12-02 · Target shared dense EXL3 6.0b & WHT fusion](2026-12-02-dense-exl3-6b-opt.md) — Unified `moe_attn_segmented` 12-segment trellis layout, fused `Q/K/V/O_gate` and gated `O_proj` 22-bit compensated FP16 MMA (`5.267 → 1.300 ms` at `T=8`, **75.0% SOL**; **+25.0%** short / **+20.5%** agent HTTP decode; **−28%** prefill), BF16 WHT/2-tile accumulation repair, KLD (`0.00136` agent mean KL, 99.23% top-1), and full 7/7 GPU acceptance.
- [2026-12-01 · Sparse MoE decode & prefill optimization](2026-12-01-moe-decode-and-prefill-opt.md) — Segmented `moe_gate_k12_down_k6` expert layout, all-width 22-bit compensated FP16 MMA (`T=1..32` 4-row / `T>32` 16-row tiles; 80.5% `short_math` whole-MoE SOL, +69.6% agent decode, −60% HTTP prefill), branch-free ordered FP32 canonical prefill, dual-track golden gates, numerical ablations, and rejected dead ends.
- [2026-11-30 · BF16 SWA and relative-logit projection](2026-11-30-swa-and-relative-logits.md) — Forge screening, bounded verification and production acceptance.
- [2026-11-30 · Decode profiling baseline & optimization roadmap](2026-11-30-decode-profiling-and-roadmap.md) — Full `L=27` & `L=55K` DFlash 2 (`T=8`) and AR (`T=1`) `nsys` stage/kernel attribution vs 960 GB/s SOL, bottleneck root causes (EXL3 SIMT, `rel_logits_proj` 1,152 launches, BF16 SWA SIMT, long-tail ops), and phased roadmap to ≥ 70% SOL.
- [2026-11-30 · NVFP4 Full Attention optimization](2026-11-30-nvfp4-full-attention-opt.md) — `sm_120a` Tensor Core decode/prefill kernels (Scheme B), `BLOCK_T=64` block-major KV layout, Scheme C native FP4 MMA (`m16n8k64`) gain-vs-KLD experiment, and 128K/agent HTTP acceptance.
- [2026-11-28 · NVFP4 Target Full KV rollout](2026-11-28-nvfp4-full-kv.md) — 128K NVFP4 Full KV layout, 4-tier numerical verification (op/kernel alignment, long-context KLD, DFlash 2/canary regression, 128K retrieval), and VRAM ledger.
- [2026-11-28 · Verify width study](2026-11-28-verify-width-study.md) — width 4/6/8 HTTP and Forge measurements, the width-8 default decision, and final matched acceptance.
- [2026-11-27 · GPU speculative verification](2026-11-27-gpu-spec-verify.md) — stochastic HTTP round latency, CPU sampler parity and warmed teardown measurements.
- [2026-11-27 · DFlash 2 pivot baseline](2026-11-27-dflash2-pivot-baseline.md) — numerical verification, native routing and roofline, Forge and HTTP timings, and paired Round 1 comparisons.
