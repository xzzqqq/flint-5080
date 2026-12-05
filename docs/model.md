# Inkling 2 Mini Specs & RTX 5080 Hardware Budget

> **Locked target checkpoint**: `Maxrio/Inkling-2-Mini-exl3` branch `3.3bpw` (base `thinkingmachines/Inkling-2-Mini` rev `ed40e7da`, commit `b57f9b6c`, 15 files / `13.73 GB`; teacher-forced **KL 0.0121**, **Top-1 95.9%** vs official mixed NVFP4/MXFP8 reference).
> **Scope**: Concise model topology, non-standard operator semantics, active weight/KV formats, and the 16 GiB VRAM / 960 GB/s roofline budget. Exact math references live in [\_inkling2\_ref.py](../tools/weights_cli/_inkling2_ref.py), [\_dflash2\_ref.py](../tools/weights_cli/_dflash2_ref.py), and [exl3\_linear.cu](../engine/src/ops/exl3_linear.cu); full tensor inventory via `./bin/weights inspect --tensors` and [arenas.cpp](../engine/src/loader/arenas.cpp).

---

## 1. Topology & Non-Standard Structure

### 1.1 Core Dimensions (`text_config` + `dflash_config`)

| Dimension | Text Backbone (`model.safetensors`, 11.57 GiB) | DFlash 2 Drafter (`incoai/Inkling-2-Mini-DFlash2`, 944.11 MiB BF16) |
|---|---|---|
| Depth & looping | `24` physical layers; layers `6..17` loop 3× for **48 logical steps** (`visit 0..47`) | `5` dense decoder layers, loaded via `--draft-dir` (`--no-spec` skips) |
| Attention layout | **40 SWA (`window=1024`) + 8 Full** (physical layers `5, 11, 17, 23`) | 5 SWA (each query attends up to 2,047 prior positions; bidirectional intra-block) |
| `hidden_dim` & heads | `hidden=2304`, GQA `24Q / 8KV`, `head_dim=128` | `32Q / 8KV`, `head_dim=128`, dense `intermediate=6912` |
| FFN / MoE | `128` routed experts / `top-8` / `0` shared / `intermediate=1152` | Standard dense SwiGLU (no softcap) |
| Vocab & tap points | `vocab=201024` (effective `200058`), untied `embed`/`unembed`, softcap `30.0` | Shares backbone `embed`/`embed_norm`/`unembed[:200058]`; taps logical steps `[5, 23, 41, 48]` |
| Quantization | EXL3 `mul1` (even experts `3.0b`, odd experts `3.5b`, Attention `6.0b`) + BF16/F32; optional block-128 FP8 shared `unembed` | 81 BF16 tensors (candidate selector `rank=256`, `top-k=16`); optional block-128 FP8 for `fc` + 35 layer projections |

**Active production formats & layouts** (all standard `safetensors`, zero proprietary containers):

- **Segmented EXL3 (`moe_attn_segmented`)**: Offline `weights repack` rearranges all 6,144 MoE expert matrices into `[12, N/16, 3, 4*k2, K/576, 2]` and all 120 `6.0b` Attention projections (`q/k/v/o_gate/o_proj`) into `[12, N/16, K/768, 48, 4, 2]` at zero VRAM overhead, preserving quantization bitstreams and scales. Decode/C2 widths (`T <= 32`) run 22-bit compensated FP16 MMA with FP32 accumulation. Wide prefill packs activations in blocks of eight rows. Dense uses 64-row tiles with scaled segment-level drains to FP32 (½ scale for K=2304, ¼ scale for K=3072). Grouped MoE uses 96-row tiles, half-scaled FP16 activations and one drain to FP32 per trellis segment (12 MMA tiles for gate/up and six for down). The wide Gate/Up kernel fuses split-pass SwiGLU and Down fragment preparation via shared memory, while Down and Attention output epilogues fuse sublayer short convolutions. The `raw_exl3` and `match_batched_reductions` paths retain canonical ordered FP32 SIMT accumulation.
- **Blockwise FP8 W8A16 (recommended)**: Offline `weights quantize` stores DFlash 2's `fc` + 35 projections and the shared `unembed` (or standalone drafter head fallback) as row-major `F8_E4M3 [N, K]` + `<name>_scale` (`F32 [N, K/block_k]`, default `block_k=128`, `1.03125 B/element`; norms/convs/selector stay BF16). Saves **777.19 MiB** resident VRAM (`349.29 MiB` drafter + `427.90 MiB` shared unembed) with agent continuation **KL 5.1e-5** vs BF16 ([FP8 drafter](findings/2026-12-03-fp8-drafter.md), [FP8 unembed](findings/2026-12-03-fp8-unembed.md)).
- **NVFP4 Full KV & BF16 SWA KV**: Target Full KV uses `BLOCK_T=64` block-major NVFP4 (`FP4 E2M1` pairs + 1 B `FP8 E4M3` scale per 16 elements along `head_dim`, `0.5625 B/element`, 256 B aligned data/scale planes) with `sm_120a` Tensor Core attention. Target SWA (40 layers) and drafter SWA (5 layers) stay BF16 ring buffers; SConv state/trace uses time-major `[3, C]` / `[3+T, C]` layouts.

### 1.2 Five Non-Standard Semantics to Watch When Editing Ops

1. **Target Attention (no RoPE)**: Learned relative bias (`d_rel=16, rel_extent=1024`) + per-head Q/K L2 clip (`16√2`) + unweighted V-RMSNorm + Full-layer log-position scaling (`floor=8192, alpha=0.1` on both Q and R) + per-head Attention Sink (dropped after Softmax) + `sigmoid` output gate + causal depthwise short conv (`k=4`, static `÷√5` on SWA, dynamic `÷3` on Full).
2. **MoE Router & Softcapped SwiGLU**: Router selects top-8 by $\sigma(\text{logits}) + b$, then normalizes **unbiased** sigmoid scores and multiplies by `8.0`. Expert activation $\text{cap}(\text{gate},4)\cdot\sigma(\text{gate})\cdot\text{cap}(\text{up},25)$ applies **$\sigma$ to the uncapped `gate`**.
3. **3-Pass Loop & State Isolation**: Attention-Residual block boundaries reset every 6 physical layers; Passes 1 and 2 inject cross-pass messages through a low-rank controller (`gate_rank=64`). Each of the 48 logical visits owns independent KV and four FP32 3-step conv histories (`k/v/attn/mlp_sconv`).
4. **EXL3 Subset & Dual Namespace**: Single global codebook constant `mul1 = 0x83dcd12d` (6,264 `.mul1` tensors verified on host, 0 B VRAM); uniform `16×16` tiles and `128`-wide WHT with all $K,N \in \{1024, 1152, 2304, 3072\}$ divisible by 128. EXL3 tensors omit the `model.llm.layers.` prefix, while unquantized tensors keep it.
5. **DFlash 2**: Concatenates four target taps through `fc` + norm to build shared context features projected into each layer's K/V. Intra-block conv uses two causal taps (16 channels/group). Each draft position selects top-16 candidates from effective vocab logits, adds previous-token edge scores, and applies softcap.

---

## 2. RTX 5080 (16,303 MiB) VRAM Budget & 128K+ Capacity

BF16 text weights break down as `moe_experts` **9.30 GiB** (`3.266 bpw`), `embed` **883.4 MiB**, `unembed` **883.4 MiB**, `attention` **492.4 MiB**, and `loop_aux/router/norms` **69.1 MiB**; BF16 drafter weights take **944.11 MiB** (`model-vision.safetensors`, 607.0 MiB, is skipped). Block-128 FP8 quantization reduces the resident weights arena from **13,418,483,200 B** (`12.50 GiB`) to **12,603,535,360 B** (`11.74 GiB`), saving **777.19 MiB**.

On RTX 5080 (16,303 MiB board, ~15,840 MiB CUDA-visible) with 450 MiB scratch, zero GPU snapshots, and 512 MiB reserve:

| DFlash 2 Memory Item | Production FP8 + NVFP4 KV | BF16 Weights + NVFP4 KV | BF16 Weights + BF16 KV |
|---|---:|---:|---:|
| Resident weights arena | **11.74 GiB** (`12.60 GB`) | 12.50 GiB (`13.42 GB`) | 12.50 GiB (`13.42 GB`) |
| Target 40-layer SWA ring + 48-layer FP32 conv state | 163.66 MiB | 163.66 MiB | 163.66 MiB |
| Drafter 5-layer SWA ring (`5 × 2056 × 2 × 1024 × 2 B`) | 40.16 MiB | 40.16 MiB | 40.16 MiB |
| Fixed state total (= 1 optional GPU snapshot) | 203.81 MiB | 203.81 MiB | 203.81 MiB |
| Target 8 Full visits per-token KV | **9 KiB/tok** | **9 KiB/tok** | 32 KiB/tok |
| 128K Full KV / Total KV + fixed state | 1,152 / 1,355.81 MiB | 1,152 / 1,355.81 MiB | 4,096 / 4,299.81 MiB |
| Measured `max_context` (`--max-concurrent 1`, 512 MiB reserve, 0 snapshots) | **265,536** | 181,568 | 51,074 |
| Measured `max_context` (`--max-concurrent 2`, 2× fixed state, default) | **241,408** | — | — |

The production column uses the default 2,048-token chunk. With `--max-concurrent 2`, two fixed-state regions (`2 × 203.81 MiB`) share one Full-KV arena (`241,408` tokens solo C1; `2 × 120,704` tokens paired C2), while the default 4 GiB pinned host RAM prefix cache (`--host-cache-mib 4096`) holds 6 fixed-state slots plus 1,276 deduplicated 256-token Full-KV blocks (`326,656` tokens) at zero VRAM cost. The same FP8 configuration measured 268,032 positions with a 1,024-token chunk. Dense Q/K/V/gate completes the WHT and query clip at projection writeback. SWA and near-window Full attention project relative bias from the 16-channel relative query inside the attention tile. For 9–32 rows, SWA forms probabilities from BF16-rounded scores and accumulates the BF16 probability residual and leading term in FP32. NVFP4 Full attention uses dequantized FP16 keys and FP32 query/key accumulation. Above 32 rows, SWA keeps BF16 query/key MMA and uses a single quarter-scaled FP16 probability/value pass. NVFP4 Full attention uses scaled FP16 query/key accumulation. The sliding window is 1,024 positions. [Prefill measurements](findings/2026-12-05-prefill-sol-optimization.md)

Forge uses the same weights arena (`12.60 GB` FP8 / `13.42 GB` BF16) plus 450 MiB scratch and 150.43 MiB of resident I/O with the drafter and 2,048 replay rows, auto-sizing `kv_seq_len` against the 512 MiB reserve ([NVFP4 rollout](findings/2026-11-28-nvfp4-full-kv.md), [Full 48-case FP8 report](findings/2026-12-03-agent48-full-benchmark.md)).

---

## 3. RTX 5080 Bandwidth Roofline (960 GB/s)

### 3.1 DFlash 2 `short_math` First Round (Width 8)

27-token prefix, 8-row draft and verify blocks (1 anchor + 7 proposals), deduplicated per logical layer (717 even + 700 odd unique experts across 48 visits), decimal GB at 960 GB/s:

| Per-Round Logical Traffic | BF16 Weights (GB) | Block-128 FP8 (GB) | Basis |
|---|---:|---:|---|
| Draft body, shared vocab projection, selector | 1.664 | 0.872 | 5 layers (`356.8M` projection elems) + shared `unembed` (`0.922` BF16 / `0.475` FP8 GB) + norms/conv/selector |
| Commit `StoreContextKv` | 0.090 | 0.046 | `fc` + 5× K/V (`44.8M` projection elems) |
| Target verify: shared weights + `unembed` | 2.099 | 1.652 | Single-token shared weights (`3.348 − 1.248` experts) with BF16 vs FP8 `unembed` + verify embed rows |
| Target verify: routed EXL3 experts | 4.602 | 4.602 | 717 even (`3,002,112 B`) + 700 odd (`3,499,776 B`) |
| Visible KV (target + drafter) | 0.008 | 0.008 | `(48 + 5) × (27 + 8) × 4096 B` |
| **Total logical traffic** | **8.463 GB** | **7.180 GB** | |
| **960 GB/s logical floor** | **8.815 ms** | **7.479 ms** | |
| **FP8-unembed study, merged `short_math`** | **12.444 ms (70.8% SOL)** | **10.992 ms (68.0% SOL)** | 40-iter median, 5 emitted tokens ([FP8 unembed](findings/2026-12-03-fp8-unembed.md)) |

The accepted Track A build measured **10.087 ms** for the first merged `short_math` round (five tokens emitted) and **8.971 ms** for fixed verification including commit/store. Its fixed-proposal census selected 643 even and 638 odd expert-visits, totaling 4.163 GB of expert projections. At 4,096 positions the projections reached **88.7%** of their logical bandwidth floor and the complete MoE interval reached **82.0%**. Logical floors exclude scratch traffic, scheduling and rollback. [Track A measurements](findings/2026-12-04-track-a-decode-sol-optimization.md)

At long context, drafter SWA reads up to 2,055 ring positions (2,056 capacity) and target SWA reads up to 1,024. Across the eight NVFP4 Full visits, the MMA kernel sum increased from 0.121 ms at 4,096 positions to 0.713 ms at 55,232, or 0.0116 ms per additional 1,000 tokens. The earlier 0.0188 ms per 1,000 tokens measures the whole HTTP agent round. [Track A attribution](findings/2026-12-04-track-a-decode-sol-optimization.md) · [Agent48 timing](findings/2026-12-03-agent48-full-benchmark.md)

### 3.2 Autoregressive (`T=1`, `--no-spec`) Reference

Single-token weight traffic is **3.348 GB** (`3,347,790,336 B`, floor **3.487 ms**) with BF16 `unembed`, and **2.901 GB** (`2,901,275,136 B`, floor **3.022 ms**) with block-128 FP8 `unembed`. On `short_math` (`L=27`), Forge measures **7.453 ms/token** (**46.9% SOL**, `134.2 tok/s`) in BF16 and **6.922 ms/token** (**43.7% SOL**, `144.5 tok/s`) with FP8 `unembed`.

Context-scaled AR bandwidth floor at 960 GB/s (40 SWA layers remain BF16; KV bytes $= (40 \cdot \min(L, 1024) \cdot 2 + 8 \cdot L \cdot b_{\text{full}}) \cdot 2 \cdot 1024$):

| Context `L` | BF16 Unembed + BF16 Full KV | BF16 Unembed + NVFP4 Full KV | FP8 Unembed + NVFP4 Full KV |
|---|---:|---:|---:|
| 1,024 | 3.697 ms | 3.672 ms | **3.207 ms** |
| 32,768 | 4.781 ms | 3.977 ms | **3.512 ms** |
| 65,536 | 5.899 ms | 4.291 ms | **3.826 ms** |
| 131,072 | 8.136 ms | 4.920 ms | **4.455 ms** |
