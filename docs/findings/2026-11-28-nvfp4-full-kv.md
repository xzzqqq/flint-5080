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
