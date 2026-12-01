# Grouped EXL3 MMA prototype on RTX 5080

The opt-in `moe_trellis_nk` checkpoint exercises the four MoE changes from Phase B of the [decode roadmap](2026-11-30-decode-profiling-and-roadmap.md). The original checkpoint keeps its SIMT path. This is a short-context experiment on top of revision `0bb5a60`.

## Implementation

- `bin/weights repack --out DST` transposes the K and N tile axes of all 6,144 expert trellises in a separate safetensors checkpoint. It preserves the 16×16 tile bitstream, quantization, and scale vectors. Each warp can walk K contiguously for its 16 output columns.
- The grouped kernel loads aligned 128-bit words, reconstructs FP16 weight fragments directly in registers, and computes `Wᵀ × Xᵀ` using FP16 `mma.sync.m16n8k16` with FP32 accumulators. One warp handles 16 output columns and up to eight token rows. Each 128-element K chunk accumulates separately before FP32 summation.
- A pool of 336 CTAs on the 84-SM GPU walks the actual expert groups × 128-column output panels in grid-stride order. Each CTA completes the full K reduction for a panel. The prototype eliminates the four global Split-K partial planes and their subsequent reads.
- Input WHT, scaling, output WHT, and BF16 writeback run inside each projection. Input rotation repeats across output panels. Grouping, softcapped SwiGLU and final weighted accumulation remain separate.

## Matched measurements

RTX 5080, driver 580.105.08, Inkling 2 Mini EXL3 3.3 bpw + DFlash 2, NVFP4 full KV, 450 MiB scratch, KV capacity 173,568. Forge ran `short_math` step 1, L=27, T=8 with CUDA Graphs. Each A/B used 3 warmups and 5 groups of 10 interleaved pairs. The packed SIMT reference uses the previously tested conflict-free grouped layout. Fixed-proposal and merged measurements emitted the same five tokens on both sides.

| Scope | Packed SIMT reference | Packed fused MMA | Latency reduction |
|---|---:|---:|---:|
| Both expert projections including input/output WHT, 48 visits, Nsight Systems | 17.280 ms | 11.633 ms | 32.7% |
| Fixed-proposal verify + commit, Forge median | 31.047 ms | 25.405 ms | 18.2% |
| Merged DFlash round including commit, Forge median | 33.331 ms | 27.682 ms | 16.9% |

Reference GEMMs alone took 11.250 ms gate/up and 5.535 ms down, with 0.495 ms for the 192 expert WHT launches. The corresponding fused kernel sums were 7.701 ms and 3.932 ms. The verify-only trace contained 3,119 vs 2,927 launches. Saved candidate `moe-nk-mma-k128` reproduced the source build's timing within 0.06 ms in both Forge modes.

The raw-layout MMA control (`moe-mma-fused-k128`) already took 11.589 ms for both fused projections and 25.226 ms for fixed-proposal verify + commit. It was measured in a separate daemon with the same GPU, KV capacity, input and graph configuration. This run establishes no incremental speedup for the offline transpose. The combined A/B does not assign independent gains to MMA, tile scheduling and WHT fusion.

## Numerical probe

Paired teacher forcing on the three golden cases included all 361 prompt and reference-continuation positions, chunk size 8. Mean KL was 0.008929, p95 0.042608, max 1.013842; top-1 agreed on 358/361. The three disagreements occurred in `short_code` (158/161); `short_math` and `short_sky` had full top-1 agreement. The first fused variant accumulated across the entire K dimension. On the 75-position `short_math` probe, switching to 128-element partial sums improved top-1 agreement from 74/75 to 75/75 and p95 KL from 0.09274 to 0.05382. No broad quality or HTTP acceptance claim is made.

To isolate the storage conversion, replayed hidden outputs after 48 visits were compared bytewise by SHA-256 across layouts. SIMT on 8 prompt rows yielded `3d8ab1ed3d2b9d93acb9d4a02dc630385bdc4497a6de8049f0fa95d34c020e32` on both layouts. MMA on those rows yielded `2ddb0e3b95a21e3d0ef74dcc8f5c05287a467c4ef6c66a9cddea77cda4acc792` on both. All four outputs for 27 rows (prefill SIMT) matched.

Local evidence under `.runs/`: final A/B `20261130T135546.321183Z-forge-ab-1ac89f7c.json` / `20261130T135549.975356Z-forge-ab-85360b7d.json`; packed SIMT/MMA traces `20261130T135320.312525Z-forge-profile-97876df5.json` / `20261130T135316.683661Z-forge-profile-d6c569f0.json`; golden KLD `20261130T135325.462340Z-weights-kld-eeaa3a77.json`; raw-layout control `20261130T135249.229659Z-forge-ab-601fcd6f.json` / `20261130T135256.764606Z-forge-profile-5f6f564b.json`. The experimental checkpoint is on the execution host at `/home/xzq/models/flint-experiments/moe-nk/Maxrio--Inkling-2-Mini-exl3--3.3bpw`. The resident Forge daemon was restored to the original checkpoint.
