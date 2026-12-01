# Raw EXL3 MMA: input WHT reuse, trellis loads and router sensitivity

RTX 5080, driver 580.105.08, original Inkling 2 Mini EXL3 3.3 bpw weights, DFlash 2, NVFP4 full KV. Timings use Forge CUDA Graphs, short_math step 1 (L=27, T=8), 3 warmups, 5 groups of 10 interleaved A/B pairs. A and B emitted the same tokens. The reference is the [K=128 fused MMA prototype](2026-11-30-moe-mma-roadmap-prototype.md).

## Paired latency

| A → B | Fixed-proposal verify + commit | Merged round + commit |
|---|---:|---:|
| Fused input WHT → precompute per routed row | 25.199 → 24.978 ms | 27.508 → 27.288 ms |
| Precompute → precompute + direct 32-bit word load per active lane | 25.056 → 24.475 ms | — |
| Fused reference → combined candidate | 25.213 → 24.426 ms | 27.541 → 26.742 ms |

The separate input WHT writes FP16 to preallocated scratch and reuses the transformed row across 18 output panels. The output WHT and chunked MMA arithmetic are unchanged. Direct contiguous word loads remove the four warp shuffles used to redistribute aligned uint4 loads. Nsight Systems sums across both projections and all visits: 11.636 ms fused; 11.234 + 0.154 ms with input preparation; 10.667 + 0.153 ms with preparation and word loads. Each change independently had max absolute logit difference zero versus its predecessor on all 361 golden-suite positions.

Saved candidate `moe-raw-k128-prewht-word`. To build this arithmetic on the original checkpoint enable CMake option `FLINT_RAW_MOE_MMA`. The execution host was restored to OFF; raw checkpoints default to the SIMT path. Paired captures: `.runs/20261130T140627.201678Z-forge-ab-2d30158b.json`, `20261130T140932.678839Z-forge-ab-7e64ef4e.json`, `20261130T141020.596602Z-forge-ab-77b85c1f.json`, `20261130T141017.527758Z-forge-ab-7e8eaec3.json`.

## NCU, visit 0

NCU 2025.3.1, graph-node kernel replay, 33 passes, cache-control all, unmodified clocks, KV capacity 4096. Projection-only metrics in gate_up / down order:

| Metric | Original fused | Combined candidate |
|---|---:|---:|
| Duration (µs) | 163.33 / 83.90 | 149.44 / 77.34 |
| DRAM throughput, % sustained peak | 34.3 / 33.2 | 37.7 / 36.0 |
| Long scoreboard, % active warp cycles | 57.6 / 57.1 | 62.7 / 62.2 |
| Long-scoreboard PC samples at the first shuffle consuming trellis words | 95.2% / 92.8% | 94.6% / 93.3% |

The word-load change reduced ordinary graph latency. Weight-load dependency still dominates this stall-sampling category. Its percentage measures a share of warp cycles, not milliseconds saved. Remote reports are `.forge/profiles/raw-mma-k128-visit0-all-g1-1796047524068684098.ncu-rep` and `.forge/profiles/raw-mma-word-visit0-all-g1-1796047952501494282.ncu-rep`.

## Numerical trace and intervention

Replayed all 161 short_code positions (including the prompt), teacher-forced in chunks of eight, eager execution. All indices below are zero-based. Traced SIMT and MMA reproduce the earlier uninstrumented mean KL (0.0064611) and three top-1 disagreements. The three positions have bit-identical normalized input and identical routing at visit 0. After canonicalizing grouped rows by routing slot, visit-0 gate_up outputs already differ in 1,723 / 1,686 / 1,725 of 18,432 BF16 elements respectively (max absolute difference 0.0078125 in each).

| Position | First visit with different expert set | Visits with a different set | KL, normal → pinned | Top-1 with reference IDs |
|---:|---:|---:|---:|---|
| 61 | 31 | 5 | 0.02983 → 0.00090 | matches |
| 97 | 18 | 4 | 0.03503 → 0.01013 | differs |
| 123 | 23 | 6 | 0.02177 → 0.00160 | matches |

An isolated diagnostic reran MMA on the entire sequence, forcing the reference top-8 expert IDs and slot order at every visit, recomputing weights from the candidate's own logits. The SIMT self-pin control gave zero logit difference. Under ordinary MMA routing, 159/161 positions changed expert set at least once. Pinning reduced mean KL to 0.0010143 and maximum KL from 0.06440 to 0.01328; positions 79 and 132 acquired new top-1 disagreements, leaving 3/161 overall. The intervention measures the combined downstream effects of routing throughout the causal history. Evidence and diagnostic source: `.runs/20261130T141336.563632Z-moe-wht-route-probe-1a61f5ae.json`.

A separate experimental candidate `moe-raw-k128-wht-word-residual` precomputes the FP16 residual of the input WHT rounding and applies a second MMA to it per tile. Verify + commit increased 24.420 → 25.006 ms. Compared to SIMT on all 361 golden positions, p95 KL improved from 0.04261 to 0.03324, but mean KL increased from 0.00893 to 0.00908 and top-1 fell from 358 to 353 matches. Retained the single-MMA word-load candidate. Evidence: `.runs/20261130T141048.538140Z-weights-kld-56b03534.json` and `.runs/20261130T141051.602883Z-forge-ab-a46011e7.json`.
