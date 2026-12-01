# GroupedGemmSmall<4> on RTX 5080, verify visit 0

## Capture

Revision `0bb5a60`, production `engine/build/forward.so` SHA-256 `a72980da4e302bc334862d56322a8e8613e00930648cdcd5a6fee7f08937c793`, NCU 2025.3.1, driver 580.105.08. Forge used the real `short_math` prefix (27 tokens), baseline-frozen proposal, step 1, T=8, NVFP4 full KV, 450 MiB scratch. The capture host reserved KV capacity 4096 to leave room for NCU. One warmup preceded one measured verify graph replay. Profiling began at the CUDA profiler API range. NCU selected the first two matching graph nodes (visit 0 in forward order), both grid (36,64,4), block (128,1,1). Both captures matched the five checked golden tokens and accepted four proposals.

NCU used kernel replay, graph-node profiling, 33 passes and unmodified clocks. The two captures varied only the NCU cache-control setting. A separate Nsight Systems capture on the restored Forge daemon used its normal KV capacity of 173568 and the same case, proposal, candidate and graph. Visit 0 took 216.48 / 107.26 µs for gate_up / down. Across all 48 visits the respective kernel sums were 11.581 / 5.721 ms.

## Counters

| Per launch | gate_up, flush | down, flush | gate_up, retain | down, retain |
|---|---:|---:|---:|---:|
| NCU duration, µs | 223.90 | 114.18 | 220.70 | 111.10 |
| DRAM read / write, decimal MB | 52.71 / 0.88 | 26.37 / 0.00 | 33.12 / 8.47 | 0.85 / 0.67 |
| DRAM throughput, % sustained peak | 25.29 | 24.41 | 19.92 | 1.45 |
| L2 sector hit rate, % | 37.94 | 40.63 | 63.31 | 98.16 |
| Scheduler issue active, % active cycles | 48.72 | 48.75 | 50.22 | 50.69 |
| Long scoreboard, % active warp cycles | 35.47 | 37.12 | 19.89 | 16.42 |
| MIO throttle, % active warp cycles | 27.92 | 26.46 | 37.56 | 38.98 |
| Math pipe throttle, % active warp cycles | 1.29 | 1.34 | 1.43 | 1.55 |

DRAM byte counters are `dram__bytes_op_read.sum` and `dram__bytes_op_write.sum`. They count transfers at DRAM during the launch. Global stores may remain in cache. Retaining caches across NCU replay passes can greatly exaggerate reuse relative to a live graph.

## Source attribution

- At [the shared store in ExpandTile](../../engine/src/ops/exl3_linear.cu#L100), NCU's source-correlated actual / ideal shared wavefront counts were 15,925,248 / 3,981,312 for gate_up and 7,962,624 / 1,990,656 for down. This single STS source line accounted for every excessive shared wavefront in this metric in both cache modes. The four shared-load lines in the dot loop had actual = ideal.
- Under cache flush, 52% of the gate_up long-scoreboard samples were at [the shuffle consuming packed weights](../../engine/src/ops/exl3_linear.cu#L82), and 38% at [the first FFMA consuming input](../../engine/src/ops/exl3_linear.cu#L128). These are sampled waiting instructions, not a decomposition of wall time.
- For gate_up, 40.60M of 96.13M executed warp instructions mapped directly to ExpandTile lines 65–103 (excluding attribution to inline headers). The four dot-product FFMA lines accounted for 12.61M. Down had 20.35M and 6.30M respectively out of 48.95M. Instruction shares do not quantify time saved.
- First controlled experiment: change only the grouped-path shared tile layout to remove the store conflicts while preserving the read pattern and arithmetic order. Compare outputs bitwise, check source wavefronts again, and measure kernel and round latency outside NCU. The cost of empty CTAs remains unmeasured.

Remote captures are under `.forge/profiles/`: `moe-0bb5a60-visit0-all-g1-1796044725228626967.ncu-rep`, `moe-0bb5a60-visit0-none-g1-1796044742005675226.ncu-rep` and `flint-c23c2cb3bb5d4ad4a7fb36c1e0d5cc6f.1.nsys-rep`. Local Nsight Systems summary: `.runs/20261130T132002.360952Z-forge-profile-c541f1fa.json`. The temporary NCU processes reported a 142 MiB free-memory drop at module unload and exited. The restored Forge daemon passed the matched-case golden check.

## Grouped four-split shared layout A/B

Candidate `moe-small4-swizzled` uses the existing bank-swizzled tile for both the grouped dequant stores and dot loads. The reference was `phase-a-accepted`. The normal RTX 5080 verify graph used the same fixed `short_math` step-1 proposal at T=8. In five groups of 12 interleaved pairs after three warmups, verify plus commit median decreased from 32.218 to 31.933 ms (0.284 ms, 0.88%). All five group medians favored the candidate by 0.256–0.285 ms. Both emitted the same five tokens. A separate replay of the first eight prompt tokens through all 48 visits produced byte-identical [8,2304] FP32 hidden outputs (SHA-256 `3d8ab1ed3d2b9d93acb9d4a02dc630385bdc4497a6de8049f0fa95d34c020e32`).

Matched Nsight Systems sums over 48 visits were 11.642 → 11.459 ms for gate_up and 5.770 → 5.648 ms for down (combined −1.75%). At visit 0 the cold-cache NCU source-correlated shared-store wavefront ratio fell from 4:1 to 1:1 on both projections. The dot loads stayed at 1:1. MIO throttle fell from 27.9% to 19.1% for gate_up and from 26.5% to 18.1% for down. Long-scoreboard share rose to 45.0% / 46.3% of active warp cycles. NCU replay durations at this visit were 226.62 / 114.78 µs, versus 223.90 / 114.18 µs on the reference. End-to-end timing uses the interleaved graph runs above.

Evidence: Forge A/B `.runs/20261130T133211.801509Z-forge-ab-be93c08c.json`, Nsight Systems summaries `.runs/20261130T133203.609441Z-forge-profile-93b63b76.json` and `.runs/20261130T133207.165133Z-forge-profile-6e26f275.json`, remote NCU capture `.forge/profiles/moe-swizzle-visit0-all-g1-1796045533153072741.ncu-rep`.
