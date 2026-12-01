# Ordered gate reductions and the MoE accuracy gap

On the RTX 5080, the [fast raw-checkpoint candidate](2026-11-30-moe-80-sol.md) reached 80% whole-MoE SOL but exceeded the operator's BF16 output error limits. This round kept the original fixture, thresholds, weights, and production router in the ordered experiments.

## Where the error becomes visible

The ablation fixed the real layer-0 fixture's top-8 IDs, routing weights, SwiGLU and intermediate BF16 casts. All projections used the same FP32 butterfly rotation. Each row below changes only the inner dot indicated from padded-reference FP32 to FP64.

| FP64 dot substitution | Final max absolute error | RMSE | Differing BF16 outputs / 9,216 |
|---|---:|---:|---:|
| None | 0.015625 | 0.0002154 | 24 |
| Gate only | 0.0625 | 0.0007447 | 45 |
| Up only | 0.015625 | 0.0002178 | 24 |
| Down only | 0.0078125 | 0.0001377 | 22 |
| Gate, up and down | 0.0625 | 0.0007274 | 44 |

Gate differed at only 11/36,864 intermediate BF16 elements, across 11 distinct row-panels. Exact-order gate with compensated tensor-core up/down passed the real fixture numerically (max 0.0078125, RMSE 0.0001549). Its synthetic numerical comparison passed as well, but the isolated executable's VRAM teardown delta was +2 MiB. The mixed projection took 7.968 ms per complete MoE round. Co-issuing gate SIMT warps and up MMA warps across the same CTA pool failed to improve on separate kernels.

We also replayed layer-0 inputs from short_sky and short_code. In a high-precision simulation, a cutoff of 0.002 BF16 ULP from a rounding midpoint selected 40–60% of gate/up/down weight panels and still missed differences. Using the single-FP16 input approximation, every weight panel contained at least one BF16 discrepancy for each of the three samples. Sparse *element* differences need not imply sparse 128-column WHT-panel work. A narrower, gate-only activation-risk screen could meet the final fixture's numerical gate in simulation by revisiting 21% of gate panels; that number excludes the cost of producing the initial high-precision result and is not a measured speedup.

## Exact FP32 loop

Forge ran the short_math fixed proposal at step 1, L=27, T=8 and summed all 48 router-through-weighted-accum wall intervals. A warp lane owns two output columns that share a contiguous EXL3 trellis record. It extracts both weights locally and accumulates along K in the four ordered FP32 slices. Sorting the internal work queue leaves the public grouped tensors, router and accumulation order intact.

| Experiment | Complete MoE wall |
|---|---:|
| Previous paired FP32 implementation | 16.035 ms |
| Assign a pair of columns and its trellis words to each lane | 8.849 ms |
| Eliminate dynamically indexed local prefetch arrays and broadcast activations in-warp | 7.918 ms |
| Express the column pair as two independent scalar FP32 FMAs and simplify window extraction | 7.139 ms |
| Dispatch expert tiles by bitrate, then decreasing row count | **6.773 ms** |

Saved candidate `moe80-jobrank-bit`. Its captured graph visited 646 even and 645 odd experts after within-visit deduplication. Including the router, it processed 4,225,031,424 logical bytes, a 4.401 ms floor and **64.98% SOL**. On all 361 golden-suite teacher-forced positions, maximum absolute logit difference from `phase-a-accepted` was zero. The complete wall budget for 80% on those routes is 5.501 ms. No default build setting or checkpoint changed.

Two rejected experiments clarify the next screening boundary. On-the-fly staging to compare equally warmed weight buffers gave 6.036 ms for the two projections with a raw copy and 6.122 ms with aligned column-pair word planes; the staging kernels were excluded in both numbers. A shared decode LUT and forcing whole-row activation register loads both regressed latency. A compact two-/four-row specialization (`moe80-small-dynamic24`) passed both standalone synthetic and real operator executables, including zero teardown delta, but its projections alone took 7.731 ms.

The audit, diagnostic source, route census, exact candidate source, profile links, KLD and NCU results are in `.runs/20261130T160936.326064Z-MoE-ordered-arithmetic-optimization-5dddad38.json`. The mixed numerical probe is in `.runs/20261130T154330.475133Z-isolated-MoE-ops-comparison-a25246b0.json`; compact operator acceptance is in `.runs/20261130T160931.962605Z-MoE-compact-ordered-GPU-ops-1a0a6d02.json`.

## Compensated MMA and reproducible profiling

`bin/forge profile --moe --case short_math --candidate NAME` now measures the graph and counts the candidate's actual routing in a second, untimed replay. The denominator includes the inter-kernel gaps within each MoE visit. The two replays must agree on all verified and emitted IDs. The candidate and resident Forge host must include the optional route-capture diagnostic. The rebuilt fast candidate `moe80-profile-ready` gave zero logit difference versus `moe80-b4-release` on all 361 positions. Three captures on each fixture reproduced its earlier even/odd expert counts. The new tool measured 80.07–80.22% on short_math, 81.64–81.72% on short_sky and 81.29–81.37% on short_code. This is still the fast candidate with the known operator tolerance failure.

A different candidate split each input into a leading FP16 term and a scaled FP16 residual. Each group contains at most four token rows. The other four MMA columns carry the residual. Twelve contiguous K segments accumulate in order; inside each segment the kernel adds groups of up to eight K tiles in FP32. Against the original numerical oracle, `moe80-canonical-12x8` produced max error 0.015625 and RMSE 0.0002291. Both its synthetic and real operator test executables passed with zero VRAM teardown delta. Four K segments or shorter inner sums did not pass the same real fixture. Operator archive: `20261130T162148.866573Z-MoE-canonical-split-GPU-ops-7eb1564f.json`.

Computing the same ordered segments in registers and compacting the B fragments improved short_math from 6.903 to 5.709 ms. Candidate `moe80-tight0w4g8` gave zero maximum absolute logit difference versus `moe80-canonical-12x8` over all 361 golden positions. The unchanged synthetic and real operator executables were directly verified on `moe80-canonical-12x8`; the following performance measurements are on `moe80-tight0w4g8`.

| Case | MoE wall median (ms) | Observed SOL, three captures |
|---|---:|---:|
| short_math | 5.709 | 76.96–77.13% |
| short_sky | 6.444 | 78.79–78.96% |
| short_code | 6.220 | 78.80–78.88% |

Short_math had 649 even and 641 odd expert instances, with a 4.3959 ms logical floor. Its 80% budget is 5.4948 ms. Enlarging or shrinking the CTA, merging adjacent row groups inside a CTA, splitting K across a two- or four-block cluster, preloading activation fragments for the next segment and folding gate WHT/SwiGLU/down preparation directly into an output-panel CTA each failed to improve the best compact-fragment measurement. No change to the numerical limits was used for these comparisons.

The prototype that attempted to combine group construction and input WHT failed during integration. Generated experiment source omitted the grouping initialization. Forge exited and the GPU driver subsequently reported recovery action Reset. The orphaned profiler session was closed and the device had no remaining users. Device-only reset was reported unsupported and Forge could not restart on the affected host. This experiment is excluded from all measurements; its failed patch was confined to temporary candidate generation. The working tree keeps the normal grouping call.

### Post-capture analysis

The three independent time traces per case from each implementation were exported again after the GPU became unavailable. The reconstructed sum over 48 visits agreed with every archived Forge wall time. For short_math, the median gate/up projection grew from 3.2222 ms on the fast MMA path to 3.4139 ms on tight0w4g8; down grew from 1.6841 to 1.7146 ms. Input preparation added 0.0237 ms; inter-kernel gaps added 0.0015 ms. The gate/up differences for short_sky and short_code were +0.1863 and +0.1335 ms. Case medians use their own observed routes, so they localize time but do not isolate a single cause.

Across 54 screenings with the same logical byte count and emitted IDs as tight0w4g8, the lowest observed gate/up, down, and remaining-interval times were 3.3397, 1.7143 and 0.5725 ms, on different captures. Even adding those individual minima gives 5.6264 ms (78.13% SOL). This is a counterfactual comparison across screened variants, not a measured combined kernel or a hardware limit.

Next gate/up hypothesis: group four contiguous K-tile words per active lane within each twelve-tile canonical segment, preserving the reduction order. Four real gate/up tensors spanning both expert bitrates round-tripped byte-for-byte through an independent address checker (2,156,544 uint32 words); the representation took the same number of bytes. Offline sm_120a compilation produced 128-bit global loads. A GPU throughput claim still requires matched staging, numerical checks and end-to-end Forge timing. Measurement and probe source: `.runs/20261130T170930.523401Z-MoE-offline-gap-and-gate-layout-audit-1be9b7dd.json`.

## Packed weights and fused group construction after GPU recovery

On base `0bb5a60`, Forge measured `moe80-packed-group-wht` on the RTX 5080 with driver 580.105.08, CUDA 13.0.88, C1, NVFP4 full KV, 173568-token capacity and a fixed DFlash proposal at step 1, T=8. Each capture includes all 48 intervals from router projection through weighted output. The logical byte count comes from an untimed replay of that candidate's routes. The golden workload file SHA-256 is `2f76d3d0c348b3583fdfd9ba128f7d3c222fb65592acacaf035e4e2959695ac5`.

| Case | Even / odd expert instances | Floor (ms) | Wall median (ms) | SOL median | Observed SOL range | Captures |
|---|---:|---:|---:|---:|---:|---:|
| short_math | 649 / 641 | 4.3959 | 5.4869 | 80.115% | 80.011–80.175% | 5 |
| short_sky | 722 / 766 | 5.0799 | 6.2124 | 81.770% | 81.718–81.807% | 3 |
| short_code | 720 / 720 | 4.9059 | 6.0020 | 81.739% | 81.725–81.743% | 3 |

The packer transposes expert trellis words without changing the bitrate or the twelve K reductions. Within a K segment each active lane loads four consecutive K-tile words for gate/up and two for down. Selecting the raw or packed specialization at launch reduced the dual-layout implementation from 5.685 to 5.578 ms on short_math. A flattened warp grid for input and activation preparation reached 5.550 ms. The final input kernel uses CTA 0 for group construction. Other CTAs independently read token-major router slots and prepare the activation in slot order. The gate/up projection reads the grouped-row-to-slot map. Across 24 synthetic route patterns spanning T=1 to 8, the independent checker verified the permutation, tile ranges, activation bits and allocation guards.

Against the compensated raw-layout baseline on identical short_math routes, complete wall fell from 5.704 to 5.487 ms. Gate/up fell from 3.417 to 3.292 ms. Group construction plus input preparation fell from 0.154 to 0.079 ms. Down moved from 1.711 to 1.709 ms. The median margin below the 5.494842 ms budget was 7.9 µs. The four alternative physical output-tile orders screened at 5.673–5.765 ms. Changing WHT ownership to four contiguous channels per lane failed the real operator limit at max error 0.0625.

The saved candidate passed synthetic and real operator checks with zero VRAM teardown delta. The real `moe.y` fixture had max absolute error 0.015625 and RMSE 0.00022908. Against the unfused compensated implementation on the same packed weights, all 361 teacher-forced logit vectors matched exactly. Against the packed-layout canonical SIMT reference, top-1 agreed on 353/361 positions with mean KL 0.0087055 and max KL 0.88148. All 11 performance captures passed the emitted-token golden check. This round measured MoE verify latency and operator accuracy. The candidate is saved as an experiment, with serving promotion open.

The remote experiment is under `.forge/experiments/moe80-packed-group-wht/` in the project workspace. It contains its own Forge candidate registry, compatible host, reference module and `moe_gate_k12_down_k6` safetensors checkpoint. The saved module SHA-256 is `2dd4a0bc56fcb95ab28bf08e459fce286cddc857019c553cd5d1e2cc60b6f583`. The regular Forge session was restored with its original checkpoint.

Local reproduction assets are in `.runs/`. The source patch `moe80-packed-group-wht.patch` applies to a clean checkout of `0bb5a60`. In an isolated dev workspace configured for that checkout, use `bin/weights repack --out <new-parent>/<original-model-basename>`, `bin/forge start --path <packed-dir> --kv-seq-len 173568` and `bin/forge profile --moe --candidate current --case short_math`. Keeping the original model basename selects the existing golden directory.

| Artifact | Run ID |
|---|---|
| Repeated Forge timings and both teacher-forced comparisons | `20261201T022014.080800Z-forge-repeated-complete-MoE-on-5080-bf01095c` |
| Fused kernel and both operator tests | `20261201T021755.047879Z-forge-grouped-WHT-fusion-ff68c9db` |
| Per-stage timings | `20261201T022230.839138Z-packed-complete-MoE-stage-medians-281797e2` |
| Forge save and source snapshot | `20261201T022146.811526Z-forge-save-packed-MoE80-alternative-f95a64b5`, `20261201T022214.629289Z-packed-complete-MoE-source-snapshot-41ec5f48` |
