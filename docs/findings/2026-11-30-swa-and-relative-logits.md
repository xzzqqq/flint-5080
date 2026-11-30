# BF16 sliding-window decode and relative-logit projection

Implementation `3dc0f69` on `fd31b3a`. RTX 5080 (`sm_120a`, driver 580.105.08), CUDA 13.0.88. Inkling 2 mini EXL3 3.3 bpw, NVFP4 Full KV and BF16 SWA KV, DFlash 2 width 8, CUDA Graphs.

## SWA screening

On the same RTX 5080, Forge compared `swa-before-fd31b3a` with `swa-bf16-mma-screen` on `short_math`, merged DFlash step 1, CUDA Graphs, four warmups per candidate and 3 × 12 interleaved pairs. The candidate uses BF16 MMA with FP32 accumulators for QK and PV in both eight-token SWA paths. PV rounds the unnormalized softmax weights to BF16.

| Context | Baseline median | Candidate median | Emitted tokens (both) | A/B archive in `.runs/` |
|---|---:|---:|---:|---|
| 27 | 35.665 ms | 35.691 ms | 5, identical IDs | `20261130T103938.795686Z-forge-ab-3df47210.json` |
| 55,232 | 40.005 ms | 39.823 ms | 8, identical IDs | `20261130T104139.750684Z-forge-ab-a4e52f51.json` |

At 55,232 tokens the paired single-round Nsight captures measured Target SWA at 1.505 → 0.918 ms, Draft SWA at 0.413 → 0.084 ms and their combined reduction kernels at 0.070 → 0.070 ms. MoE `GroupedGemmSmall<4>` increased from 18.905 to 19.667 ms in these captures. The capture did not isolate the cause of the MoE timing change. Capture summaries are `20261130T104149.903773Z-forge-profile-f6c38235.json` and `20261130T104153.907889Z-forge-profile-01487fa5.json` in `.runs/`.

## Relative-logit projection screening

With the BF16 SWA candidate as the A side, `swa-rel-gemm-screen` issued one cuBLAS GEMM per visit for the shared relative-logit projection. The diagnostic matched-reduction mode retains its eight-row path. On the same RTX 5080 and merged step-1 protocol (3 × 12 interleaved pairs), median latency fell from 35.657 to 34.290 ms at 27 tokens and from 39.748 to 38.401 ms at 55,232 tokens. Both candidates emitted the same IDs for each case. At 55,232 tokens the projection went from 1,152 kernels / 1.133 ms to 48 kernels / 0.084 ms, with 4,359 → 3,255 kernels for the round. Isolating just the projection change on the SWA screening binary produced zero maximum logit difference across all 288 golden positions (`20261130T111742.931317Z-weights-kld-b5dcd9a1.json`).

Forge archives in `.runs/`: `20261130T104634.667481Z-forge-ab-9481a2a7.json` (long A/B), `20261130T104642.093933Z-forge-ab-d8d176a7.json` (short A/B), and `20261130T104638.755104Z-forge-profile-2475e81c.json` (long candidate profile).

## Verification and numerical reference

The first GPU acceptance run failed strict AR/verify parity in diagnostic mode and exact rollback of three accepted tokens across the SWA ring boundary. The production kernel now covers bounded blocks of two through eight tokens, with splits anchored to absolute key tiles. Diagnostic matched reductions retain the common SIMT target path at all verify widths. The new target test checks all eight causal rows, GQA heads and sink mass against an analytical result across a ring wrap. The existing draft test exercises bidirectional block visibility and wrapping.

GPU acceptance covers all seven groups, including exact wrapped rollback for zero, three and eight accepted rows, 288/288 matched-reduction AR/speculative tokens, and teacher-forced reproduction of all 288 production speculative tokens. Both MMA instantiations have zero spill bytes. The BF16-reference golden suite (288 positions) measured mean KL 0.002742, p95 0.011775, maximum 0.060873 and 286 top-1 matches. The prior build measured 0.003176 mean KL and 285 matches on this fixture.

The long-context check used the same BF16 reference DSO and identical reference-generated continuations as the preceding NVFP4 optimization (`--suite agent --continuation 256 --chunk-size 8`). All evaluated logits were finite. Relative to the previous build, aggregate mean KL rose by 7.3% and one additional position changed top-1.

| Agent continuation | Positions | Previous mean KL | Candidate mean KL | Previous / candidate top-1 matches |
|---|---:|---:|---:|---:|
| Django | 55 | 0.000830 | 0.000832 | 55 / 55 |
| xarray | 73 | 0.003180 | 0.003420 | 71 / 71 |
| Flask | 256 | 0.001271 | 0.001495 | 254 / 253 |
| Requests | 256 | 0.001256 | 0.001228 | 255 / 255 |
| All | 640 | 0.001445 | 0.001551 | 635 / 634 |

Candidate p95 / max KL were 0.008131 / 0.082641, compared with 0.007748 / 0.066868 previously. KLD archives: `20261130T105821.729780Z-weights-kld-60dbd8f5.json` and `20261130T110847.986205Z-weights-kld-628a987b.json`. Both used candidate SHA-256 `a72980da4e302bc334862d56322a8e8613e00930648cdcd5a6fee7f08937c793` and reference `cfc87b500344`. A separate first screen against the production NVFP4 parent (`20261130T105124.780074Z-weights-kld-f7018d39.json`) measured 0.002498 mean KL across the golden suite.

## HTTP acceptance

Each performance suite started with a fresh server on remote loopback. Production settings matched the previous build, including 181,568 tokens of context, zero prefix snapshots and a 512 MiB reserve. Short used one warmup and three measured requests per case. Agent used one cold request per case. All six canaries passed, and the separate temperature-1 short smoke completed with seed 5080.

| Suite / case | Prompt tokens | ms/round | Decode tok/s | Emitted / round | Accepted drafts / round | Est. round SOL |
|---|---:|---:|---:|---:|---:|---:|
| short_chat | 63 | 35.09 | 163.22 | 5.73 | 4.82 | 25.1% |
| short_debug | 273 | 35.02 | 127.56 | 4.50 | 3.57 | 25.3% |
| short_review | 1,091 | 35.02 | 109.78 | 3.71 | 2.71 | 25.7% |
| Django | 10,817 | 36.55 | 131.82 | 4.82 | 3.91 | 25.0% |
| xarray | 16,937 | 36.72 | 159.51 | 5.86 | 4.90 | 25.0% |
| Flask | 27,320 | 36.08 | 98.12 | 3.54 | 2.57 | 25.7% |
| Requests | 55,232 | 37.03 | 142.52 | 5.28 | 4.30 | 25.8% |

SOL uses the model's short_math weight-traffic estimate, adjusted for visible KV at each prompt length and divided by measured TPOT. Actual expert traffic varies by round. For agent HTTP responses, all four tool names and parsed argument payloads matched the previous build. Django, xarray and Requests also matched reasoning and visible content. Flask changed its explanatory text and emitted 132 tokens versus 130 previously.

| Comparison (candidate / baseline, paired case geomean) | Short ms/round | Short tok/s | Agent ms/round | Agent tok/s |
|---|---:|---:|---:|---:|
| Previous production | 0.9651 [0.9552, 0.9747] | 1.0464 [1.0358, 1.0645] | 0.9436 [0.9378, 0.9518] | 1.0688 [1.0544, 1.0810] |
| Frozen Tier 3 | 0.9476 [0.9245, 0.9683] | 1.0661 [1.0328, 1.1223] | 0.7671 [0.6783, 0.8447] | 1.2608 [1.0615, 1.5269] |

Brackets give the 95% case-bootstrap interval. Each of the seven cases improved in both metrics against both baselines. Tier 3 advertised max context 181,596; its longest request used 55,232 tokens. Relative to the previous build, agent client E2E was 1.0014× and prefill 1.0027×. The decode improvement has little effect on E2E for these prefill-dominated cold requests.

### Reproduction records

Local `.runs/` archives for implementation `3dc0f69`:

- Workload SHA-256: short `a5d139bf5b7313668bf8681ef024691b528f521cf9eeb4dec7cd585f2c36c7cd`, agent `b2a965a6fa3eafb90b218ac5613c6d4c499146d0b78c2330dcf3332fe7afc674`.
- HTTP canary `20261130T110902.465801Z-bench-run-dfec0793.json`, short `20261130T110927.076872Z-bench-run-a6826528.json`, agent `20261130T111339.482456Z-bench-run-b56929ac.json`, temperature-1 smoke `20261130T111345.344920Z-bench-run-5b8ae3be.json`.
- HTTP comparisons against previous production: `20261130T110927.297759Z-bench-compare-fe54a602.json`, `20261130T111339.686694Z-bench-compare-02e60fd6.json`. Against frozen Tier 3: `20261130T110927.224113Z-bench-compare-84d77fa0.json`, `20261130T111339.620207Z-bench-compare-4347b1b1.json`.
- Local acceptance `20261130T105921.709436Z-dev-check-dd502fca.json`, release build `20261130T105502.467773Z-dev-build-bccb4e92.json`, ptxas `20261130T105515.044577Z-forge-ptxas-aad7e6db.json`.
- Final seven-group GPU acceptance `20261130T111730.610690Z-dev-check-5e29d337.json`. The resident NVFP4 Forge host was restored with its existing baseline and the accepted candidate saved as `phase-a-accepted` (`20261130T111737.800278Z-forge-run-dd26d721.json`).
