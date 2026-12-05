# Cluster-Free Single-Pass `BlockResidual`, `MsgGate` Padding & 16-Split Drafter SWA · 2026-12-05

**Summary**: Screening KLD-gated relaxed-order and hardware fast-math decode transforms on RTX 5080 revealed that Inkling 2 Mini's 48-visit 3×-looped Top-8 MoE is sensitive to 1-ULP target perturbations (relaxed RMS trees, fast SwiGLU, and 21-split target SWA all exceeded the `< 1e-3` KL gate at `0.0055–0.0491` mean KL while offering minimal isolated speedups). Keeping only the three clean, **0.0-KL** wins—a **cluster-free single-pass register-resident `BlockResidual`** (`0.520 → 0.430 ms`, **−89.8 µs**), **`MsgGateUpMix` shared-stride padding** (`−3.0 to −4.7 µs`), and **16-split drafter SWA** (`−8.5 µs`)—saved **56–74 µs/round** in Forge with **0 B spills**, passed **7/7** BF16 GPU gates + **3/3** FP8 checks + **6/6** HTTP canaries, and improved production `agent48` paired server TPOT by **−0.540%** (`11.41 → 11.34 ms/round` pooled, **441.5 tok/s** pooled / **691.5 tok/s** peak, **48/48** `tool_calls`).

**Conditions**: One NVIDIA GeForce RTX 5080 (`sm_120a`, 84 SMs, 960 GB/s GDDR7, CUDA 13.0.88, driver 580.105.08), base `76f7b79` (`mega-base` / `@prefill-r2-*`), segmented EXL3 3.3 bpw target + block-128 FP8 drafter/unembed, NVFP4 Full KV, BF16 SWA/drafter KV, DFlash 2 width 8, CUDA Graphs, default 2,048-token prefill chunks, 0 GPU snapshots, 512 MiB reserve (`max_context = 265,536`).

---

## 1. Module Screen & Numerical Findings

| Module | Decision | Isolated 4K effect | Numerical / KLD finding |
|---|---|---|---|
| **BlockResidual** (`engine/src/ops/loop_res.cu`, `inkling2_forward.cpp`) | **Kept** cluster-free single-pass kernel (128 thr/query/token, 768 B SMEM, exact baseline reduction order) | `0.5196 → 0.4298 ms` (**−89.8 µs**) | **0.0 KL** (100% Top-1); relaxed RMS tree reached `0.327 ms` but failed golden at `0.00551` mean KL |
| **MsgGate** (`engine/src/ops/small_bf16.cu`) | **Kept** shared-stride padding only | `0.3592 → 0.3545 ms` (**−3.0 to −4.7 µs**) | **0.0 KL**; 12 down splits regressed `+17 µs` in isolation (prior Track A gain was router jitter); 36-tile RMS exceeded KL gate |
| **SWA** (`engine/src/ops/dflash2.cu`) | **Kept** 16 drafter splits; restored target 16 splits & exact math | Draft SWA+Combine `0.0796 → 0.0711 ms` (**−8.5 µs**) | **0.0 target KL**, passed `dflash2-golden`; target 21 splits hit `0.0491` mean KL on 64-pos `T=8` Django tail |
| **Decode fast activations** (`PrepareFragments<1152>`, `Dense Gate`, `Route`) | **Dropped all three** | `PrepareFragments` `−4 µs`; `Gate`/`Route` neutral | Fast `PrepareFragments<1152>` SwiGLU hit `0.00610` golden mean KL |

`ptxas` (`20261205T050328.040052Z-forge-ptxas-fe382da0.json`): **0 B spill stores and 0 B spill loads** across all 71 inspected entry points (`BlockResidual` 56/72/96/124 regs for 1–4 blocks, 170 generic; `MsgGate` 48/40/26; SWA target 125, draft 119).

---

## 2. Forge Timing, Profile & KLD (`kld-decode-v1` vs `mega-base`)

### Interleaved Forge A/B (3 rounds × 12 iterations, matching emitted tokens)

| Mode | Context | `mega-base` (ms) | `kld-decode-v1` (ms) | **B − A** |
|---|---:|---:|---:|---:|
| Fixed | 27 | 9.2556 | 9.1910 | **−64.6 µs** |
| Fixed | 4,096 | 10.3091 | 10.2489 | **−60.2 µs** |
| Fixed | 55,232 | 11.0770 | 11.0208 | **−56.2 µs** |
| Merged | 27 | 10.0716 | 10.0128 | **−58.8 µs** |
| Merged | 4,096 | 11.5216 | 11.4477 | **−74.0 µs** |

Matched 4K `forge profile` (`7a88c427` → `d1012e09`): total GPU kernel time fell `10.5076 → 10.4243 ms` (**−83.3 µs**) fixed and `11.6756 → 11.6001 ms` (**−75.5 µs**) merged, matching the **−74.0 µs** E2E delta 1:1 while `GroupedMoeMma` moved only 5.8 µs (`5.5638 → 5.5580 ms`).

### KLD Gates (`weights kld`, `mega-base` vs `kld-decode-v1`)

| Suite | Positions | Mean / p95 / Max KL | Top-1 | Nonfinite | Archive |
|---|---:|---|---:|---:|---|
| Golden (`--all-positions`) | 361 | **0 / 0 / 0** | **100%** | 0 | `20261205T050408.688080Z-weights-kld-5927492c.json` |
| `django__django-11099` (`--continuation 64`, EOS at 55) | 55 | **0 / 0 / 0** | **100%** | 0 | `20261205T050422.636581Z-weights-kld-56b47ade.json` |

---

## 3. Full Acceptance & Production HTTP Benchmarks (`@kld-decode-*` vs `@prefill-r2-*`)

- **Acceptance**: `dev check --local` passed; clean release build (`7e456369`); **7/7** BF16 GPU gates passed (`ctest` 12/12, `ops-golden`, `e2e-golden`, `runtime-golden`, `dflash2-golden`, `forge-host`, `server` — `14807a70`); **3/3** FP8 GPU checks passed (`233f8d3f`); `/ready` `max_context = 265,536` (`0d726611`); **6/6** HTTP canaries passed (`3855ab4a`).
- **Paired HTTP comparisons (zero warnings)**:

| Suite | Finish reasons | Server decode (pooled / med / peak) | Server TPOT ms/rnd (pooled / med) | Tok/rnd (pooled / med) | Paired Δ decode [95% CI] | Paired Δ TPOT [95% CI] | Paired Δ prefill ms [95% CI] |
|---|---|---:|---:|---:|---:|---:|---:|
| **`agent48`** (`df8da327`) | 48/48 `tool_calls` | **441.5 / 436.0 / 691.5** | **11.34 / 11.40** | 5.01 / 4.90 | **+0.702%** `[+0.13, +1.22]` | **−0.540%** `[−0.57, −0.51]` | +0.355% `[+0.32, +0.40]` |
| **`agent`** (`85e258c9`) | 12/12 `tool_calls` | **423.5 / 407.2 / 563.7** | **11.49 / 11.30** | 4.87 / 4.73 | **+0.628%** `[+0.51, +0.77]` | **−0.618%** `[−0.76, −0.50]` | +0.227% `[+0.20, +0.25]` |
| **`short`** (`4e0f1159`) | 9/9 `length` | **426.0 / 423.6 / 596.3** | **10.56 / 10.57** | 4.50 / 4.50 | **+0.812%** `[+0.67, +0.95]` | **−0.684%** `[−0.73, −0.65]` | +0.092% `[−0.06, +0.29]` |

Client-side `agent48` (`@kld-decode-agent48`, 1,325,569 prompt tokens, 16,930 completion / 16,882 post-first tokens in 3,373 rounds): **9,725.6 tok/s** pooled prefill, **461.8 tok/s** pooled decode (**498.0** median), **480.7 tok/s** Q4 decode (**516.7** median), **174.01 s** suite wall time. Paired compares: `c8448612` (`agent48`), `391d9343` (`agent`), `fe6e269c` (`short`).
