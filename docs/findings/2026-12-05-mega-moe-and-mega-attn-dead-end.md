# Persistent Mega-MoE & Mega-Attn Decode Exploration (Rejected Dead End) · 2026-12-05

**Verdict**: On Flint-5080's `T=8` DFlash 2 verify path (`sm_120a`, RTX 5080 16 GB), collapsing sublayers into bit-exact persistent megakernels (**Mega-MoE**, **Full Mega-SWA-Attn**, and **Half-Mega-Attn**) did not beat the existing independent CUDA-Graph + dual-stream kernels. All eight probe and prototype builds matched logits bit-for-bit (`0 / 0` max abs / RMSE, `0 B` VRAM loss), remained saved in Forge, and were reverted from `engine/`.

**Conditions**: One NVIDIA GeForce RTX 5080 (84 SMs, 64 MiB L2, 65,536 regs/SM, 100 KiB SMEM/SM, 960 GB/s GDDR7), CUDA 13.0.88, driver 580.105.08, base revision `76f7b79` (`mega-base`), production block-128 FP8 drafter/unembed + segmented EXL3 3.3 bpw target, NVFP4 Full KV, BF16 SWA/drafter KV, 65,536-position Forge arena, complete CUDA graphs, `T=8` fixed-proposal (and 4K merged for V4), 3 interleaved rounds × 12 iterations per A/B. Positive `B − A` is slower.

---

## 1. Why Megakernels Hit a Wall on `T=8` DFlash 2 Decode

Before coding, a 4K merged budget decomposition (`.runs/20261204T111536.636618Z-forge-profile-e985bbf4.json`, 11.227 ms Forge median vs 7.845 ms logical 960 GB/s floor = 69.9% SOL) already ruled out a **full-layer** persistent megakernel:

1. **Graph launch gaps are already small**: after Track A cut launches to `1,158` (and hid `~0.91 ms` via dual-stream overlap), total sequential CUDA Graph transition overhead is only **`~0.32–0.40 ms`** (`~0.35 µs/node`), cheaper than coarse software `grid.sync()` across 84 SMs.
2. **Intermediate activations already fit in 64 MiB L2**: per-visit `T=8` intermediates are `< 3 MiB`; NCU shows `BlockResidualCluster` (0.59% DRAM), `MsgGateApplyNormSplit` (0.35% DRAM), and `RelClipLogits` (1.48% DRAM) are barrier/occupancy bound rather than DRAM bound.
3. **MoE vs SWA occupy incompatible hardware regimes**: `GroupedMoeMma` (`5.564 ms`, **88.7% SOL**) saturates `8 CTAs/SM × 64 regs = 65,536 regs/SM` with `0 B` SMEM, whereas `SwaDecodeMma` (`0.422 ms`, 34.7% SOL) runs at `125 regs` and `17.4 KiB` SMEM (`≤ 4 CTAs/SM`).

We therefore tested **two sublayer-aligned persistent designs** plus two isolating probes:
- **Mega-MoE** (`672`/`588` CTAs, `64`/`72` regs): pipeline `Gate/Up → PrepareFragments<1152> → Down` via per-tile completion counters.
- **Mega-Attn** (`336`/`252` CTAs, `≤ 128` regs, `17.4 KiB` SMEM union): collapse all 10 SWA sublayer launches into 1–2 persistent launches with KV-group cascading and `SWA ∥ O_gate` co-execution.

---

## 2. Complete Experiment Ledger

Every candidate compared against `mega-base` (A = `mega-base`, B = candidate; negative `B − A` is faster). All builds had `0 / 0` verify logit error (and matching draft probabilities/IDs on merged) and `0 B` VRAM loss.

| Candidate | Scope & design | `ptxas` (regs / SMEM / stack / spill B) | 27 fixed Δ | 4K fixed Δ | 55K fixed Δ | Key `.runs/` IDs |
|---|---|---|---:|---:|---:|---|
| `probe-ogate-swa` | Split `O_gate` onto `dual.aux()` ∥ `SWA/Full` (+144 launches) | 72/74r, 0, 0, 0 | `+203.8 µs` | `+16.9 µs` | `+36.4 µs` | `b6e060ef` / `73244983` / `a17bf3cb` |
| `probe-swa-reg112` | Cap `SwaDecodeMma<false/true>` at `__maxnreg__(112)` | 112r, 17,408 B, 0, 0 | — | `+14.0 µs` | — | `76546b4e` / `7a29c9c3` |
| `mega-moe-v1` | 672-CTA coop `GateUp+Prep1152+Down` (SMEM trellis to hold 64r) | 64r, 6,152 B, 0, 0 | `+315.6 µs` | `+252.6 µs` | — | `e3f76d11` / `3afd9544` / `a49085fb` |
| `mega-moe-v2` | 588-CTA normal `GateUp+Prep1152+Down` (reg trellis, OOL `Project`) | 72r, 16 B, **96 B**, 0 | `+607.3 µs` | `+508.1 µs` | — | `2dcdafe9` / `14d01497` / `870ac6c0` |
| `mega-swa-attn-v1` | 336-CTA 2-launch SWA Attn (static `blockIdx.x` + multi-queue CAS) | 123r, 17,416 B, 0, 0 | `+7,640.9 µs` | `+7,357.2 µs` | `+7,426.9 µs` | `f9985829` / `49b96ac0` / `62ef9ea0` / `9af1c5c9` |
| `mega-swa-attn-v2` | 336-CTA 2-launch SWA Attn (dynamic claim + max-shared carveout) | 124r, 17,416 B, 0, 0 | `+7,404.5 µs` | `+7,435.3 µs` | `+7,447.9 µs` | `cd3ac454` / `09a120a7` / `9ec7f0c4` |
| `mega-swa-attn-v3` | 336-CTA 2-launch SWA Attn (**single atomic ticket**, −320 launches) | 123r, 17,416 B, 0, 0 | — | **`+6.0 µs`** | — | `9b73e420` / `fa7ecb2c` / `9b1bb4f4` |
| `mega-swa-attn-v4` | **252-CTA** (default 64 KiB L1) **1-launch** SWA Attn (−360 launches) | 128r, 17,412 B, 0, 0 | **`−7.4 µs`** | `+36.7 µs` (`+38.8 µs` merged) | — | `0a88a9dc` / `8e72abb3` / `c6c685d0` / `e536a190` / `21a2d648` / `f81cdaf8` |
| `half-mega-attn-v1` | 48-visit `DenseMma` + last-split inline `FinishQkv`/`FinishConv` (−96 launches, SWA separate) | 96r / 80r, 2,048 B, 0, 0 | `+53.6 µs` | `+45.5 µs` | `+53.1 µs` | `ef93d121` / `bd444986` / `e6bf66e4` / `cf5dc832` |

---

## 3. Root-Cause Findings (Why Each Path Lost)

### 3.1 Probes: Overlap Exists, Registers Fit, Extra Launches Don't Pay
- **`probe-ogate-swa`**: Moving `O_gate` onto `dual.aux()` during `SWA` recovered `~187 µs` of overlap going from `L=27` (`+203.8 µs`) to `L=4,096` (`+16.9 µs`), proving SWA's underutilized DRAM/SM window can co-execute EXL3 Dense MMA—but adding +144 launches (`DensePrepare`/`DenseMma`/`DenseFinish` × 48) and shrinking Group A canceled the entire gain. At `55K`, competing with 336-CTA `Nvfp4DecodeMma` added `+36.4 µs`.
- **`probe-swa-reg112`**: `SwaDecodeMma<false>` and `<true>` both fit cleanly at `112 regs`, `17,408 B` SMEM, `0 B` stack, `0 B` spills at `+14.0 µs` 4K cost, providing 16 free registers for a 4-CTA/SM persistent dispatcher.

### 3.2 Mega-MoE: Zero Register Headroom Inside an 88.7%-SOL Kernel
- `GroupedMoeMma` already uses `64 / 64` registers (`8 CTAs/SM`, `0 B` SMEM) to sustain **88.7% SOL** across `5.564 ms`.
- Keeping the persistent Gate/Up + `PrepareTile1152` + Down kernel at 64 regs required staging the next trellis segment in `6,152 B` SMEM (`mega-moe-v1`: **`+252.6 µs`** at 4K).
- Relaxing to 72 regs (`588` CTAs, register-only `Project`) required out-of-line projection calls with `96 B` ABI stack (`mega-moe-v2`: **`+508.1 µs`** at 4K).
- Any inner-loop penalty inside a 5.56 ms, 88.7%-SOL projection outweighs the entire `0.089 ms` `PrepareFragments<1152>` kernel it tries to hide.

### 3.3 Mega-Attn: Multi-Queue Selection Tax, Then Register / L1 Carveout Tax
1. **Multi-queue CAS selection exploded (`v1`/`v2`, `231.1 µs/visit`)**: A `clock64()` per-CTA trace (`.runs/20261205T041711-mega-swa-v2-stage-trace.tsv`) on all 84 SMs (verified 4 active CTAs/SM) showed CTAs spent **205.49 µs/CTA selecting tasks** (`150.04 µs` returning `Idle`) while actual compute across all 7 stages totaled only `20.22 µs/CTA`.
2. **Single atomic ticket fixed scheduling (`v3`, `46.46 µs/visit`, `+6.0 µs` vs baseline)**: Replacing multi-queue polling with one monotonically ordered atomic ticket cut `MegaSwaAttn` by **−184.66 µs/visit** (`1.858 ms` + `0.087 ms` prepare = **`1.946 ms`** across 40 SWA visits vs `~1.95 ms` baseline, dropping graph launches `1,099 → 779`).
3. **Why `v3` still hit a wall at `46.46 µs` (`.runs/20261205T042120-mega-swa-v3-stage-trace.tsv`)**:

| V3 stage (instrumented visit: 50.91 µs) | Window (`first → last`, µs) | Active µs/CTA | Wait µs/CTA | Standalone baseline (µs/visit) |
|---|---:|---:|---:|---:|
| `WrDuSink` | `1.22 → 6.08` | 2.63 | 0 | 9.93 (aux) |
| `QKV + finish` | `1.82 → 24.00` | 7.02 | 0 | ~15–17 (part of QKVG) |
| `RelClipLogits` | `6.43 → 14.66` | 1.47 | 0.06 | 5.42 (aux) |
| `O_gate + finish` | `12.86 → 27.74` | 4.02 | 0 | ~7–8 (part of QKVG) |
| `SWA + cache` | `19.20 → 37.86` | 4.42 | 3.96 | **10.55** (standalone) |
| `Combine` | `32.74 → 40.96` | 1.39 | 7.87 | 2.08 |
| `O_proj + FinishConv` | `35.78 → 50.02` | 4.06 | 2.07 | **7.80** (`5.06 + 2.74`) |

   `MegaSwaAttn` V3 **did** achieve real cross-stage overlap and eliminated 320 launches, but forcing `DenseMma<2304>` (72r, 100 KiB L1) and `DenseMma<3072>` (`O_proj`, 65r, 8 CTAs/SM, 100 KiB L1) to share `SwaDecodeMma`'s `123–128 regs` + `17.4 KiB` SMEM shrank occupancy to 3–4 CTAs/SM and cut L1 cache from 100 KiB to 28 KiB (max-shared carveout). As a result, **`O_proj + FinishConv` slowed from `7.8 µs → 14.2 µs` (1.8×)** and **`SWA` slowed from `10.6 µs → 18.7 µs`**, canceling the overlap + launch savings almost 1:1.
4. **`v4` grid/carveout A/B confirmed the L1 tax**: Dropping from 336 CTAs (28 KiB L1) to **252 CTAs (64 KiB L1, default carveout)** beat 336 CTAs by **`−54.0 µs`** (`8e72abb3`) and beat `mega-base` by **`−7.4 µs`** at `L=27`, while folding `Prepare` into 1 launch/visit (`739` total graph launches, `50.40 µs/visit`) lost `+36.7 µs` at 4K (`+38.8 µs` merged).

### 3.4 Half-Mega-Attn: Register Creep Hurts Concurrent `dual.aux()` Co-Residency
- Separating SWA and inlining only `FinishQkv` into `DenseMma<2304>` and `FinishConv` into `DenseMma<3072>` across all 48 visits (`−96` launches, `0 B` spills, `2 KiB` SMEM) raised register counts from **`72 → 96 regs`** (`DenseMmaFinishQkv`) and **`65 → 80 regs`** (`DenseMmaFinishConv`).
- At `96 regs × 128 threads × 5 CTAs/SM = 61,440 / 65,536 regs/SM`, `DenseMmaFinishQkv` crowded out concurrent `dual.aux()` `WrDuSink`/`RelClip` residency on the same SMs, and the 128-thread 2-pass epilogue cost more than the saved ~0.35 µs graph transitions (`+45.5 µs` at 4K, `+53.6 µs` at 27, `+53.1 µs` at 55K).

---

## 4. Takeaways for Future Rounds

- **Do not revisit bit-exact persistent Mega-Layer / Mega-MoE / Mega-Attn for `T=8` DFlash 2 decode on RTX 5080.** Hardware CUDA Graphs (~0.35 µs/node) + 64 MiB L2 + independent per-op optimal register/L1 budgets + targeted dual-stream overlap already sit at the bit-exact local optimum.
- Persistent megakernels remain relevant **only** for `T=1` AR decode (`43.7% SOL`, where launch/fixed overhead dominates), not production `T=8` speculative decode (`70–74% SOL`).
- Meaningful further `T=8` decode wins must come from: (1) relaxing strict `0/0` bit-exact trees/transcendentals under KLD gates (`BlockResidual`, `MsgGate`, `SWA`, decode activations), (2) reducing weight/KV bytes below the 7.85 ms logical floor, or (3) C2 concurrency batching.
