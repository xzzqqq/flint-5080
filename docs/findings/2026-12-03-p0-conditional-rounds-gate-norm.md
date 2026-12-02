# Conditional lookahead and exact message-gate RMS

Session `01a2378b-3907-7cb1-87aa-cb6678723d25`. Baseline `055bed6`, Forge candidate `p0-eval`. Single RTX 5080, CUDA 13.0.88, driver 580.105.08, segmented EXL3 target weights, NVFP4 full KV, BF16 SWA and DFlash 2.

## Single-round Forge

Paired median milliseconds on `short_math`, step 1, default Forge sampling. Delta is candidate minus baseline.

| Replay | Baseline | P0 | Delta |
| --- | ---: | ---: | ---: |
| Merged greedy round | 12.557288 | 12.459848 | −0.097440 |
| Fixed proposal, T=8 | 10.493909 | 10.401547 | −0.092362 |
| AR, T=1 | 7.453056 | 7.449248 | −0.003808 |

Both merged runs accepted four drafts and emitted the same five IDs. Fixed-proposal logits matched across all eight rows and 200,058 vocabulary entries. AR logits, carry, convolution state and KV also matched exactly. Forge prefill comparisons at each width from 2 through 16 matched logits and state. Identical logits imply KL 0 for the compared distributions.

Nsight Systems summed 48 visits per kernel in one merged round. ApplyNorm fell from 0.149888 to 0.052481 ms. UpMix grew from 0.185856 to 0.189666 ms. The fused variant writes 448 FP32 quad sums per row. The alternative two-launch implementation took 0.031137 ms for stats and 0.042080 ms for the store. Its fixed-proposal logits also matched. Direct fixed-proposal A/B measured 10.428078 ms for two launches and 10.376468 ms for the fused variant. Only the fused variant ships.

Both requested translation units reported 0 B spill stores and loads on sm_120a. Forge reported a 16 MiB unload warning on first use of the conditional graph. The three subsequent A/Bs each reported zero VRAM loss.

## Chained EOS on the production engine

Linked the same Request-ABI microbenchmark against the two versions of libengine.a. Used the 10,817-token `django__django-11099` prompt, greedy C1, verify width 8, max context 11,520, chunk size 256, one prefix snapshot and a 128-token output budget. Execution order was baseline / P0 / P0 / baseline. Each process warmed once and contributed eight timed requests. All runs returned the same 54 visible token IDs, EOS and 11 rounds.

| Median across 16 warm requests per build | Baseline | P0 |
| --- | ---: | ---: |
| Terminal WaitAsync wall time (ms) | 13.332473 | 0.012134 |
| Decode excluding prefill (ms) | 158.308157 | 144.022721 |
| Decode per round (ms) | 14.391651 | 13.092975 |

A link-time wrapper timed the terminal host wait through the queued D2H and completion event. The measured end-to-end saving was 1.298676 ms/round with both P0 changes enabled.

At position 2055, compared the full KV arena, target scratch, drafter scratch after the control packet, and I/O before and after launching the conditional lookahead. All 721,813,248 bytes matched for each of EOS, explicit stop, insufficient room for the next block, and a verifier error injected before device commit. The original error reached the first output slot and the second returned the dedicated skipped status. The live-prefix runtime fixture independently checked block-interior and block-end stop truncation, cached prefix length, and continuation token and batch parity with synchronous replay. Its EOS, token-budget and cancellation boundary checks also passed.
