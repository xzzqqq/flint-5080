# HTTP benchmark protocol

Run `./bin/bench run --suite canary --no-archive` for a quick check of a running
endpoint. Run `./bin/bench run --suite all --json` for the full protocol.
`--url` takes the base URL before `/v1` and defaults to the local server bind.
When `.dev.toml` enables `[remote]` and `--url`/`--local` are omitted, `bench run`
syncs the workspace, runs on the execution host over loopback using `[bench].python`,
and archives the run record locally under `.runs/`.
Set `FLINT_API_KEY` for authenticated endpoints. The harness discovers the first
model in `/v1/models` unless given `--model`. It checks an explicit model against
the name reported by Flint's `/ready` and samples static engine metadata there.
All generation goes through OpenAI Chat Completions. Repeat `--case ID` to run
specific cases from the selected suites. Use `--tag NAME` to name an archived run.

## Fixed synthetic inputs

| Suite | Request schedule | Readout |
| --- | --- | --- |
| short | Serial short chat, medium debugging, long code review. Nominal input sizes ~40/256/1024 tokens, maximum 64 output tokens. | Short-context steady C1 decode and SOL |
| agent | Four frozen SWE-bench Verified coding-agent snapshots spanning Q1–Q4 context lengths (nominal 8.5K / 15.1K / 22.4K / 47.1K tokens) across edit, explore and debug stages. `reasoning_effort: "max"`, maximum 8,192 output tokens, natural EOS. | Fast long-context C1 decode check under Full-Attention KV load and DFlash 2 acceptance |
| agent48 | Full 48-request stratified `coding_agent_48` set (Q1–Q4 × `explore`/`edit`/`debug`, 4 tasks per cell, nominal 2.98K–63.56K tokens, 1.14M total). Excluded from `--suite all`; defaults to `--warmup 0 --rounds 1`. | Milestone C1 decode throughput, DFlash 2 acceptance, and pooled Q1–Q4 / stage breakdown |
| canary | One greedy pass over arithmetic, code, single/multiple tool calls, stop strings and bilingual UTF-8. The parity case also sends one non-streaming request. | All assertions pass, including exact reconstructed content, reasoning and tool-call payloads for parity, excluding request-specific IDs |

Inputs and checks live in `workloads/{bench,canary}_cases.json`, and the full
48-case coding-agent set lives in `workloads/agent48_cases.json.gz`. All cases use
temperature zero by default. For performance suites, `bench run` accepts
`--temperature`, `--top-p`, `--top-k`, and `--seed` for warmup and measured requests.
The run records the overrides and `bench compare` warns when they differ. The `agent` cases are a 4-request stratified subset extracted
from `coding_agent_48` (`django__django-11099`, `pydata__xarray-4687`,
`pallets__flask-5014`, `psf__requests-1142`) with `cache_control` hints stripped. With the Inkling template and round-1 nonce, the server receives 10,817 / 16,937 / 27,320 / 55,232 prompt tokens. Run all four cases (and `agent48`) with production defaults (2,048-token chunks, NVFP4 Full KV, zero GPU snapshots and 512 MiB reserve). Record `max_context` from `/ready`; measured capacities by weight and KV format are in [model.md](model.md).
The multi-city canary validates every call and records the actual count,
accepting one or more valid calls.

Cold requests prefix the first message with `[bench-<suite>-<case-id>-w00] `
during warmup and `[bench-<suite>-<case-id>-r01] ` in the first measured round.
For cases with tools, the first tool description carries the same tag because
Inkling serializes tools before messages. The case ID isolates cases sharing
tool definitions and system prompts. Tags repeat across invocations. For
official comparisons start from equivalent, empty server caches. Inspect actual cached
token counts on cold requests: templates may contribute a common prefix. Record
the returned prompt lengths.

## Timing and comparisons

Use one warmup and three measured rounds per performance case by default.
Exclude all warmups from samples, counts and statistics. For each available
numeric metric report median, arithmetic mean and sample count by case and
suite. Sum the eight `spec_accept_hist` bins elementwise across measured requests; bin k counts speculative rounds that emitted k accepted draft tokens.
Each performance sample also retains the HTTP `finish_reason`. Use `--include-outputs` to archive the measured responses’ reasoning, content and tool calls for qualitative comparison. A suite summary pools its measured requests.

Request `X-Flint-Telemetry: 1` and streaming `stream_options.include_usage`.
Use the returned `x_flint_telemetry` as the primary engine measurement.
TPOT is decode ms per decode **round**. With `metrics_version=2`,
`server_decode_tok_s` is
`(decode_tokens - 1) / (decode_ms / 1000)`. It counts tokens emitted during
decode rounds, excluding the first token generated during prefill. The rate is
unavailable when no such tokens were emitted or decode time is zero. For positive decode rounds, `tok/rnd` reports decode-generated tokens per round
and `acc` reports accepted speculative tokens per round. Report cached tokens over
total prefill tokens and the nonnegative residual of client E2E minus server
prefill and decode time. That residual includes queueing, transport and server
overhead. Exact queue wait requires an explicit server timer.

Time every request with a client monotonic clock. TTFT ends at the first
nonempty content, reasoning or tool-call delta. ITL p50/p95 measure gaps between
those output chunks. Role, finish and usage frames do not count. E2E includes
the terminal response. TTFT is null for an empty stream, ITL is null with fewer
than two chunks. A non-streaming response counts as one chunk and TTFT equals
E2E. Retain standard usage when supplied. With external endpoints or
`--telemetry off`, use `telemetry_source=client` when engine timers are absent.
Server-only metrics and token rates with unknown counts remain unavailable.

Use `./bin/bench compare BASELINE.json CANDIDATE.json` on archived runs or JSON
stdout. Either argument also accepts `@tag`, `latest` or `prev`. Append a suite
to a recency alias (for example, `prev:short`) to count only runs containing it.
Pair **performance case medians** by suite and case ID. Each matched
case contributes one ratio, independent of rounds, slots or session length.
Report the geometric mean of candidate/baseline and its inverse orientation.
For latencies, baseline/candidate is speedup. For throughput,
candidate/baseline is speedup. Resample case pairs with replacement 2,000
times (seed 42) and take linearly interpolated 2.5th and 97.5th percentiles.
This interval reflects variation across the fixed cases. A single pair gives
a point interval. Zero or missing values have no log ratio and appear with
their original values in the metric's exclusions.

For T=8 MoE work, `./bin/forge profile --moe --case short_math --candidate current` reports the sum of the 48 router-to-weighted-output wall intervals, including gaps within each visit. Forge then restores the same prefix and frozen proposal and captures expert IDs on a separate graph replay of the same loaded candidate. Logical bytes include the BF16 router and the selected expert matrices and scales, deduplicated within each visit. Repeat captures under matched conditions. Saved DSOs built before route capture support need a rebuild for this measurement.

Check warnings for model, selected suites, case filters, workload hashes, round and warmup
counts, telemetry mode, canary status and available GPU/engine configuration.
`bench compare` also warns on mismatched `metrics_version` or `client_location`
(`local` or `remote_loopback`), including fields missing from older archives.
Also match weights, precision, cache state, driver, GPU
clocks/power and background load. Record deliberate changes. A comparison with
unmatched conditions is diagnostic.

## Acceptance and evidence

- Require every canary to pass. A failed assertion or request yields a nonzero
  run exit code and a case-level diagnostic.
- Report speculative decoding in `server_decode_tok_s`, `ms/round`
  (`server_tpot_ms`), `tokens/round`, `spec_accepted`, and context-matched
  DFlash 2 round SOL (`100 × draft_round_floor_ms / server_tpot_ms`, accounting
  for draft + verify unique-expert weight and KV traffic at 960 GB/s; see
  `docs/model.md`). AR (`--no-spec`) context-matched SOL (`3.487 ms`
  short-context weight floor) may be recorded alongside as a diagnostic
  reference.
- Freeze the greedy DFlash 2 baseline with one warmup and three cold-nonce requests
  per case for `short`, and one measured cold round per case for `agent`. Record accepted drafts/round as well as emitted tokens/round. A separate
  temperature-1.0 streaming smoke uses the short prompts, seed 5080, and the
  server telemetry header. Seed 0 asks the engine to choose a fresh seed. Keep these single-request samples outside greedy medians.
  The active frozen production baseline uses NVFP4 Full KV, zero GPU snapshots, and a 512 MiB reserve (181,596 tokens on BF16 drafter/unembed, 270,080 tokens with block-128 FP8 drafter and shared unembed): use `@tier3-nvfp4-short` for `short`, `@tier3-nvfp4-agent` for `agent`, and `@agent48-fp8-b128` for the full 48-case `agent48` reference.
  [NVFP4 baseline](findings/2026-11-28-nvfp4-full-kv.md) · [Full 48-case FP8 benchmark](findings/2026-12-03-agent48-full-benchmark.md)
- Optimization and regression thresholds: target at least **70% of
  context-matched DFlash 2 round SOL** to maximize end-to-end
  `server_decode_tok_s`. Use a 5% regression review threshold on `short` and
  `agent` decode latency/throughput against the active frozen baseline
  (clean-restart repeatability over `remote_loopback` is verified below 0.1%).
  Inspect individual cases and repeat matched runs when a regression crosses
  the threshold and the interval overlaps it. Confirm sustained changes before
  promotion.
- Whenever an optimization alters arithmetic order, precision (such as KV
  compression), or algorithms, verify numerical accuracy via `./bin/weights kld`
  (teacher-forced KLD and top-1 agreement; for long-context KV or attention changes, evaluate model-generated continuations via `--suite agent --continuation N` rather than prompt tails alone) alongside `canary` and
  `dev check --gpu`, and evaluate model quality where precision is traded.
- Keep raw run records under `.runs/`. Add `--archive` to save a comparison as
  well. Publish frozen baselines and accepted or rejected experiments as dated
  reports in `docs/findings/`, citing run IDs, source revisions, hardware,
  configuration, workload hashes, medians, intervals, SOL, and numerical checks.
