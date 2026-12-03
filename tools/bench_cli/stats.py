"""Descriptive statistics for measured samples and matched case medians."""

import math
import random
from collections import defaultdict
from statistics import fmean, median


def percentile(values, p):
    """Linearly interpolate the p-th percentile (0..100)."""
    ordered = sorted(values)
    index = (len(ordered) - 1) * p / 100
    lo = math.floor(index)
    return ordered[lo] + (ordered[math.ceil(index)] - ordered[lo]) * (index - lo)


def geometric_mean(values):
    return math.exp(fmean(math.log(value) for value in values))


def paired_bootstrap_ci(ratios, seed=42, resamples=2000):
    if not ratios:
        return dict(geomean=None, ci95_low=None, ci95_high=None, n=0)
    rng = random.Random(seed)
    logs = [math.log(value) for value in ratios]
    samples = [math.exp(fmean(rng.choices(logs, k=len(logs)))) for _ in range(resamples)]
    return dict(
        geomean=geometric_mean(ratios),
        ci95_low=percentile(samples, 2.5),
        ci95_high=percentile(samples, 97.5),
        n=len(ratios),
    )


def summarize(rows):
    columns = defaultdict(list)
    histograms = []
    for row in rows:
        if "spec_accept_hist" in row:
            histograms.append(row["spec_accept_hist"])
        for key, value in row.items():
            if type(value) in (int, float):
                columns[key].append(value)
    summary = {
        key: {"median": median(values), "mean": fmean(values), "n": len(values)}
        for key, values in columns.items()
    }
    if histograms:
        summary["spec_accept_hist"] = [sum(counts) for counts in zip(*histograms, strict=True)]
    return summary


def summarize_pooled(samples):
    rows = list(samples)
    if not rows:
        return {}
    pooled = {"requests": len(rows)}
    finish_reasons = defaultdict(int)
    totals = defaultdict(float)
    present = defaultdict(int)
    decode_generated = 0
    decode_generated_n = 0
    for row in rows:
        if row.get("finish_reason") is not None:
            finish_reasons[row["finish_reason"]] += 1
        m = row["metrics"]
        for key in (
            "prompt_tokens",
            "decode_tokens",
            "prefill_ms",
            "decode_ms",
            "decode_rounds",
            "spec_accepted",
            "client_e2e_ms",
        ):
            if type(m.get(key)) in (int, float):
                totals[key] += m[key]
                present[key] += 1
        if type(m.get("decode_tokens")) in (int, float):
            decode_generated += max(0, m["decode_tokens"] - 1)
            decode_generated_n += 1
    for key in ("prompt_tokens", "decode_tokens", "decode_rounds", "spec_accepted"):
        if present[key]:
            pooled[key] = int(totals[key])
    if decode_generated_n:
        pooled["decode_generated"] = int(decode_generated)
    for key in ("prefill_ms", "decode_ms", "client_e2e_ms"):
        if present[key]:
            pooled[key] = totals[key]
    if present["decode_rounds"] and totals["decode_rounds"] > 0:
        rounds = totals["decode_rounds"]
        if present["decode_ms"]:
            pooled["server_tpot_ms"] = totals["decode_ms"] / rounds
        if decode_generated_n:
            pooled["tokens_per_round"] = decode_generated / rounds
        if present["spec_accepted"]:
            pooled["spec_accepted_per_round"] = totals["spec_accepted"] / rounds
    if present["decode_ms"] and totals["decode_ms"] > 0 and decode_generated > 0:
        pooled["server_decode_tok_s"] = decode_generated / (totals["decode_ms"] / 1000)
    if finish_reasons:
        pooled["finish_reasons"] = dict(sorted(finish_reasons.items()))
    return pooled
