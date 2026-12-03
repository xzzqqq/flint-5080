"""Entrypoint for bin/weights."""

import argparse
import time
from pathlib import Path

from tools.common.config import find_repo_root, load_config
from tools.common.output import RunResult, emit_result
from tools.forge_cli.__main__ import candidate, positive

from . import commands


def build_parser():
    parser = argparse.ArgumentParser(
        prog="weights",
        description="Inspect checkpoints and generate Flint-5080 reference fixtures.",
    )
    json_help = "Emit machine-readable JSON on stdout."
    parser.add_argument("--json", action="store_true", help=json_help)
    subs = parser.add_subparsers(dest="command", required=True)
    child = subs.add_parser("inspect", help="Inventory checkpoint files and tensor headers.")
    child.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help=json_help)
    child.add_argument("--path", help="Inspect this directory instead of model.weights_dir.")
    child.add_argument("--draft-path")
    child.add_argument("--local", action="store_true", help="Inspect the local filesystem.")
    child.add_argument("--tensors", action="store_true", help="Include individual tensor records.")
    repack = subs.add_parser("repack", help="Segment expert and attention trellises for MMA.")
    repack.add_argument("--path", help="Source checkpoint on the execution host.")
    repack.add_argument("--out", required=True, help="New checkpoint directory.")
    repack.add_argument("--local", action="store_true")
    repack.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
    quant = subs.add_parser(
        "quantize", help="Quantize drafter or unembed weights to blockwise FP8."
    )
    quant.add_argument(
        "--draft", action="store_true", help="Convert fc and all 35 drafter layer projections."
    )
    quant.add_argument(
        "--draft-unembed",
        action="store_true",
        help="Add the target output weights to the draft checkpoint.",
    )
    quant.add_argument("--unembed", action="store_true", help="Convert the target output weights.")
    quant.add_argument("--target-path", help="BF16 target checkpoint for --draft-unembed.")
    quant.add_argument("--block-k", type=int, default=128, choices=(64, 128))
    quant.add_argument("--path", help="Source checkpoint directory.")
    quant.add_argument("--out", required=True, help="New checkpoint directory.")
    quant.add_argument("--local", action="store_true")
    quant.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
    golden = subs.add_parser("golden", help="Generate reference fixtures from a checkpoint.")
    golden.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help=json_help)
    golden.add_argument("--local", action="store_true", help="Run on this host.")
    golden.add_argument("--python", help="Python interpreter with the reference dependencies.")
    golden.add_argument("--path", help="Checkpoint directory on the execution host.")
    golden.add_argument("--out", help="Destination fixture directory.")
    golden.add_argument("--cases", default="workloads/golden_cases.json")
    golden.add_argument("--case", action="append", default=[], help="Select a named case.")
    golden.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    golden.add_argument("--steps", type=int, help="Override the number of cached decode steps.")
    golden.add_argument("--skip-ops", action="store_true")
    golden.add_argument("--skip-e2e", action="store_true")
    golden.add_argument("--draft-path")
    golden.add_argument("--skip-draft", action="store_true")
    kld = subs.add_parser("kld", help="Compare teacher-forced logits through forge-host.")
    kld.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help=json_help)
    kld.add_argument("--ref", type=candidate, default="baseline")
    kld.add_argument("--cand", type=candidate, default="current")
    kld.add_argument("--ref-kv-format", choices=("nvfp4", "bf16"), default="nvfp4")
    kld.add_argument("--cand-kv-format", choices=("nvfp4", "bf16"), default="nvfp4")
    kld.add_argument("--suite", choices=("golden", "agent"), default="golden")
    kld.add_argument("--eval-tail", type=positive, default=256, help="Agent positions to evaluate.")
    kld.add_argument(
        "--continuation",
        type=positive,
        default=0,
        help="Evaluate up to N greedy reference tokens after an agent prompt.",
    )
    kld.add_argument("--case", action="append", default=[], help="Select a named case.")
    kld.add_argument("--all-positions", action="store_true", help="Include prompt positions.")
    kld.add_argument(
        "--chunk-size", type=positive, help="Teacher-forcing rows per forward (1–32, default 8)."
    )
    kld.add_argument("--no-build", action="store_true")
    kld.add_argument("--local", action="store_true", help="Run on this host.")
    kld.add_argument("--cand-path", help="Candidate checkpoint on the execution host.")
    kld.add_argument("--path", help="Checkpoint directory on the execution host.")
    chat = subs.add_parser("chat-golden", help="Generate offline HF chat and tokenizer references.")
    chat.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help=json_help)
    chat.add_argument("--local", action="store_true", help="Run on this host.")
    chat.add_argument("--path", help="Checkpoint directory on the execution host.")
    chat.add_argument("--python", help="Interpreter with transformers installed.")
    chat.add_argument(
        "--out", default="workloads/chat_golden.json", help="Caller-side output file."
    )
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    start = time.monotonic()
    result = RunResult(f"weights {args.command}", True, {})
    root = find_repo_root(Path(__file__))
    try:
        cfg = load_config(repo_root=root, allow_missing=args.local)
        getattr(commands, args.command.replace("-", "_"))(cfg, args, result)
    except (OSError, RuntimeError, ValueError) as exc:
        result.ok, result.error = False, str(exc)
    result.duration_ms = (time.monotonic() - start) * 1000
    return emit_result(
        result, json_mode=args.json, human_formatter=commands.human_format, repo_root=root
    )


if __name__ == "__main__":
    raise SystemExit(main())
