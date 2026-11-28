"""Prepare teacher-forcing sequences on the execution host."""

import json
import struct
import sys
from pathlib import Path

from ._inspect import read_header


def golden_ids(path):
    size = path.stat().st_size
    with path.open("rb") as stream:
        header, length = read_header(stream, size, path)
        body = 8 + length

        def read_ids(name):
            try:
                tensor = header[name]
                (count,) = tensor["shape"]
                code = {"I32": "i", "I64": "q"}[tensor["dtype"]]
                begin, end = tensor["data_offsets"]
                if not (
                    type(count) is int
                    and count > 0
                    and type(begin) is type(end) is int
                    and 0 <= begin <= end <= size - body
                    and end - begin == count * struct.calcsize("<" + code)
                ):
                    raise ValueError
                stream.seek(body + begin)
                return list(struct.unpack(f"<{count}{code}", stream.read(end - begin)))
            except (KeyError, TypeError, ValueError, struct.error) as exc:
                raise ValueError(f"{path}: invalid {name} tensor") from exc

        return read_ids("input_ids"), read_ids("generated_ids")


def sequences(golden_dir, cases, names, all_positions):
    by_name = {case["name"]: case for case in cases}
    selected = []
    for name in names or by_name:
        if name not in by_name:
            raise ValueError(f"Unknown workload case {name!r}")
        path = golden_dir / f"e2e_{name}.safetensors"
        if path.exists():
            prompt, generated = golden_ids(path)
            tokens, start = prompt + generated[:-1], 0 if all_positions else len(prompt) - 1
        else:
            tokens, start = by_name[name]["input_ids"], 0
        selected.append(dict(name=name, token_ids=tokens, eval_start=start))
    if not selected:
        raise ValueError("No KLD cases selected")
    return selected


def agent_sequences(model_dir, names, eval_tail, all_positions, continuation=0):
    from transformers import AutoTokenizer

    from tools.bench_cli.workloads import load_workloads, requests_for

    from ._chat_golden import hf_inputs

    cases = load_workloads(Path("workloads/bench_cases.json"), ["agent"])["agent"]
    by_name = {case["id"]: case for case in cases}
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    selected = []
    for name in names or by_name:
        if name not in by_name:
            raise ValueError(f"Unknown agent case {name!r}")
        (body,) = requests_for("agent", by_name[name], 1, False)
        inputs = hf_inputs(
            {k: body[k] for k in ("messages", "tools", "reasoning_effort") if k in body}
        )
        ids = tokenizer.apply_chat_template(**inputs, tokenize=True, return_dict=False)
        start = 0 if all_positions else max(0, len(ids) - eval_tail)
        case = dict(name=name, token_ids=ids, eval_start=start)
        if continuation:
            case.update(continuation_tokens=continuation, eval_start=len(ids) - 1)
        selected.append(case)
    return selected


if __name__ == "__main__":
    try:
        selection = json.load(sys.stdin)
        if selection.pop("suite", "golden") == "agent":
            result = agent_sequences(**selection)
        else:
            cases = json.loads(Path("workloads/golden_cases.json").read_text())["cases"]
            result = sequences(Path(sys.argv[1]), cases, **selection)
        print(json.dumps(result))
    except (OSError, ValueError) as exc:
        sys.exit(str(exc))
