"""Segment expert and attention trellises for contiguous MMA K traversal."""

import json
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

from tools.weights_cli._inspect import read_header, read_safetensors


def convert(source: Path, destination: Path):
    source, destination = source.expanduser(), destination.expanduser()
    if source.resolve() in destination.resolve().parents:
        raise ValueError("Choose an output directory outside the source checkpoint")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise ValueError(f"Destination exists: {destination}")
    model = source / "model.safetensors"
    read_safetensors(model, model.name)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        output = Path(temp) / "checkpoint"
        output.mkdir()
        with model.open("rb") as src, (output / model.name).open("wb") as dst:
            header, length = read_header(src, model.stat().st_size, model.name)
            metadata = header.setdefault("__metadata__", {})
            source_tag = metadata.get("layout_tag", "raw_exl3")
            if source_tag not in {"raw_exl3", "moe_gate_k12_down_k6"}:
                raise ValueError(f"Unsupported source trellis layout: {source_tag}")
            tensors = sorted(
                ((key, v) for key, v in header.items() if key != "__metadata__"),
                key=lambda item: item[1]["data_offsets"][0],
            )
            layouts = {}
            experts = attention = 0
            for key, item in tensors:
                if not key.endswith(".trellis"):
                    continue
                shape = item["shape"]
                if ".experts." in key:
                    experts += 1
                    if source_tag == "moe_gate_k12_down_k6":
                        if (
                            item["dtype"] != "I16"
                            or len(shape) != 6
                            or shape[:3] != [12, 144, 3]
                            or shape[3] not in (24, 28)
                            or shape[4] not in (2, 4)
                            or shape[5] != 2
                        ):
                            raise ValueError(f"Invalid segmented expert trellis {key}")
                        continue
                    if (
                        len(shape) != 3
                        or shape[0] not in (72, 144)
                        or shape[1] != 144
                        or shape[2] not in (48, 56)
                    ):
                        raise ValueError(f"Unsupported expert trellis {key}: {shape}")
                    groups, pack = 3, shape[0] // 36
                elif ".self_attn." in key:
                    if shape not in ([144, 192, 96], [144, 64, 96], [192, 144, 96]):
                        raise ValueError(f"Unsupported attention trellis {key}: {shape}")
                    attention += 1
                    groups, pack = shape[0] // 48, 4
                else:
                    continue
                if item["dtype"] != "I16":
                    raise ValueError(f"Expected I16 trellis {key}")
                _, nt, width = shape
                layouts[key] = (12, groups, pack, nt, width // 2, 2)
                item["shape"] = [12, nt, groups, width // 2, pack, 2]
            if not experts:
                raise ValueError("No expert trellises")
            tag = "moe_attn_segmented" if attention else "moe_gate_k12_down_k6"
            metadata["layout_tag"] = tag
            encoded = json.dumps(header, separators=(",", ":")).encode()
            encoded += b" " * (-len(encoded) % 8)
            dst.write(struct.pack("<Q", len(encoded)))
            dst.write(encoded)
            for key, item in tensors:
                start, end = item["data_offsets"]
                if src.tell() != 8 + length + start:
                    raise ValueError(f"Unexpected data offset for {key}")
                if key in layouts:
                    values = np.fromfile(src, dtype="<i2", count=(end - start) // 2)
                    packed = values.reshape(layouts[key]).transpose(0, 3, 1, 4, 2, 5)
                    dst.write(np.ascontiguousarray(packed))
                else:
                    remaining = end - start
                    while remaining:
                        block = src.read(min(remaining, 8 << 20))
                        if not block:
                            raise ValueError(f"Truncated {key}")
                        dst.write(block)
                        remaining -= len(block)
        for path in source.iterdir():
            if path.name not in (model.name, "SHA256SUMS"):
                (output / path.name).symlink_to(path.resolve(), target_is_directory=path.is_dir())
        output.rename(destination)
    result = dict(checkpoint=str(destination), experts=experts, layout_tag=tag)
    if attention:
        result["attention"] = attention
    return result


if __name__ == "__main__":
    print(json.dumps(convert(Path(sys.argv[1]), Path(sys.argv[2]))))
