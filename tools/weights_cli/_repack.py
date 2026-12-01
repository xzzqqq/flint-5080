"""Transpose expert trellis tile axes for contiguous MMA K traversal."""

import json
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

from tools.weights_cli._inspect import read_header, read_safetensors


def convert(source, destination):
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
            if metadata.get("layout_tag", "raw_exl3") != "raw_exl3":
                raise ValueError("Expected raw EXL3 weights")
            metadata["layout_tag"] = "moe_gate_k12_down_k6"
            tensors = sorted(
                ((key, v) for key, v in header.items() if key != "__metadata__"),
                key=lambda item: item[1]["data_offsets"][0],
            )
            experts = {}
            for key, item in tensors:
                if ".experts." in key and key.endswith(".trellis"):
                    kt, nt, width = item["shape"]
                    if item["dtype"] != "I16" or width not in (48, 56):
                        raise ValueError(f"Unsupported expert tensor {key}")
                    experts[key] = (kt, nt, width)
                    assert kt in (72, 144) and nt == 144
                    item["shape"] = [12, nt, 3, width // 2, kt // 36, 2]
            if not experts:
                raise ValueError("No expert trellises")
            encoded = json.dumps(header, separators=(",", ":")).encode()
            encoded += b" " * (-len(encoded) % 8)
            dst.write(struct.pack("<Q", len(encoded)))
            dst.write(encoded)
            for key, item in tensors:
                start, end = item["data_offsets"]
                if src.tell() != 8 + length + start:
                    raise ValueError(f"Unexpected data offset for {key}")
                if key in experts:
                    values = np.fromfile(src, dtype="<i2", count=(end - start) // 2)
                    kt, nt, width = experts[key]
                    original = values.reshape(kt, nt, width // 2, 2)
                    packed = (
                        original.reshape(12, 3, kt // 36, nt, width // 2, 2)
                        .transpose(0, 3, 1, 4, 2, 5)
                        .copy()
                    )
                    assert np.array_equal(
                        packed.transpose(0, 2, 4, 1, 3, 5).reshape(original.shape), original
                    )
                    dst.write(packed.tobytes())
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
    return dict(
        checkpoint=str(destination), experts=len(experts), layout_tag="moe_gate_k12_down_k6"
    )


if __name__ == "__main__":
    print(json.dumps(convert(Path(sys.argv[1]), Path(sys.argv[2]))))
