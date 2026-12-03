"""Write row-major E4M3FN matrices with one FP32 scale per row and K block."""

import json
import math
import struct
import sys
import tempfile
from functools import cache
from pathlib import Path

import numpy as np

from tools.weights_cli._inspect import read_header, read_safetensors

UNEMBED = "model.llm.unembed.weight"
DRAFT = {"fc.weight"} | {
    f"layers.{i}.{module}.{proj}_proj.weight"
    for i in range(5)
    for module, projections in (
        ("self_attn", ("q", "k", "v", "o")),
        ("mlp", ("gate", "up", "down")),
    )
    for proj in projections
}


def numpy_e4m3fn(values):
    # All positive finite codes in order. Midpoints are exactly representable in FP32.
    code = np.arange(127)
    levels = np.ldexp(np.where(code < 8, code, 8 + code % 8), np.maximum(code // 8, 1) - 10)
    mid = ((levels[:-1] + levels[1:]) * 0.5).astype(np.float32)
    mag = np.abs(values)
    lo = np.searchsorted(mid, mag)
    tie_up = (lo & 1) & (mag == mid[np.minimum(lo, 125)])
    return ((lo + tie_up) | (np.signbit(values).astype(np.uint8) << 7)).astype(np.uint8)


@cache
def torch_encoder():
    try:
        import torch
    except ImportError:
        return None
    if hasattr(torch, "float8_e4m3fn"):
        return lambda x: torch.from_numpy(x).to(torch.float8_e4m3fn).view(torch.uint8).numpy()
    return None


def quantize_rows(bf16, block_k, encode=None):
    n, k = bf16.shape
    if block_k not in (64, 128) or k % block_k:
        raise ValueError(f"Unsupported FP8 block size {block_k} for K={k}")
    blocks = (bf16.astype(np.uint32) << 16).view(np.float32).reshape(n, k // block_k, block_k)
    amax = np.max(np.abs(blocks), axis=-1)
    if not np.isfinite(amax).all():
        raise ValueError("Nonfinite BF16 weights")
    scale = np.where(amax == 0, np.float32(1), amax / np.float32(448))
    q = np.clip(blocks / scale[..., None], -448, 448)
    return (encode or torch_encoder() or numpy_e4m3fn)(q).reshape(n, k), scale


def inventory(directory):
    model = directory / "model.safetensors"
    read_safetensors(model, model.name)
    with model.open("rb") as src:
        header, length = read_header(src, model.stat().st_size, model.name)
    metadata = header.pop("__metadata__", {})
    records = {
        name: (model, 8 + length + item["data_offsets"][0], item) for name, item in header.items()
    }
    return metadata, records


def convert(
    source,
    destination,
    *,
    draft=False,
    draft_unembed=False,
    unembed=False,
    target=None,
    block_k=128,
):
    components = [
        name
        for name, flag in (("draft", draft), ("draft-unembed", draft_unembed), ("unembed", unembed))
        if flag
    ]
    if not components or (unembed and (draft or draft_unembed)):
        raise ValueError("Select --unembed or one or both draft components")
    if bool(target) != draft_unembed:
        raise ValueError("--draft-unembed requires --target-path and vice versa")
    source, destination = (
        Path(source).expanduser().resolve(),
        Path(destination).expanduser().absolute(),
    )
    if destination.exists() or destination.is_symlink() or source in destination.resolve().parents:
        raise ValueError("Choose a new output directory outside the source checkpoint")
    metadata, records = inventory(source)
    selected = set(DRAFT if draft else ())
    if unembed:
        selected.add(UNEMBED)
    if draft_unembed:
        if DRAFT - records.keys():
            raise ValueError("Expected a complete DFlash 2 source checkpoint")
        _, target_records = inventory(Path(target).expanduser())
        if UNEMBED not in target_records or "unembed.weight" in records:
            raise ValueError("Missing target unembed or standalone unembed already exists")
        records["unembed.weight"] = target_records[UNEMBED]
        selected.add("unembed.weight")
    if missing := selected - records.keys():
        raise ValueError(f"Missing tensors: {sorted(missing)}")
    if metadata.get("fp8_block_k", str(block_k)) != str(block_k):
        raise ValueError("Selected block size conflicts with checkpoint FP8 metadata")
    components = sorted(
        set(components) | set(filter(None, metadata.get("fp8_components", "").split(",")))
    )
    metadata.update(fp8_components=",".join(components), fp8_block_k=str(block_k))
    header = {"__metadata__": metadata}
    offset = 0

    def entry(name, dtype, shape, size):
        nonlocal offset
        header[name] = dict(dtype=dtype, shape=shape, data_offsets=[offset, offset + size])
        offset += size

    for name, (_, _, item) in records.items():
        shape = item["shape"]
        if name in selected:
            if (
                item["dtype"] != "BF16"
                or len(shape) != 2
                or min(shape) < 1
                or block_k not in (64, 128)
                or shape[1] % block_k
                or name + "_scale" in records
            ):
                raise ValueError(f"Invalid BF16 matrix for quantization: {name}")
            entry(name, "F8_E4M3", shape, math.prod(shape))
            entry(
                name + "_scale",
                "F32",
                [shape[0], shape[1] // block_k],
                4 * math.prod(shape) // block_k,
            )
        else:
            begin, end = item["data_offsets"]
            entry(name, item["dtype"], shape, end - begin)

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        output = Path(temp) / "checkpoint"
        output.mkdir()
        encoded = json.dumps(header, separators=(",", ":")).encode()
        encoded += b" " * (-len(encoded) % 8)
        with (output / "model.safetensors").open("wb") as dst:
            dst.write(struct.pack("<Q", len(encoded)))
            dst.write(encoded)
            for name, (model, start, item) in records.items():
                with model.open("rb") as src:
                    src.seek(start)
                    if name in selected:
                        n, k = item["shape"]
                        scales = np.empty((n, k // block_k), dtype="<f4")
                        for row in range(0, n, 256):
                            count = min(256, n - row)
                            raw = np.fromfile(src, "<u2", count * k).reshape(count, k)
                            q, scales[row : row + count] = quantize_rows(raw, block_k)
                            dst.write(q)
                        dst.write(scales)
                    else:
                        begin, end = item["data_offsets"]
                        remaining = end - begin
                        while remaining:
                            chunk = src.read(min(8 << 20, remaining))
                            if not chunk:
                                raise ValueError(f"Truncated tensor {name}")
                            dst.write(chunk)
                            remaining -= len(chunk)
        for path in source.iterdir():
            if path.name not in {"model.safetensors", "SHA256SUMS"}:
                (output / path.name).symlink_to(path.resolve(), target_is_directory=path.is_dir())
        output.rename(destination)
    return dict(
        checkpoint=str(destination), matrices=len(selected), block_k=block_k, components=components
    )


if __name__ == "__main__":
    print(json.dumps(convert(**json.load(sys.stdin))))
