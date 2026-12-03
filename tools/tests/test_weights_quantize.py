import json
import struct

import numpy as np
import pytest

from tools.weights_cli import _quantize as quant
from tools.weights_cli.__main__ import main
from tools.weights_cli._inspect import read_safetensors


def test_rounding():
    # Decode every finite code independently and probe both sides of every tie.
    positive = np.array(
        [i / 512 if i < 8 else (1 + (i % 8) / 8) * 2 ** (i // 8 - 7) for i in range(127)],
        dtype=np.float32,
    )
    mid = (positive[:-1] + positive[1:]) / 2
    lo = np.arange(126, dtype=np.uint8)
    for values, expected in (
        (positive, np.arange(127)),
        (np.nextafter(mid, -np.inf), lo),
        (mid, lo + (lo % 2)),
        (np.nextafter(mid, np.inf), lo + 1),
    ):
        np.testing.assert_array_equal(quant.numpy_e4m3fn(values), expected)
        np.testing.assert_array_equal(quant.numpy_e4m3fn(-values), expected | 128)


@pytest.mark.parametrize("block", [64, 128])
def test_independent_scales(block):
    amax = np.array([[1, 123], [0, 1024]], np.float32)
    values = np.repeat(amax, block, axis=1)
    values[:, 1::2] *= -0.5
    bits = (values.view(np.uint32) >> 16).astype(np.uint16)
    codes, scales = quant.quantize_rows(bits, block, quant.numpy_e4m3fn)
    np.testing.assert_array_equal(scales, np.where(amax == 0, 1, amax / 448))
    np.testing.assert_array_equal(codes[:, ::block], [[126, 126], [0, 126]])
    np.testing.assert_array_equal(codes[:, 1::block], [[246, 246], [128, 246]])


def write_checkpoint(directory, names):
    directory.mkdir()
    (directory / "config.json").write_text("{}")
    header = {"__metadata__": {"layout_tag": "moe_attn_segmented"}}
    payload = bytearray()
    data = np.zeros((2, 128), dtype="<f4")
    data[0, ::2] = 448
    data[0, 1::2] = -1
    for name in names:
        raw = (data.view("<u4") >> 16).astype("<u2").tobytes()
        header[name] = dict(
            dtype="BF16",
            shape=list(data.shape),
            data_offsets=[len(payload), len(payload) + len(raw)],
        )
        payload.extend(raw)
    encoded = json.dumps(header).encode()
    encoded += b" " * (-len(encoded) % 8)
    (directory / "model.safetensors").write_bytes(
        struct.pack("<Q", len(encoded)) + encoded + payload
    )


@pytest.mark.parametrize("block", [64, 128])
def test_checkpoint(tmp_path, block):
    target, draft = tmp_path / "target", tmp_path / "draft"
    write_checkpoint(target, [quant.UNEMBED, "other"])
    write_checkpoint(draft, [*sorted(quant.DRAFT), "other"])
    for source, flags, names, components in (
        (target, ["--unembed"], [quant.UNEMBED], "unembed"),
        (
            draft,
            ["--draft", "--draft-unembed", "--target-path", str(target)],
            [*quant.DRAFT, "unembed.weight"],
            "draft,draft-unembed",
        ),
    ):
        dest = tmp_path / (source.name + "-fp8")
        assert (
            main(
                [
                    "quantize",
                    "--local",
                    "--json",
                    "--path",
                    str(source),
                    "--out",
                    str(dest),
                    "--block-k",
                    str(block),
                    *flags,
                ]
            )
            == 0
        )
        assert (dest / "config.json").resolve() == source / "config.json"
        meta, tensors = quant.inventory(dest)
        assert meta == dict(
            layout_tag="moe_attn_segmented", fp8_components=components, fp8_block_k=str(block)
        )
        inventory, _ = read_safetensors(dest / "model.safetensors", "model")
        assert inventory["dtypes"]["F8_E4M3"]["bytes"] == len(names) * 256
        for name in names:
            path, offset, item = tensors[name]
            assert item["shape"] == [2, 128]
            q = np.fromfile(path, "u1", count=256, offset=offset).reshape(2, 128)
            assert np.all(q[0, ::2] == 126) and np.all(q[0, 1::2] == 0xB8)
            assert not q[1].any()
            path, offset, item = tensors[name + "_scale"]
            assert item["dtype"] == "F32" and item["shape"] == [2, 128 // block]
            assert np.all(np.fromfile(path, "<f4", count=256 // block, offset=offset) == 1)


def test_invalid_checkpoint_is_atomic(tmp_path):
    write_checkpoint(tmp_path / "src", ["fc.weight"])
    with pytest.raises(ValueError, match="Missing tensors"):
        quant.convert(tmp_path / "src", tmp_path / "dest", draft=True)
    assert not (tmp_path / "dest").exists()
