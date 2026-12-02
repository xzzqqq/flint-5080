import json
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
st = pytest.importorskip("safetensors.numpy")


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    from tools.weights_cli._repack import convert

    monkeypatch.setenv("HOME", str(tmp_path))
    source = tmp_path / "raw"
    source.mkdir()
    tensors = {"norm": np.arange(7, dtype=np.float16)}
    rng = np.random.default_rng(5080)
    for base, shape in [("gate_up", (144, 144, 48)), ("down", (72, 144, 56))]:
        prefix = f"layer.experts.0.{base}."
        tensors[prefix + "trellis"] = rng.integers(-32768, 32768, shape, dtype=np.int16)
        tensors[prefix + "mul1"] = np.array([0x83DCD12D], dtype=np.int64)
        for name in ("suh", "svh"):
            tensors[prefix + name] = np.array([1.0], dtype=np.float16)
    (source / "config.json").write_text(json.dumps({"text_config": {}}))
    st.save_file(tensors, source / "model.safetensors", metadata={"source": "synthetic"})
    output = tmp_path / "packed"
    result = convert(Path("~/raw"), Path("~/packed"))
    assert result == dict(checkpoint=str(output), experts=2, layout_tag="moe_gate_k12_down_k6")
    return output, tensors


def test_repack_checkpoint(checkpoint):
    output, tensors = checkpoint
    with st.safe_open(output / "model.safetensors", framework="np") as file:
        assert file.metadata() == {"layout_tag": "moe_gate_k12_down_k6", "source": "synthetic"}
        assert set(file.keys()) == tensors.keys()
        for name, raw in tensors.items():
            packed = file.get_tensor(name)
            if name.endswith(".trellis"):
                kt, nt, width = raw.shape
                assert packed.shape == (12, nt, 3, width // 2, kt // 36, 2)
                # Inverse used by Inkling2LoopReference.quant_parts.
                packed = packed.transpose(0, 2, 4, 1, 3, 5).reshape(raw.shape)
            assert packed.dtype == raw.dtype
            assert packed.tobytes() == raw.tobytes()


def test_reference_reads_repacked_experts(checkpoint):
    pytest.importorskip("torch")
    from tools.weights_cli._inkling2_ref import Inkling2LoopReference

    output, tensors = checkpoint
    reference = Inkling2LoopReference(output, "cpu")
    for key, raw in tensors.items():
        if key.endswith(".trellis"):
            trellis, _, _ = reference.quant_parts(key.removesuffix(".trellis"))
            assert trellis.numpy().tobytes() == raw.tobytes()


@pytest.mark.parametrize(
    "shape,dtype,tag",
    [
        ((144, 48), "int16", "raw_exl3"),
        ((36, 144, 48), "int16", "raw_exl3"),
        ((72, 16, 48), "int16", "raw_exl3"),
        ((72, 144, 24), "int16", "raw_exl3"),
        ((72, 144, 48), "float16", "raw_exl3"),
        ((72, 144, 48), "int16", "moe_gate_k12_down_k6"),
    ],
)
def test_repack_rejects_invalid_experts(tmp_path, shape, dtype, tag):
    from tools.weights_cli._repack import convert

    source = tmp_path / "raw"
    source.mkdir()
    st.save_file(
        {"layer.experts.0.down.trellis": np.zeros(shape, dtype=dtype)},
        source / "model.safetensors",
        metadata={"layout_tag": tag},
    )
    output = tmp_path / "packed"
    with pytest.raises(ValueError, match="trellis|raw EXL3"):
        convert(source, output)
    assert not output.exists()


@pytest.mark.parametrize("packed_experts", [False, True])
def test_attention_repack_from_both_layouts(checkpoint, tmp_path, packed_experts):
    from tools.weights_cli._repack import convert

    packed, tensors = checkpoint
    source = tmp_path / "with-attention"
    source.mkdir()
    tag = "moe_gate_k12_down_k6" if packed_experts else "raw_exl3"
    if packed_experts:
        tensors = st.load_file(packed / "model.safetensors")
    original = {}
    for name, shape in [("q_proj.linear", (144, 192, 96)), ("o_proj.linear", (192, 144, 96))]:
        key = f"0.self_attn.{name}.trellis"
        tensors[key] = original[key] = np.arange(np.prod(shape), dtype=np.int16).reshape(shape)
    st.save_file(tensors, source / "model.safetensors", metadata={"layout_tag": tag})
    dest = tmp_path / "combined"
    result = convert(source, dest)
    assert result["layout_tag"] == "moe_attn_segmented" and result["attention"] == 2
    with st.safe_open(dest / "model.safetensors", framework="np") as f:
        for key, raw in original.items():
            segmented = f.get_tensor(key)
            kt, nt, _ = raw.shape
            assert segmented.shape == (12, nt, kt // 48, 48, 4, 2)
            np.testing.assert_array_equal(
                segmented.transpose(0, 2, 4, 1, 3, 5).reshape(raw.shape), raw
            )
        if packed_experts:
            for key in tensors.keys() - original.keys():
                np.testing.assert_array_equal(f.get_tensor(key), tensors[key])
