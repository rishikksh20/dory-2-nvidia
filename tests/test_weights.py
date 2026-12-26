from __future__ import annotations

import os

import pytest
import torch
from safetensors.torch import load_file, save_file

from conftest import build_tiny_model, tiny_config
from src import (
    Dory2Config,
    Dory2ForCausalLM,
    load_weights,
    resolve_checkpoint_files,
    resolve_dtype,
)


def _tokens(seed=0):
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(0, 64, (2, 4), generator=generator)


def test_save_and_load_safetensors_roundtrip(tmp_path):
    model = build_tiny_model(seed=50)
    saved = model.save_pretrained(tmp_path)
    assert os.fspath(saved) == str(tmp_path)
    assert (tmp_path / "config.json").is_file()
    assert (tmp_path / "model.safetensors").is_file()
    loaded = Dory2ForCausalLM.from_pretrained(tmp_path)
    assert loaded.config.layer_types == model.config.layer_types
    assert loaded.config.recurrent_kv_cache_mode == "per_loop"
    state = model.state_dict()
    loaded_state = loaded.state_dict()
    assert state.keys() == loaded_state.keys()
    for name in state:
        torch.testing.assert_close(state[name], loaded_state[name])
    tokens = _tokens(51)
    with torch.inference_mode():
        torch.testing.assert_close(
            model(tokens, use_cache=False).logits,
            loaded(tokens, use_cache=False).logits,
        )
    assert loaded._name_or_path == str(tmp_path)
    assert not loaded.training


def test_save_and_load_pytorch_bin_roundtrip(tmp_path):
    model = build_tiny_model(seed=52)
    model.save_pretrained(tmp_path, safe_serialization=False)
    assert (tmp_path / "pytorch_model.bin").is_file()
    assert not (tmp_path / "model.safetensors").exists()
    loaded = Dory2ForCausalLM.from_pretrained(tmp_path)
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, loaded.state_dict()[name])


@pytest.mark.parametrize("safe_serialization", [True, False])
def test_save_pretrained_sharding_roundtrip(tmp_path, safe_serialization):
    model = build_tiny_model(seed=67)
    target = tmp_path / f"sharded_{safe_serialization}"
    model.save_pretrained(
        target,
        safe_serialization=safe_serialization,
        max_shard_size="10KB",
    )
    index_name = (
        "model.safetensors.index.json"
        if safe_serialization
        else "pytorch_model.bin.index.json"
    )
    assert (target / index_name).is_file()
    import json

    with open(target / index_name, "r", encoding="utf-8") as handle:
        index = json.load(handle)
    shard_files = set(index["weight_map"].values())
    assert len(shard_files) > 1
    for filename in shard_files:
        assert (target / filename).is_file()
    assert index["metadata"]["total_size"] > 0
    loaded = Dory2ForCausalLM.from_pretrained(target)
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, loaded.state_dict()[name])
    invalid_dir = tmp_path / f"invalid_{safe_serialization}"
    with pytest.raises(ValueError, match="max_shard_size"):
        model.save_pretrained(invalid_dir, max_shard_size="nope")
    with pytest.raises(ValueError, match="max_shard_size"):
        model.save_pretrained(invalid_dir, max_shard_size=0)


def test_from_pretrained_dtype_and_device(tmp_path):
    model = build_tiny_model(seed=53)
    model.save_pretrained(tmp_path)
    loaded_bf16 = Dory2ForCausalLM.from_pretrained(
        tmp_path, dtype="bfloat16", device="cpu"
    )
    assert all(
        parameter.dtype == torch.bfloat16
        for parameter in loaded_bf16.parameters()
    )
    assert all(
        parameter.device.type == "cpu"
        for parameter in loaded_bf16.parameters()
    )
    loaded_torch_bf16 = Dory2ForCausalLM.from_pretrained(
        tmp_path, torch_dtype=torch.bfloat16
    )
    assert loaded_torch_bf16.model.embed_tokens.weight.dtype == torch.bfloat16
    loaded_fp64 = Dory2ForCausalLM.from_pretrained(
        tmp_path, dtype="float64", device=torch.device("cpu")
    )
    assert loaded_fp64.lm_head.weight.dtype == torch.float64
    config_dtype = tiny_config(dtype="float16")
    dtype_model = Dory2ForCausalLM(config_dtype)
    dtype_dir = tmp_path / "config_dtype"
    dtype_model.save_pretrained(dtype_dir)
    loaded_fp16 = Dory2ForCausalLM.from_pretrained(dtype_dir)
    assert loaded_fp16.model.norm_f.weight.dtype == torch.float16
    with torch.inference_mode():
        tokens = _tokens(54)
        output = loaded_bf16(tokens, use_cache=False).logits
        assert output.dtype == torch.bfloat16
        assert output.shape == (2, 4, 64)


@pytest.mark.parametrize(
    "value,expected",
    [
        (None, None),
        ("auto", None),
        ("float32", torch.float32),
        ("fp32", torch.float32),
        ("float16", torch.float16),
        ("half", torch.float16),
        ("bfloat16", torch.bfloat16),
        ("bf16", torch.bfloat16),
        ("torch.bfloat16", torch.bfloat16),
        ("float64", torch.float64),
        (torch.float16, torch.float16),
    ],
)
def test_resolve_dtype(value, expected):
    assert resolve_dtype(value) is expected


def test_resolve_dtype_rejects_unknown():
    with pytest.raises(ValueError, match="Unsupported dtype"):
        resolve_dtype("int8")
    with pytest.raises(ValueError, match="Unsupported dtype"):
        resolve_dtype(123)


def test_load_weights_strict_and_non_strict_errors():
    model = build_tiny_model(seed=55)
    state = {name: value.clone() for name, value in model.state_dict().items()}
    missing_name = "model.layers.0.norm.weight"
    missing_state = dict(state)
    missing_state.pop(missing_name)
    with pytest.raises(RuntimeError, match="Missing key"):
        load_weights(model, missing_state)
    unexpected_state = dict(state)
    unexpected_state["unexpected.weight"] = torch.zeros(1)
    with pytest.raises(RuntimeError, match="Unexpected key"):
        load_weights(model, unexpected_state)
    bad_shape_state = dict(state)
    bad_shape_state[missing_name] = torch.zeros(3)
    with pytest.raises(ValueError, match=missing_name):
        load_weights(model, bad_shape_state)
    target = build_tiny_model(seed=56)
    missing, unexpected = load_weights(
        target, missing_state, strict=False
    )
    assert missing == [missing_name]
    assert unexpected == []
    mixed = dict(missing_state)
    mixed["unexpected.weight"] = torch.zeros(1)
    target2 = build_tiny_model(seed=56)
    missing, unexpected = load_weights(target2, mixed, strict=False)
    assert missing == [missing_name]
    assert unexpected == ["unexpected.weight"]
    for name in state:
        if name != missing_name:
            torch.testing.assert_close(
                target2.state_dict()[name], state[name]
            )


def test_load_weights_from_safetensors_and_bin_single_files(tmp_path):
    model = build_tiny_model(seed=57)
    state = {
        name: value.detach().cpu().contiguous()
        for name, value in model.state_dict().items()
    }
    safetensors_dir = tmp_path / "safetensors_single"
    bin_dir = tmp_path / "bin_single"
    safetensors_dir.mkdir()
    bin_dir.mkdir()
    safe_path = safetensors_dir / "weights.safetensors"
    save_file(state, str(safe_path))
    target = build_tiny_model(seed=58)
    missing, unexpected = load_weights(target, safe_path)
    assert missing == [] and unexpected == []
    for name in state:
        torch.testing.assert_close(target.state_dict()[name], state[name])
    bin_path = bin_dir / "weights.bin"
    torch.save(state, bin_path)
    target_bin = build_tiny_model(seed=59)
    missing, unexpected = load_weights(target_bin, str(bin_path))
    assert missing == [] and unexpected == []
    for name in state:
        torch.testing.assert_close(target_bin.state_dict()[name], state[name])


def test_load_weights_glob_and_sharded_index(tmp_path):
    model = build_tiny_model(seed=60)
    state = {
        name: value.detach().cpu().contiguous()
        for name, value in model.state_dict().items()
    }
    glob_dir = tmp_path / "glob"
    glob_dir.mkdir()
    names = list(state)
    split = len(names) // 2
    save_file(
        {name: state[name] for name in names[:split]},
        str(glob_dir / "part_a.safetensors"),
    )
    save_file(
        {name: state[name] for name in names[split:]},
        str(glob_dir / "part_b.safetensors"),
    )
    target = build_tiny_model(seed=61)
    missing, unexpected = load_weights(
        target, os.path.join(glob_dir, "*.safetensors")
    )
    assert missing == [] and unexpected == []
    for name in state:
        torch.testing.assert_close(target.state_dict()[name], state[name])
    with pytest.raises(FileNotFoundError, match="matched"):
        resolve_checkpoint_files(os.path.join(glob_dir, "*.nomatch"))

    shard_dir = tmp_path / "sharded"
    shard_dir.mkdir()
    model.config.save_pretrained(shard_dir)
    shards = {"model-00001-of-00002.safetensors": {}, "model-00002-of-00002.safetensors": {}}
    weight_map = {}
    for index, name in enumerate(names):
        filename = names and (
            "model-00001-of-00002.safetensors"
            if index < split
            else "model-00002-of-00002.safetensors"
        )
        shards[filename][name] = state[name]
        weight_map[name] = filename
    for filename, shard_state in shards.items():
        save_file(shard_state, str(shard_dir / filename))
    import json

    with open(
        shard_dir / "model.safetensors.index.json", "w", encoding="utf-8"
    ) as handle:
        json.dump({"metadata": {}, "weight_map": weight_map}, handle)
    target_sharded = build_tiny_model(seed=62)
    missing, unexpected = load_weights(target_sharded, shard_dir)
    assert missing == [] and unexpected == []
    for name in state:
        torch.testing.assert_close(
            target_sharded.state_dict()[name], state[name]
        )
    loaded = Dory2ForCausalLM.from_pretrained(shard_dir)
    tokens = _tokens(63)
    with torch.inference_mode():
        torch.testing.assert_close(
            loaded(tokens, use_cache=False).logits,
            target_sharded(tokens, use_cache=False).logits,
        )


def test_from_pretrained_overrides_and_config_sources(tmp_path):
    model = build_tiny_model(seed=64)
    model.save_pretrained(tmp_path)
    loaded = Dory2ForCausalLM.from_pretrained(
        tmp_path,
        n_recurrent_loops=3,
        recurrent_kv_cache_mode="last_loop",
    )
    assert loaded.config.n_recurrent_loops == 3
    assert loaded.config.recurrent_kv_cache_mode == "last_loop"
    tokens = _tokens(65)
    assert loaded(tokens, use_cache=True).logits.shape == (2, 4, 64)
    config = tiny_config(n_recurrent_loops=2)
    loaded_config = Dory2ForCausalLM.from_pretrained(
        tmp_path,
        config=config,
        local_files_only=True,
    )
    assert loaded_config.config.n_recurrent_loops == 2
    assert loaded_config.config.layer_types == model.config.layer_types
    loaded_dict = Dory2ForCausalLM.from_pretrained(
        tmp_path, config=model.config.to_dict()
    )
    assert loaded_dict.config.to_dict() == model.config.to_dict()


def test_from_pretrained_missing_files_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        Dory2ForCausalLM.from_pretrained(tmp_path)
    model = build_tiny_model(seed=66)
    model.save_pretrained(tmp_path)
    state = load_file(str(tmp_path / "model.safetensors"))
    state.pop("model.layers.0.norm.weight")
    save_file(state, str(tmp_path / "model.safetensors"))
    with pytest.raises(RuntimeError, match="Missing key"):
        Dory2ForCausalLM.from_pretrained(tmp_path)
    with pytest.raises(RuntimeError, match="Missing key"):
        Dory2ForCausalLM.from_pretrained(tmp_path, strict=True)
    relaxed = Dory2ForCausalLM.from_pretrained(tmp_path, strict=False)
    assert relaxed is not None


def test_resolve_checkpoint_priority(tmp_path):
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "model.safetensors").write_bytes(b"")
    (tmp_path / "other.safetensors").write_bytes(b"")
    files = resolve_checkpoint_files(tmp_path)
    assert files == [str(tmp_path / "model.safetensors")]
    single = tmp_path / "single.bin"
    resolve_dtype("float32")
    single.write_bytes(b"")
    assert resolve_checkpoint_files(single) == [str(single)]


def test_mixed_checkpoint_and_dense_export(tmp_path):
    marker = {"version": 1, "allocation": "quantization_allocation.json"}
    model = build_tiny_model(seed=85, per_tensor_quantization=marker)
    state = model.state_dict()
    nv = "model.layers.0.mixer.q_proj.weight"
    mx = "lm_head.weight"
    rows = state[nv].shape[0]
    # Each byte contains +0.5 and -6, low nibble first.
    state[nv] = torch.full((rows, 16), 0xF1, dtype=torch.uint8)
    state[mx] = torch.full_like(state[mx], 1.5).to(torch.float8_e4m3fn)
    scales = {
        nv + "_scale": torch.tensor([[2., 4.]]).repeat(rows, 1).to(torch.float8_e4m3fn),
        nv + "_scale_2": torch.tensor(0.5),
        mx + "_scale": torch.full((64, 1), 128, dtype=torch.uint8),
    }
    model.config.save_pretrained(tmp_path)
    save_file(state, tmp_path / "part1.safetensors")
    save_file(scales, tmp_path / "part2.safetensors")
    loaded = Dory2ForCausalLM.from_pretrained(tmp_path)
    expected = torch.tensor([0.5, -6.] * 8 + [1., -12.] * 8)
    torch.testing.assert_close(loaded.state_dict()[nv], expected.repeat(rows, 1))
    torch.testing.assert_close(loaded.lm_head.weight, torch.full((64, 32), 3.))
    loaded.save_pretrained(tmp_path / "dense")
    restored = Dory2ForCausalLM.from_pretrained(tmp_path / "dense")
    assert restored.config.per_tensor_quantization is None
    assert loaded.config.per_tensor_quantization == marker
    torch.testing.assert_close(restored.state_dict(), loaded.state_dict())


def test_reject_missing_or_invalid_quantization_scales():
    model = build_tiny_model(seed=86)
    name = "lm_head.weight"
    packed = {name: torch.zeros(64, 16, dtype=torch.uint8)}
    with pytest.raises(ValueError, match="Missing quantization scale"):
        load_weights(model, packed, strict=False)
    packed[name + "_scale"] = torch.ones(64, 2).to(torch.float8_e4m3fn)
    with pytest.raises(ValueError, match="NVFP4 scales"):
        load_weights(model, packed, strict=False)
    packed[name + "_scale_2"] = torch.tensor(1.)
    packed[name + "_scale"] = torch.ones(64, 3).to(torch.float8_e4m3fn)
    with pytest.raises(ValueError, match="shape"):
        load_weights(model, packed, strict=False)
