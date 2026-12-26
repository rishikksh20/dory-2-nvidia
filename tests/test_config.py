from __future__ import annotations

import json

import pytest

from src import (
    DORY2_DEFAULT_LAYER_PATTERN,
    Dory2Config,
    build_loop_condition_specs,
    loop_table_offset,
    loop_table_row,
)


def test_default_config_layout():
    config = Dory2Config()
    assert config.model_type == "dory2"
    assert config.vocab_size == 131072
    assert config.hidden_size == 3072
    assert config.num_hidden_layers == 52
    assert config.n_input_layers == 14
    assert config.n_recurrent_layers == 24
    assert config.n_output_layers == 14
    assert config.n_recurrent_loops == 4
    assert config.layer_types == [
        {
            "M": "linear_attention",
            "*": "full_attention",
            "-": "mlp",
        }[kind]
        for kind in DORY2_DEFAULT_LAYER_PATTERN
    ]
    assert len(config.layer_types) == 52
    assert [
        index
        for index, kind in enumerate(config.layer_types)
        if kind == "full_attention"
    ] == [5, 12, 19, 26, 33, 42]
    assert config.layer_types.count("linear_attention") == 23
    assert config.layer_types.count("mlp") == 23
    assert list(config.input_layer_indices) == list(range(14))
    assert list(config.recurrent_layer_indices) == list(range(14, 38))
    assert list(config.output_layer_indices) == list(range(38, 52))
    assert config.is_recurrent_layer(14)
    assert config.is_recurrent_layer(37)
    assert not config.is_recurrent_layer(38)
    assert config.is_hybrid


@pytest.mark.parametrize("cache_mode", ["per_loop", "last_loop"])
def test_config_roundtrip(tmp_path, cache_mode):
    original = Dory2Config(
        architectures=["Dory2ForCausalLM"],
        recurrent_kv_cache_mode=cache_mode,
    )
    original.save_pretrained(tmp_path)
    restored = Dory2Config.from_pretrained(tmp_path)
    assert isinstance(restored, Dory2Config)
    assert restored.layer_types == original.layer_types
    assert restored.recurrent_kv_cache_mode == cache_mode
    assert restored.to_dict() == original.to_dict()
    assert (
        Dory2Config.from_dict(restored.to_dict()).to_dict()
        == restored.to_dict()
    )
    with open(tmp_path / "config.json", "r", encoding="utf-8") as handle:
        saved = json.load(handle)
    assert saved["model_type"] == "dory2"
    assert saved["layer_types"] == original.layer_types


def test_config_serializes_torch_dtype(tmp_path):
    config = Dory2Config(dtype=__import__("torch").bfloat16)
    config.save_pretrained(tmp_path)
    with open(tmp_path / "config.json", "r", encoding="utf-8") as handle:
        saved = json.load(handle)
    assert saved["dtype"] == "bfloat16"
    restored = Dory2Config.from_pretrained(tmp_path)
    assert restored.dtype == "bfloat16"


def test_config_special_token_types():
    config = Dory2Config(
        eos_token_id=[11, 12], bos_token_id=None, pad_token_id=None
    )
    assert config.eos_token_id == [11, 12]
    assert config.bos_token_id is None
    assert config.pad_token_id is None


def test_config_overrides_and_update():
    config = Dory2Config()
    config.update({"n_recurrent_loops": 2})
    assert config.n_recurrent_loops == 2
    assert Dory2Config(**config.to_dict()) == config


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"n_recurrent_loops": 0}, "must be positive"),
        ({"n_recurrent_loops": 1.5}, "n_recurrent_loops"),
        ({"recurrent_kv_cache_mode": "last"}, "recurrent_kv_cache_mode"),
        ({"n_recurrent_layers": 22}, "partitions"),
        ({"layer_types": []}, "num_hidden_layers"),
        ({"layer_types": ["moe"] * 52}, "Dory2.0 layers"),
        ({"linear_num_key_heads": 7}, "divisible"),
        ({"head_dim": 0}, "dimensions"),
        ({"loop_conditioning_hidden_size": 255}, "must be even"),
        ({"hidden_act": "silu"}, "relu2"),
        ({"num_loops": 2}, "Convert legacy configs"),
        ({"hybrid_layer_pattern": "M" * 52}, "Convert legacy configs"),
        ({"loop_cond_dim": 256}, "Convert legacy configs"),
    ],
)
def test_config_rejects_incompatible_architecture(overrides, match):
    with pytest.raises(ValueError, match=match):
        Dory2Config(**overrides)


@pytest.mark.parametrize(
    "marker",
    [
        {},
        {"version": 2, "allocation": "x.json"},
        {"version": True, "allocation": "x.json"},
        {"version": 1},
        {"version": 1, "allocation": ""},
        {"version": 1, "allocation": 1},
    ],
)
def test_config_rejects_invalid_per_tensor_quantization(marker):
    with pytest.raises(ValueError, match="per_tensor_quantization"):
        Dory2Config(per_tensor_quantization=marker)


def test_config_per_tensor_quantization_roundtrip(tmp_path):
    marker = {"version": 1, "allocation": "quantization_allocation.json"}
    config = Dory2Config(per_tensor_quantization=marker)
    config.save_pretrained(tmp_path)
    restored = Dory2Config.from_pretrained(tmp_path)
    assert restored.per_tensor_quantization == marker


def test_loop_table_offsets_and_specs():
    assert [loop_table_offset(k) for k in range(1, 5)] == [0, 2, 5, 9]
    assert loop_table_row(1, 0) == 0
    assert loop_table_row(1, 1) == 1
    assert loop_table_row(2, 0) == 2
    assert loop_table_row(2, 2) == 4
    assert loop_table_row(3, 0) == 5
    assert loop_table_row(3, 3) == 8
    assert loop_table_row(4, 0) == 9
    assert loop_table_row(4, 4) == 13
    specs = build_loop_condition_specs(4, 4)
    assert len(specs) == 14
    assert [spec.row for spec in specs] == list(range(14))
    spec = specs[loop_table_row(3, 1)]
    assert spec.loop_count == 3
    assert spec.step == 1
    assert spec.progress == pytest.approx(2.0 / 3.0)
    assert spec.budget == pytest.approx(0.75)
    output_spec = specs[loop_table_row(2, 2)]
    assert output_spec.progress == pytest.approx(1.0)
    assert output_spec.budget == pytest.approx(0.5)
    first_spec = specs[loop_table_row(1, 0)]
    assert first_spec.progress == pytest.approx(1.0)
    assert first_spec.budget == pytest.approx(0.25)
    capped = build_loop_condition_specs(6, 4)
    assert capped[loop_table_row(6, 0)].budget == pytest.approx(1.0)
    assert len(capped) == sum(range(2, 8))
