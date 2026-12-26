from __future__ import annotations

import torch

from src import Dory2Config, Dory2ForCausalLM


TINY_LAYER_TYPES = [
    "linear_attention",
    "full_attention",
    "linear_attention",
    "full_attention",
    "mlp",
    "linear_attention",
    "full_attention",
    "mlp",
]


def tiny_config(**overrides):
    values = dict(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        linear_num_value_heads=4,
        linear_value_head_dim=8,
        linear_num_key_heads=2,
        linear_key_head_dim=8,
        linear_conv_kernel_dim=4,
        linear_num_householder=3,
        loop_conditioning_hidden_size=16,
        loop_adapter_rank=8,
        loop_conditioning_max_loops=4,
        num_hidden_layers=8,
        n_input_layers=2,
        n_recurrent_layers=4,
        n_output_layers=2,
        n_recurrent_loops=4,
        max_position_embeddings=32,
        layer_types=list(TINY_LAYER_TYPES),
    )
    values.update(overrides)
    return Dory2Config(**values)


def randomize(model, seed=0, std=0.05):
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_(mean=0.0, std=std, generator=generator)
    return model


def build_tiny_model(seed=0, **overrides):
    model = Dory2ForCausalLM(tiny_config(**overrides))
    randomize(model, seed=seed)
    return model
