from __future__ import annotations

import os
import sys

import torch

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src import Dory2Config, Dory2ForCausalLM


def main() -> None:
    config = Dory2Config(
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
        layer_types=[
            "linear_attention",
            "full_attention",
            "linear_attention",
            "full_attention",
            "mlp",
            "linear_attention",
            "full_attention",
            "mlp",
        ],
    )
    model = Dory2ForCausalLM(config).eval()
    input_ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    loop_counts = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    with torch.inference_mode():
        output = model(
            input_ids=input_ids,
            loop_counts=loop_counts,
            use_cache=True,
        )
    print("logits shape:", tuple(output.logits.shape))
    print("cache entries:", len(output.past_key_values))


if __name__ == "__main__":
    main()
