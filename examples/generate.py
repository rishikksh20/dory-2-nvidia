from __future__ import annotations

import argparse
import os
import sys
from typing import Optional

import torch

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src import Dory2Config, Dory2ForCausalLM


def build_tiny_config() -> Dory2Config:
    return Dory2Config(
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


def parse_token_ids(text: str) -> list[int]:
    return [int(part.strip()) for part in text.split(",") if part.strip()]


def parse_loop_counts(text: Optional[str]):
    if text is None:
        return None
    values = parse_token_ids(text)
    if not values:
        raise ValueError("--loop-counts must contain at least one integer")
    if len(values) == 1:
        return values[0]
    return torch.tensor(values, dtype=torch.long)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run cached Dory2.0 generation."
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Local checkpoint directory or Hugging Face repo id.",
    )
    parser.add_argument(
        "--prompt",
        default="1,2,3,4",
        help="Prompt text for a tokenizer or comma-separated token ids.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--loop-counts", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--dtype", default=None)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--do-sample", action="store_true")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    tokenizer = None
    if args.model is not None:
        model = Dory2ForCausalLM.from_pretrained(
            args.model,
            device=args.device,
            dtype=args.dtype,
            local_files_only=args.local_files_only,
        )
        try:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(
                args.model,
                local_files_only=args.local_files_only,
            )
        except Exception:
            tokenizer = None
    else:
        torch.manual_seed(0)
        model = Dory2ForCausalLM(build_tiny_config()).eval()
    if tokenizer is not None:
        encoded = tokenizer(args.prompt, return_tensors="pt")
        input_ids = encoded["input_ids"]
    else:
        input_ids = torch.tensor(
            [parse_token_ids(args.prompt)], dtype=torch.long
        )
    output = model.generate(
        input_ids=input_ids,
        max_new_tokens=args.max_new_tokens,
        loop_counts=parse_loop_counts(args.loop_counts),
        use_cache=not args.no_cache,
        do_sample=args.do_sample,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
    )
    if input_ids.ndim == 1:
        output = output.unsqueeze(0)
    print("generated token ids:", output[0].tolist())
    if tokenizer is not None:
        print(tokenizer.decode(output[0], skip_special_tokens=True))


if __name__ == "__main__":
    main()
