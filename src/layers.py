from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class Dory2RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps
        self.hidden_size = hidden_size

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        dtype = hidden_states.dtype
        normalized = hidden_states.float()
        variance = normalized.pow(2).mean(dim=-1, keepdim=True)
        normalized = normalized * torch.rsqrt(variance + self.eps)
        return normalized.to(dtype) * self.weight


RMSNorm = Dory2RMSNorm


class Dory2MLP(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.up_proj = nn.Linear(
            config.hidden_size, config.intermediate_size, bias=False
        )
        self.down_proj = nn.Linear(
            config.intermediate_size, config.hidden_size, bias=False
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.up_proj(hidden_states)
        return self.down_proj(F.relu(hidden_states).square())


def repeat_kv_heads(
    hidden_states: torch.Tensor, num_attention_heads: int
) -> torch.Tensor:
    num_kv_heads = hidden_states.shape[1]
    if num_kv_heads == num_attention_heads:
        return hidden_states
    if num_attention_heads % num_kv_heads:
        raise ValueError(
            "num_attention_heads must be divisible by num_key_value_heads"
        )
    repeats = num_attention_heads // num_kv_heads
    batch, _, seq_len, head_dim = hidden_states.shape
    expanded = hidden_states[:, :, None, :, :].expand(
        batch, num_kv_heads, repeats, seq_len, head_dim
    )
    return expanded.reshape(batch, num_attention_heads, seq_len, head_dim)


def causal_sdpa(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    history_len: int = 0,
    attention_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    seq_len = query.shape[2]
    total_len = key.shape[2]
    if total_len != history_len + seq_len:
        raise ValueError(
            f"key length {total_len} does not match history {history_len} + "
            f"query length {seq_len}"
        )
    num_heads = query.shape[1]
    key = repeat_kv_heads(key, num_heads)
    value = repeat_kv_heads(value, num_heads)
    mask = torch.ones(
        (seq_len, total_len), dtype=torch.bool, device=query.device
    )
    if seq_len > 1:
        rows = torch.arange(seq_len, device=query.device).unsqueeze(1)
        cols = torch.arange(seq_len, device=query.device).unsqueeze(0)
        mask[:, history_len:] = cols <= rows
    mask = mask.unsqueeze(0).unsqueeze(0)
    if attention_mask is not None:
        mask = mask & attention_mask[:, None, None, -total_len:]
    return F.scaled_dot_product_attention(
        query,
        key,
        value,
        attn_mask=mask,
        dropout_p=0.0,
        is_causal=False,
        scale=query.shape[-1] ** -0.5,
    )


class Dory2Attention(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.scaling = self.head_dim**-0.5
        self.q_proj = nn.Linear(
            self.hidden_size, self.num_heads * self.head_dim, bias=False
        )
        self.k_proj = nn.Linear(
            self.hidden_size, self.num_key_value_heads * self.head_dim, bias=False
        )
        self.v_proj = nn.Linear(
            self.hidden_size, self.num_key_value_heads * self.head_dim, bias=False
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dim, self.hidden_size, bias=False
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        cache=None,
        layer_idx: int = 0,
        loop_idx: int = 0,
        active: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        squeeze = hidden_states.ndim == 2
        if squeeze:
            hidden_states = hidden_states.unsqueeze(0)
        batch, seq_len, _ = hidden_states.shape
        query = self.q_proj(hidden_states).view(
            batch, seq_len, self.num_heads, self.head_dim
        )
        key = self.k_proj(hidden_states).view(
            batch, seq_len, self.num_key_value_heads, self.head_dim
        )
        value = self.v_proj(hidden_states).view(
            batch, seq_len, self.num_key_value_heads, self.head_dim
        )
        query = query.transpose(1, 2)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)
        if cache is None:
            output = causal_sdpa(query, key, value, history_len=0)
        else:
            output = cache.attend_kv(
                layer_idx,
                loop_idx,
                query,
                key,
                value,
                active=active,
            )
        output = output.transpose(1, 2).reshape(
            batch, seq_len, self.num_heads * self.head_dim
        )
        output = self.o_proj(output)
        if squeeze:
            output = output.squeeze(0)
        return output
