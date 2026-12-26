from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import Dory2RMSNorm


@dataclass
class Dory2GatedDeltaProductState:
    conv_state: torch.Tensor
    recurrent_state: torch.Tensor


GatedDeltaProductState = Dory2GatedDeltaProductState


class Dory2GatedDeltaProduct(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.num_v_heads = config.linear_num_value_heads
        self.num_k_heads = config.linear_num_key_heads
        self.value_head_dim = config.linear_value_head_dim
        self.key_head_dim = config.linear_key_head_dim
        self.num_householder = config.linear_num_householder
        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.value_dim = self.num_v_heads * self.value_head_dim
        self.key_dim = self.num_k_heads * self.key_head_dim
        self.conv_dim = (
            self.num_householder * self.value_dim
            + (self.num_householder + 1) * self.key_dim
        )
        self.num_groups = self.value_dim // self.num_k_heads
        self.scaling = self.key_head_dim**-0.5

        self.z_proj = nn.Linear(self.hidden_size, self.value_dim, bias=False)
        self.v_proj = nn.Linear(
            self.hidden_size,
            self.num_householder * self.value_dim,
            bias=False,
        )
        self.k_proj = nn.Linear(
            self.hidden_size,
            self.num_householder * self.key_dim,
            bias=False,
        )
        self.q_proj = nn.Linear(self.hidden_size, self.key_dim, bias=False)
        self.b_proj = nn.Linear(
            self.hidden_size,
            self.num_householder * self.num_v_heads,
            bias=False,
        )
        self.a_proj = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.conv1d = nn.Conv1d(
            self.conv_dim,
            self.conv_dim,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            bias=False,
        )
        self.A_log = nn.Parameter(
            torch.log(
                torch.arange(1, self.num_v_heads + 1, dtype=torch.float32)
            )
        )
        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads))
        self.norm = Dory2RMSNorm(self.value_dim, eps=config.rms_norm_eps)
        self.out_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False)

    def zero_state(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ) -> Dory2GatedDeltaProductState:
        return Dory2GatedDeltaProductState(
            conv_state=torch.zeros(
                batch_size,
                self.conv_dim,
                self.conv_kernel_size - 1,
                device=device,
                dtype=dtype,
            ),
            recurrent_state=torch.zeros(
                batch_size,
                self.num_v_heads,
                self.value_head_dim,
                self.key_head_dim,
                device=device,
                dtype=dtype,
            ),
        )

    def _check_state(
        self, state: Dory2GatedDeltaProductState, batch_size: int
    ) -> None:
        expected_conv = (
            batch_size,
            self.conv_dim,
            self.conv_kernel_size - 1,
        )
        expected_recurrent = (
            batch_size,
            self.num_v_heads,
            self.value_head_dim,
            self.key_head_dim,
        )
        if tuple(state.conv_state.shape) != expected_conv:
            raise ValueError(
                f"conv_state shape {tuple(state.conv_state.shape)} does not "
                f"match expected {expected_conv}"
            )
        if tuple(state.recurrent_state.shape) != expected_recurrent:
            raise ValueError(
                "recurrent_state shape "
                f"{tuple(state.recurrent_state.shape)} does not match "
                f"expected {expected_recurrent}"
            )

    def forward(
        self,
        hidden_states: torch.Tensor,
        cache=None,
        layer_idx: int = 0,
        loop_idx: int = 0,
        state: Optional[Dory2GatedDeltaProductState] = None,
        return_state: bool = False,
    ):
        squeeze = hidden_states.ndim == 2
        if squeeze:
            hidden_states = hidden_states.unsqueeze(0)
        if hidden_states.ndim != 3:
            raise ValueError(
                "hidden_states must have shape [T, H] or [B, T, H]"
            )
        batch_size, seq_len, _ = hidden_states.shape
        input_dtype = hidden_states.dtype
        device = hidden_states.device

        if state is None and cache is not None:
            state = cache.gdp_get(layer_idx, loop_idx)
        if state is None:
            state = self.zero_state(batch_size, device, torch.float32)
        self._check_state(state, batch_size)

        z = self.z_proj(hidden_states)
        v = self.v_proj(hidden_states)
        k = self.k_proj(hidden_states)
        q = self.q_proj(hidden_states)
        b = self.b_proj(hidden_states)
        a = self.a_proj(hidden_states)

        mixed = torch.cat([v, k, q], dim=-1)
        mixed = mixed.transpose(1, 2).to(torch.float32)
        mask = cache.chunk_mask if cache is not None else None
        if mask is not None:
            # Pack valid tokens in order so padding never shifts the causal
            # convolution window. Restore the original positions below.
            order = (~mask).long().argsort(dim=1, stable=True)
            mixed = mixed.gather(2, order[:, None, :].expand_as(mixed))
        conv_state = state.conv_state.to(device=device, dtype=torch.float32)
        kernel_size = self.conv_kernel_size
        if kernel_size > 1:
            full = torch.cat([conv_state, mixed], dim=-1)
        else:
            full = mixed
        weight = self.conv1d.weight.to(torch.float32).reshape(
            self.conv_dim, kernel_size
        )
        conv = None
        for index in range(kernel_size):
            term = (
                weight[:, index].view(1, self.conv_dim, 1)
                * full[:, :, index : index + seq_len]
            )
            conv = term if conv is None else conv + term
        conv = F.silu(conv)
        if mask is not None:
            positions = mask.long().cumsum(dim=1)
            indices = (positions - 1).clamp_min(0)
            conv = conv.gather(2, indices[:, None, :].expand_as(conv))
            tail = positions[:, -1:] + torch.arange(kernel_size - 1, device=device)
            new_conv_state = full.gather(2, tail[:, None, :].expand_as(conv_state))
        elif kernel_size > 1:
            new_conv_state = full[:, :, -(kernel_size - 1) :].contiguous()
        else:
            new_conv_state = torch.zeros(
                batch_size,
                self.conv_dim,
                0,
                device=device,
                dtype=torch.float32,
            )
        conv = conv.transpose(1, 2)

        num_householder = self.num_householder
        value_dim = self.value_dim
        key_dim = self.key_dim
        v_end = num_householder * value_dim
        k_end = v_end + num_householder * key_dim
        value = conv[..., :v_end].reshape(
            batch_size,
            seq_len,
            num_householder,
            self.num_v_heads,
            self.value_head_dim,
        )
        key = conv[..., v_end:k_end].reshape(
            batch_size,
            seq_len,
            num_householder,
            self.num_k_heads,
            self.key_head_dim,
        )
        query = conv[..., k_end:].reshape(
            batch_size, seq_len, self.num_k_heads, self.key_head_dim
        )

        key = key * torch.rsqrt(
            key.pow(2).sum(dim=-1, keepdim=True) + 1e-6
        )
        query = query * torch.rsqrt(
            query.pow(2).sum(dim=-1, keepdim=True) + 1e-6
        )
        head_repeats = self.num_v_heads // self.num_k_heads
        key = key.repeat_interleave(head_repeats, dim=3)
        query = query.repeat_interleave(head_repeats, dim=2)

        beta = torch.sigmoid(
            b.to(torch.float32).reshape(
                batch_size, seq_len, num_householder, self.num_v_heads
            )
        )
        gates = -torch.exp(self.A_log.to(torch.float32)) * F.softplus(
            a.to(torch.float32) + self.dt_bias.to(torch.float32)
        )
        recurrent_state = state.recurrent_state.to(
            device=device, dtype=torch.float32
        ).clone()

        output = torch.empty(
            batch_size,
            seq_len,
            self.num_v_heads,
            self.value_head_dim,
            dtype=torch.float32,
            device=device,
        )
        for token_idx in range(seq_len):
            previous_state = recurrent_state
            decay = torch.exp(gates[:, token_idx, :])
            recurrent_state = recurrent_state * decay[:, :, None, None]
            for step_idx in range(num_householder):
                key_step = key[:, token_idx, step_idx]
                value_step = value[:, token_idx, step_idx]
                beta_step = beta[:, token_idx, step_idx]
                prediction = torch.einsum(
                    "bhvk,bhk->bhv", recurrent_state, key_step
                )
                delta = (value_step - prediction) * beta_step[:, :, None]
                recurrent_state = (
                    recurrent_state
                    + delta[:, :, :, None] * key_step[:, :, None, :]
                )
            if mask is not None:
                recurrent_state = torch.where(
                    mask[:, token_idx, None, None, None], recurrent_state, previous_state
                )
            query_step = query[:, token_idx] * self.scaling
            output[:, token_idx] = torch.einsum(
                "bhvk,bhk->bhv", recurrent_state, query_step
            )

        gated = output.reshape(batch_size, seq_len, value_dim) * F.silu(
            z.to(torch.float32).reshape(batch_size, seq_len, value_dim)
        )
        grouped = gated.reshape(
            batch_size, seq_len, self.num_k_heads, self.num_groups
        )
        normalized = grouped * torch.rsqrt(
            grouped.pow(2).mean(dim=-1, keepdim=True) + self.norm.eps
        )
        normalized = normalized.reshape(
            batch_size, seq_len, value_dim
        ) * self.norm.weight.to(torch.float32)
        output = self.out_proj(normalized.to(input_dtype))

        new_state = Dory2GatedDeltaProductState(
            conv_state=new_conv_state,
            recurrent_state=recurrent_state.contiguous(),
        )
        if cache is not None:
            cache.gdp_set(layer_idx, loop_idx, new_state)
        if squeeze:
            output = output.squeeze(0)
        if return_state:
            return output, new_state
        return output
