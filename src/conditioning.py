from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import Dory2RMSNorm


def sinusoidal_loop_embedding(
    value,
    dim: int,
    like: Optional[torch.Tensor] = None,
    *,
    device: Optional[torch.device] = None,
    dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    if dim <= 0 or dim % 2:
        raise ValueError(f"sinusoidal embedding dim must be positive and even, got {dim}")
    if like is not None:
        device = like.device
        dtype = like.dtype
    if dtype is None:
        dtype = torch.float32
    half = dim // 2
    freqs = torch.exp(
        -math.log(100.0)
        * torch.arange(half, device=device, dtype=torch.float32)
        / half
    )
    tensor = torch.as_tensor(
        value, device=device, dtype=torch.float32
    )
    if tensor.ndim == 0:
        args = tensor * freqs * 100.0
    else:
        args = tensor.unsqueeze(-1) * freqs * 100.0
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1).to(
        dtype=dtype
    )


class Dory2LoopConditioner(nn.Module):
    def __init__(self, cond_dim: int) -> None:
        super().__init__()
        self.cond_dim = cond_dim
        self.mlp = nn.Sequential(
            nn.Linear(2 * cond_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )

    def forward(self, progress: float, budget: float) -> torch.Tensor:
        like = self.mlp[0].bias
        progress_embedding = sinusoidal_loop_embedding(
            progress, self.cond_dim, like
        )
        budget_embedding = sinusoidal_loop_embedding(budget, self.cond_dim, like)
        return self.mlp(torch.cat([progress_embedding, budget_embedding], dim=-1))


@dataclass
class Dory2SublayerVectors:
    scale: torch.Tensor
    shift: torch.Tensor
    adapter_gate: Optional[torch.Tensor]
    gate: torch.Tensor


@dataclass
class Dory2SeamVectors:
    entry_scale: torch.Tensor
    entry_shift: torch.Tensor
    input_mix: Optional[torch.Tensor]
    exit_gate: torch.Tensor


class Dory2LoopConditioning(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        hidden_size = config.hidden_size
        cond_dim = config.loop_conditioning_hidden_size
        rank = config.loop_adapter_rank
        self.hidden_size = hidden_size
        self.cond_dim = cond_dim
        self.adapter_rank = rank
        self.gamma_head = nn.Linear(cond_dim, hidden_size)
        self.beta_head = nn.Linear(cond_dim, hidden_size)
        self.gate_head = nn.Linear(cond_dim, hidden_size)
        if rank:
            self.adapter_gate = nn.Linear(cond_dim, rank)
            self.down_proj = nn.Linear(hidden_size, rank, bias=False)
            self.up_proj = nn.Linear(rank, hidden_size, bias=False)
        else:
            self.adapter_gate = None
            self.down_proj = None
            self.up_proj = None

    def vectors(self, conditioning: torch.Tensor) -> Dory2SublayerVectors:
        return Dory2SublayerVectors(
            scale=1.0 + self.gamma_head(conditioning),
            shift=self.beta_head(conditioning),
            adapter_gate=(
                self.adapter_gate(conditioning)
                if self.adapter_gate is not None
                else None
            ),
            gate=1.0 + self.gate_head(conditioning),
        )

    def modulate(
        self, normed: torch.Tensor, vectors: Dory2SublayerVectors
    ) -> torch.Tensor:
        output = vectors.scale * normed + vectors.shift
        if self.up_proj is not None:
            adapter = self.down_proj(output)
            output = output + self.up_proj(vectors.adapter_gate * adapter)
        return output


Dory2SublayerConditioning = Dory2LoopConditioning


class Dory2LoopSeam(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        hidden_size = config.hidden_size
        cond_dim = config.loop_conditioning_hidden_size
        self.entry_norm = Dory2RMSNorm(hidden_size, eps=config.rms_norm_eps)
        self.entry_gamma = nn.Linear(cond_dim, hidden_size)
        self.entry_beta = nn.Linear(cond_dim, hidden_size)
        self.exit_gate = nn.Linear(cond_dim, hidden_size)
        if config.loop_input_mixing:
            self.input_mix = nn.Linear(cond_dim, hidden_size)
        else:
            self.input_mix = None

    def vectors(
        self, conditioning: torch.Tensor, loop_idx: int
    ) -> Dory2SeamVectors:
        prior = 1.0 if loop_idx == 0 else 0.0
        return Dory2SeamVectors(
            entry_scale=1.0 + self.entry_gamma(conditioning),
            entry_shift=self.entry_beta(conditioning),
            input_mix=(
                self.input_mix(conditioning)
                if self.input_mix is not None
                else None
            ),
            exit_gate=prior + self.exit_gate(conditioning),
        )

    def entry(
        self,
        loop_input: torch.Tensor,
        input_h: torch.Tensor,
        vectors: Dory2SeamVectors,
    ) -> torch.Tensor:
        output = (
            vectors.entry_scale * self.entry_norm(loop_input)
            + vectors.entry_shift
        )
        if vectors.input_mix is not None:
            output = output + vectors.input_mix * input_h
        return output

    @staticmethod
    def exit(
        state: torch.Tensor,
        new_state: torch.Tensor,
        vectors: Dory2SeamVectors,
    ) -> torch.Tensor:
        return state + vectors.exit_gate * (new_state - state)


class Dory2StateUpdate(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.proj = nn.Linear(
            config.hidden_size, config.hidden_size, bias=True
        )
        self.base_alpha_raw = nn.Parameter(torch.zeros(config.hidden_size))

    def forward(
        self,
        state: torch.Tensor,
        new_state: torch.Tensor,
        loop_input: torch.Tensor,
    ) -> torch.Tensor:
        logits = self.proj(loop_input)
        beta = torch.sigmoid(logits) * F.softplus(self.base_alpha_raw)
        return state + beta * (new_state - state)


def loop_table_offset(num_loops: int) -> int:
    if num_loops < 1:
        raise ValueError(f"num_loops must be positive, got {num_loops}")
    return (num_loops - 1) * (num_loops + 2) // 2


def loop_table_row(num_loops: int, step: int) -> int:
    if num_loops < 1:
        raise ValueError(f"num_loops must be positive, got {num_loops}")
    if step < 0 or step > num_loops:
        raise ValueError(
            f"step must be between 0 and {num_loops}, got {step}"
        )
    return loop_table_offset(num_loops) + step


@dataclass(frozen=True)
class LoopConditionSpec:
    row: int
    loop_count: int
    step: int
    progress: float
    budget: float


def build_loop_condition_specs(
    max_loops: int, loop_conditioning_max_loops: int
) -> List[LoopConditionSpec]:
    if max_loops < 1:
        raise ValueError(f"max_loops must be positive, got {max_loops}")
    if loop_conditioning_max_loops < 1:
        raise ValueError(
            "loop_conditioning_max_loops must be positive, got "
            f"{loop_conditioning_max_loops}"
        )
    specs: List[LoopConditionSpec] = []
    for loop_count in range(1, max_loops + 1):
        budget = (
            min(loop_count, loop_conditioning_max_loops)
            / loop_conditioning_max_loops
        )
        for step in range(loop_count + 1):
            progress = (
                (step + 1) / loop_count if step < loop_count else 1.0
            )
            row = loop_table_row(loop_count, step)
            specs.append(
                LoopConditionSpec(
                    row=row,
                    loop_count=loop_count,
                    step=step,
                    progress=progress,
                    budget=budget,
                )
            )
    specs.sort(key=lambda spec: spec.row)
    if [spec.row for spec in specs] != list(range(len(specs))):
        raise RuntimeError("loop conditioning rows are not contiguous")
    return specs


class Dory2LoopTable:
    def __init__(
        self, max_loops: int, loop_conditioning_max_loops: Optional[int] = None
    ) -> None:
        if loop_conditioning_max_loops is None:
            loop_conditioning_max_loops = max_loops
        self.max_loops = max_loops
        self.loop_conditioning_max_loops = loop_conditioning_max_loops
        self.specs = build_loop_condition_specs(
            max_loops, loop_conditioning_max_loops
        )
        self.offsets = [0] + [
            loop_table_offset(loop_count)
            for loop_count in range(1, max_loops + 1)
        ]

    def __len__(self) -> int:
        return len(self.specs)

    def _check_loop_count(self, loop_count: int) -> None:
        if not 1 <= loop_count <= self.max_loops:
            raise ValueError(
                f"loop_count must be in [1, {self.max_loops}], got {loop_count}"
            )

    def row(self, loop_count: int, step: int) -> int:
        self._check_loop_count(loop_count)
        return loop_table_row(loop_count, step)

    def loop_row(self, loop_count: int, loop_idx: int) -> int:
        self._check_loop_count(loop_count)
        if loop_idx < 0:
            raise ValueError(f"loop_idx must be nonnegative, got {loop_idx}")
        return self.row(loop_count, min(loop_idx, loop_count - 1))

    def output_row(self, loop_count: int) -> int:
        self._check_loop_count(loop_count)
        return self.row(loop_count, loop_count)

    def progress_budget(
        self, loop_count: int, step: int
    ) -> Tuple[float, float]:
        row = self.row(loop_count, step)
        spec = self.specs[row]
        return spec.progress, spec.budget

    def offset_table(self, device=None) -> torch.Tensor:
        return torch.tensor(self.offsets, dtype=torch.long, device=device)


Dory2LoopTables = Dory2LoopTable
