from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch

from .gdp import Dory2GatedDeltaProductState
from .layers import causal_sdpa


def padding_mask(mask, batch, length, device, history=0):
    """Accept a mask for the new chunk or the full cached sequence."""
    if mask is None:
        return None
    mask = torch.as_tensor(mask, device=device)
    if mask.ndim == 1 and batch == 1:
        mask = mask.unsqueeze(0)
    if mask.shape not in ((batch, length), (batch, history + length)):
        raise ValueError("attention_mask must match the batch and sequence length")
    mask = mask[:, -length:]
    if not torch.all((mask == 0) | (mask == 1)):
        raise ValueError("attention_mask must contain only zeros and ones")
    return mask.bool()


class Dory2Cache:
    def __init__(self, config) -> None:
        self.config = config
        self.kv_cache: Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor]] = {}
        self.gdp_cache: Dict[Tuple[int, int], Dory2GatedDeltaProductState] = {}
        self._last_loop_chunk: Dict[Tuple[int, int], dict] = {}
        self._chunk_id = 0
        self._batch_size: Optional[int] = None
        self._chunk_seq_len = 0
        self.seen_tokens = 0
        self.attention_mask = None
        self.chunk_mask = None

    def clear(self) -> None:
        self.kv_cache.clear()
        self.gdp_cache.clear()
        self._last_loop_chunk.clear()
        self._chunk_id = 0
        self._batch_size = None
        self._chunk_seq_len = 0
        self.seen_tokens = 0
        self.attention_mask = None
        self.chunk_mask = None

    reset = clear

    def __len__(self) -> int:
        return len(self.kv_cache) + len(self.gdp_cache)

    def is_loop_shared(self, layer_idx: int) -> bool:
        return (
            self.config.is_recurrent_layer(layer_idx)
            and self.config.recurrent_kv_cache_mode == "last_loop"
        )

    def kv_slot(self, layer_idx: int, loop_idx: int) -> Tuple[int, int]:
        if (
            self.config.is_recurrent_layer(layer_idx)
            and self.config.recurrent_kv_cache_mode == "per_loop"
        ):
            return layer_idx, loop_idx
        return layer_idx, 0

    def start_chunk(self, batch_size: int, seq_len: int, mask=None) -> None:
        self.chunk_mask = mask
        if self.attention_mask is not None:
            if mask is None:
                mask = self.attention_mask.new_ones((batch_size, seq_len))
            self.attention_mask = torch.cat((self.attention_mask, mask), dim=1)
        elif mask is not None:
            history = mask.new_ones((batch_size, self.seen_tokens))
            self.attention_mask = torch.cat((history, mask), dim=1)
        self.seen_tokens += seq_len
        self._chunk_id += 1
        self._batch_size = batch_size
        self._chunk_seq_len = seq_len
        self._last_loop_chunk.clear()

    def finish_chunk(self) -> None:
        self._last_loop_chunk.clear()
        self.chunk_mask = None

    def gdp_get(
        self, layer_idx: int, loop_idx: int
    ) -> Optional[Dory2GatedDeltaProductState]:
        return self.gdp_cache.get((layer_idx, loop_idx))

    def gdp_set(
        self,
        layer_idx: int,
        loop_idx: int,
        state: Dory2GatedDeltaProductState,
    ) -> None:
        self.gdp_cache[(layer_idx, loop_idx)] = state

    def _validate_kv_tensor(
        self, tensor: torch.Tensor, name: str, batch: int, heads: int, dim: int
    ) -> None:
        if tensor.ndim != 4:
            raise ValueError(f"{name} must have shape [B, H, T, D]")
        if (
            tensor.shape[0] != batch
            or tensor.shape[1] != heads
            or tensor.shape[3] != dim
        ):
            raise ValueError(
                f"{name} shape {tuple(tensor.shape)} is incompatible with "
                f"batch={batch}, heads={heads}, head_dim={dim}"
            )

    def attend_kv(
        self,
        layer_idx: int,
        loop_idx: int,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        active: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.is_loop_shared(layer_idx):
            return self._attend_last_loop(
                layer_idx, query, key, value, active
            )
        return self._attend_standard(layer_idx, loop_idx, query, key, value)

    def _attend_standard(
        self,
        layer_idx: int,
        loop_idx: int,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> torch.Tensor:
        slot = self.kv_slot(layer_idx, loop_idx)
        batch, _, seq_len, head_dim = key.shape
        existing = self.kv_cache.get(slot)
        if existing is None:
            history_len = 0
            full_key = key
            full_value = value
        else:
            history_key, history_value = existing
            self._validate_kv_tensor(
                history_key, "cached key", batch, key.shape[1], head_dim
            )
            self._validate_kv_tensor(
                history_value,
                "cached value",
                batch,
                value.shape[1],
                head_dim,
            )
            history_len = history_key.shape[2]
            full_key = torch.cat([history_key, key], dim=2)
            full_value = torch.cat([history_value, value], dim=2)
        output = causal_sdpa(query, full_key, full_value, history_len, self.attention_mask)
        self.kv_cache[slot] = (full_key, full_value)
        return output

    def _active_mask(
        self, active: Optional[torch.Tensor], batch: int, seq_len: int
    ) -> Optional[torch.Tensor]:
        if active is None:
            return None
        if not isinstance(active, torch.Tensor):
            active = torch.as_tensor(active)
        active = active.to(dtype=torch.bool)
        if active.ndim == 1:
            if active.shape[0] != seq_len:
                raise ValueError(
                    f"active length {active.shape[0]} does not match "
                    f"sequence length {seq_len}"
                )
            return active.view(1, 1, seq_len, 1)
        if active.ndim == 2:
            if tuple(active.shape) != (batch, seq_len):
                raise ValueError(
                    f"active shape {tuple(active.shape)} does not match "
                    f"(batch={batch}, seq_len={seq_len})"
                )
            return active.view(batch, 1, seq_len, 1)
        raise ValueError("active must have shape [T] or [B, T]")

    def _attend_last_loop(
        self,
        layer_idx: int,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        active: Optional[torch.Tensor],
    ) -> torch.Tensor:
        slot = (layer_idx, 0)
        batch, kv_heads, seq_len, head_dim = key.shape
        mask = self._active_mask(active, batch, seq_len)
        state = self._last_loop_chunk.get(slot)
        if state is None:
            existing = self.kv_cache.get(slot)
            if existing is None:
                history_key = None
                history_value = None
                history_len = 0
            else:
                history_key, history_value = existing
                self._validate_kv_tensor(
                    history_key, "cached key", batch, kv_heads, head_dim
                )
                self._validate_kv_tensor(
                    history_value,
                    "cached value",
                    batch,
                    kv_heads,
                    head_dim,
                )
                history_len = history_key.shape[2]
            if mask is None:
                current_key = key
                current_value = value
            else:
                zeros_key = torch.zeros_like(key)
                zeros_value = torch.zeros_like(value)
                current_key = torch.where(mask, key, zeros_key)
                current_value = torch.where(mask, value, zeros_value)
            if history_len:
                full_key = torch.cat([history_key, current_key], dim=2)
                full_value = torch.cat([history_value, current_value], dim=2)
            else:
                full_key = current_key
                full_value = current_value
            output = causal_sdpa(query, full_key, full_value, history_len, self.attention_mask)
            self.kv_cache[slot] = (full_key, full_value)
            self._last_loop_chunk[slot] = {
                "history_len": history_len,
                "stash_key": current_key,
                "stash_value": current_value,
            }
            return output

        history_len = state["history_len"]
        stash_key = state["stash_key"]
        stash_value = state["stash_value"]
        if mask is None:
            current_key = key
            current_value = value
        else:
            current_key = torch.where(mask, key, stash_key)
            current_value = torch.where(mask, value, stash_value)
        existing_key, existing_value = self.kv_cache[slot]
        if history_len:
            history_key = existing_key[:, :, :history_len]
            history_value = existing_value[:, :, :history_len]
            full_key = torch.cat([history_key, current_key], dim=2)
            full_value = torch.cat([history_value, current_value], dim=2)
        else:
            full_key = current_key
            full_value = current_value
        output = causal_sdpa(query, full_key, full_value, history_len, self.attention_mask)
        self.kv_cache[slot] = (full_key, full_value)
        state["stash_key"] = current_key
        state["stash_value"] = current_value
        return output
